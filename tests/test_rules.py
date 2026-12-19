"""Idempotency, option validation, price math against the CSV, search and Arabic text handling."""
import csv

import pytest
from conftest import ok

from sawt.arabic import digits_to_words, normalize, normalize_transcript, number_to_words, speakable
from sawt.data import DATA_DIR
from sawt.state import Line, OrderState, derive, price_line
from sawt.tools import Tools


def _ready_quote(tools):
    ok(tools.call("set_pickup_branch", {"branch": "الملقا"}))
    ok(tools.call("add_item", {"item_id": "pizza_flatbread_01", "selections": ["لارج", "thin"]}))
    return ok(tools.call("get_quote", {}))["quote_id"]


def test_duplicate_confirm_returns_same_id_and_one_order(tools, store):
    qid = _ready_quote(tools)
    a = ok(tools.call("confirm_order", {"quote_id": qid}))
    tools.s.confirmed_order_id = None  # simulate a retry after a lost response
    b = ok(tools.call("confirm_order", {"quote_id": qid}))
    assert a["order_id"] == b["order_id"] and b["duplicate"]
    assert len(store.orders()) == 1 and len(a["order_id"]) == 6 and a["order_id"].isdigit()


def test_confirm_after_order_is_closed(tools):
    qid = _ready_quote(tools)
    ok(tools.call("confirm_order", {"quote_id": qid}))
    assert tools.call("add_item", {"item_id": "beverages_01"})["error"] == "order_already_confirmed"


def test_required_size_must_be_asked(tools):
    res = ok(tools.call("add_item", {"item_id": "pizza_flatbread_01"}))
    assert "size" in res["ask_caller"]
    assert res["defaulted"]["crust"] == ["classic"] and res["defaulted"]["spice_level"]
    ok(tools.call("set_pickup_branch", {"branch": "olaya"}))
    assert tools.call("get_quote", {})["blockers"] == ["line1:needs_choice:size"]
    ok(tools.call("update_item", {"line_id": 1, "selections": ["وسط"]}))  # size medium, not spice 'حار وسط'
    assert tools.s.lines[0].selections["size"] == ["medium"]
    ok(tools.call("get_quote", {}))


def test_option_errors_go_back_to_model(tools):
    assert tools.call("add_item", {"item_id": "pizza_flatbread_01", "selections": {"size": "عملاق"}})["error"] == "invalid_selections"
    assert tools.call("add_item", {"item_id": "pizza_flatbread_01", "selections": {"sauce": "bbq"}})["error"] == "invalid_selections"
    too_many = ["size=large", "toppings=زيتون", "toppings=فطر", "toppings=دجاج", "toppings=لحم", "toppings=جبن إضافي", "toppings=زيتون"]
    assert ok(tools.call("add_item", {"item_id": "pizza_flatbread_01", "selections": too_many}))  # dup olives collapses to 5
    too_many[-1] = "toppings=بيبروني"
    assert tools.call("add_item", {"item_id": "pizza_flatbread_01", "selections": too_many})["error"] == "invalid_selections"
    assert tools.call("add_item", {"item_id": "nope"})["ok"] is False
    assert "invalid arguments" in tools.call("add_item", {"item_id": "x", "qty": "two"})["error"]
    assert "unknown tool" in tools.call("drop_table", {})["error"]


def test_code_switched_selections(tools):
    res = ok(tools.call("add_item", {"item_id": "sandwiches_01", "selections": ["large meal", "بدون صوص", "no spicy"]}))
    line = tools.s.lines[0]
    assert line.selections["meal"] == ["meal"] and line.selections["spice_level"] == ["not_spicy"]
    assert line.notes == "بدون صوص" and res["kept_as_note"] == ["بدون صوص"]


def test_unavailable_item_rejected_when_branch_known(tools):
    ok(tools.call("set_delivery_location", {"area": "العليا"}))
    res = tools.call("add_item", {"item_id": "breakfast_01", "selections": ["عادي"]})
    assert res["error"] == "unavailable_at_branch" and res["alternatives"]


def test_unknown_area_lists_served_areas(tools):
    res = tools.call("set_delivery_location", {"area": "الدمام"})
    assert res["error"] == "area_not_served" and "النرجس" in res["served_areas"]["riyadh"]


def test_price_math_matches_csv_for_every_option_row(catalog):
    with open(DATA_DIR / "menu.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1728
    for r in rows:
        line = Line(1, r["item_id"], 1, {r["option_group_id"]: [r["option_id"]]})
        assert price_line(line, catalog, None)["unit_price"] == float(r["item_price_with_option_sar"]), r


def test_totals_with_qty_options_and_fee(tools):
    ok(tools.call("set_delivery_location", {"area": "الصحافة"}))  # fee 14
    ok(tools.call("add_item", {"item_id": "grills_02", "qty": 2, "selections": ["دبل", "extras=سيخ لحم"]}))
    d = derive(tools.s, tools.cat)
    unit = 46 + tools.cat.items["grills_02"].groups["portion"].options["double"].delta + 16
    assert d["subtotal"] == 2 * unit and d["total"] == 2 * unit + 14


@pytest.mark.parametrize("query,expected", [
    ("برقر لحم", "sandwiches_01"), ("ببسي", "beverages_02"), ("مويه", "beverages_01"), ("شاورمه لحم", "sandwiches_08"),
    ("كبسه دجاج", "rice_01"), ("Chicken Kabsa", "rice_01"), ("شاي كرك", "beverages_09"), ("بروست", "chicken_02"),
])
def test_search_dialect_spellings(tools, query, expected):
    ids = [r["item_id"] for r in tools.call("search_menu", {"query": query})["results"]]
    assert expected in ids[:3], (query, ids)


def test_search_reports_availability_at_branch(tools):
    ok(tools.call("set_pickup_branch", {"branch": "العليا"}))
    res = tools.call("search_menu", {"query": "شكشوكة"})["results"][0]
    assert res["item_id"] == "breakfast_01" and res["available_here"] is False


@pytest.mark.parametrize("n,words", [
    (0, "صفر"), (5, "خمسة"), (11, "احدعش"), (20, "عشرين"), (42, "اثنين وأربعين"), (100, "مية"),
    (125, "مية وخمسة وعشرين"), (200, "ميتين"), (169, "مية وتسعة وستين"), (1000, "ألف"), (2500, "ألفين وخمسمية"),
])
def test_number_words(n, words):
    assert number_to_words(n) == words


def test_speakable_prices_and_order_ids():
    out = speakable("المجموع 125 ريال، رقم طلبك ٤٨٢٩١٣")
    assert "مية وخمسة وعشرين ريال" in out
    assert digits_to_words("482913") in out and "4" not in out
    assert speakable("2 شاورما") == "اثنين شاورما"
    assert speakable("و1 مويه بـ 74.5 ريال") == "وواحد مويه بـ أربعة وسبعين ريال وخمسين هللة"


def test_normalization():
    assert normalize("شَاوَرْمَة إضافيّة") == "شاورمه اضافيه"
    assert normalize_transcript("أبي ٢ شاورما") == "أبي 2 شاورما"


def test_readback_lists_chosen_options_not_silent_defaults(tools):
    ok(tools.call("set_pickup_branch", {"branch": "الملقا"}))
    ok(tools.call("add_item", {"item_id": "sandwiches_07", "qty": 2, "selections": ["meal", "بدون حار"]}))
    q = ok(tools.call("get_quote", {}))
    assert "وجبة مع بطاطس ومشروب" in q["readback_ar"] and "بدون حار" in q["readback_ar"]
    assert "بريوش" not in q["readback_ar"]          # defaulted bread is not read back...
    assert "بريوش" in q["defaults_applied"][0]       # ...but is reported to the model


def test_search_shows_must_ask_choices_and_tts_strips_markdown(tools):
    res = tools.call("search_menu", {"query": "شاورما دجاج"})["results"][0]
    assert res["item_id"] == "sandwiches_07" and "meal" in res["must_ask"]
    assert speakable("رقم الطلب هو **710584**") == "رقم الطلب هو سبعة، واحد، صفر، خمسة، ثمانية، أربعة"
