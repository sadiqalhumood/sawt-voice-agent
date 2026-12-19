"""The five required change-of-mind situations, driven directly through the deterministic tools."""
from conftest import ok

from sawt.state import current_step, derive


def step(t):
    return current_step(t.s, derive(t.s, t.cat))


def test_1_delivery_to_pickup_after_address(tools, store):
    ok(tools.call("set_delivery_location", {"area": "حطين", "details": "شارع الأمير محمد"}))
    ok(tools.call("add_item", {"item_id": "rice_01", "qty": 1, "selections": ["عادي"]}))  # chicken kabsa 42
    assert derive(tools.s, tools.cat)["delivery_fee"] == 12
    res = ok(tools.call("set_service_type", {"service_type": "pickup"}))
    assert res["suggested_branch"]["id"] == "ruh_malqa"
    assert set(res["cleared"]) >= {"delivery_area", "address_note"}
    assert tools.s.zone_id is None and tools.s.address_note == ""
    assert step(tools) == "branch"
    ok(tools.call("set_pickup_branch", {"branch": "فرع الملقا"}))
    d = derive(tools.s, tools.cat)
    assert (d["delivery_fee"], d["eta_minutes"], d["total"]) == (0, 20, 42)
    assert len(tools.s.lines) == 1  # basket survives the change
    q = ok(tools.call("get_quote", {}))
    assert "استلام" in q["readback_ar"] and "توصيل" not in q["readback_ar"]
    assert ok(tools.call("confirm_order", {"quote_id": q["quote_id"]}))["order_id"]


def test_2_location_change_flags_unavailable_item(tools, store):
    ok(tools.call("set_delivery_location", {"area": "الياسمين"}))           # Narjis branch, fee 11
    ok(tools.call("add_item", {"item_id": "breakfast_01", "selections": ["عادي"]}))  # shakshuka: not at Olaya
    ok(tools.call("add_item", {"item_id": "beverages_09", "qty": 2, "selections": ["size=عادي"]}))
    q1 = ok(tools.call("get_quote", {}))
    res = ok(tools.call("set_delivery_location", {"area": "olaya"}))
    assert res["changes"]["branch"] == ["ruh_narjis", "ruh_olaya"]
    assert res["changes"]["fee"] == [11, 9] and res["changes"]["eta"] == [38, 35]
    assert res["changes"]["lines_flagged"] == {1: ["unavailable_at:ruh_olaya"]}
    assert len(tools.s.lines) == 2  # flagged, not silently deleted
    assert step(tools) == "fix_items"
    assert tools.call("confirm_order", {"quote_id": q1["quote_id"]})["error"] == "quote_outdated"
    assert tools.call("get_quote", {})["error"] == "cannot_quote_yet"
    ok(tools.call("remove_item", {"line_id": 1}))
    q2 = ok(tools.call("get_quote", {}))
    assert q2["total"] == 2 * 12 + 9
    assert ok(tools.call("confirm_order", {"quote_id": q2["quote_id"]}))["order_id"]


def test_3_change_item_after_hearing_total(tools, store):
    ok(tools.call("set_pickup_branch", {"branch": "النرجس"}))
    ok(tools.call("add_item", {"item_id": "sandwiches_01", "qty": 2, "selections": ["meal"]}))   # (34+12) x2
    ok(tools.call("add_item", {"item_id": "desserts_04", "selections": ["portion=عادي"]}))
    q1 = ok(tools.call("get_quote", {}))
    assert step(tools) == "await_confirmation"
    ok(tools.call("update_item", {"line_id": 1, "qty": 1}))
    ok(tools.call("remove_item", {"line_id": 2}))
    assert step(tools) == "review"
    assert tools.call("confirm_order", {"quote_id": q1["quote_id"]})["error"] == "quote_outdated"
    q2 = ok(tools.call("get_quote", {}))
    assert q2["total"] == 46 and q2["quote_id"] != q1["quote_id"]
    assert ok(tools.call("confirm_order", {"quote_id": q2["quote_id"]}))
    assert len(store.orders()) == 1


def test_4_early_items_and_quantity_correction(tools):
    # Caller opens with items before saying delivery/pickup.
    res = ok(tools.call("add_item", {"item_id": "sandwiches_07", "qty": 3, "selections": ["ميل", "بدون حار"]}))
    assert res["step"] == "service"
    ok(tools.call("update_item", {"line_id": 1, "qty": 2}))  # "لا لا، ثنتين بس"
    ok(tools.call("set_delivery_location", {"area": "الملقى"}))  # spelling variant
    assert tools.s.service_type == "delivery"
    q = ok(tools.call("get_quote", {}))
    assert q["total"] == 2 * (18 + 12) + 9
    assert tools.s.lines[0].selections["spice_level"] == ["not_spicy"]


def test_5_human_request_mid_order_creates_no_order(tools, store):
    ok(tools.call("set_delivery_location", {"area": "الروضة"}))
    ok(tools.call("add_item", {"item_id": "rice_03", "selections": ["regular"]}))
    q = ok(tools.call("get_quote", {}))
    ok(tools.call("request_human", {"reason": "يبي يكلم موظف"}))
    assert step(tools) == "handoff"
    assert not tools.call("confirm_order", {"quote_id": q["quote_id"]})["ok"]
    assert store.orders() == {}


def test_5b_complaint_mid_order_creates_no_order(tools, store):
    ok(tools.call("set_pickup_branch", {"branch": "olaya"}))
    ok(tools.call("add_item", {"item_id": "rice_03", "selections": ["regular"]}))
    q = ok(tools.call("get_quote", {}))
    res = ok(tools.call("log_complaint", {"summary": "الطلب السابق وصل بارد", "order_ref": "٤٥٦٧٨٩"}))
    assert res["no_order_created"] and len(res["complaint_id"]) == 6
    assert step(tools) == "complaint"
    assert tools.call("confirm_order", {"quote_id": q["quote_id"]})["error"] == "complaint_open_no_order"
    assert store.orders() == {}
