"""Product feature behind a versioned config flag: offer one add-on with family meals, never repeat it."""
import pytest
from conftest import ok

from sawt.state import OrderState
from sawt.tools import Tools, load_config


@pytest.fixture
def v2(catalog, store):
    return Tools(OrderState("s"), catalog, store, load_config("configs/agent.v2.json"))


def _family_order(t, area="العليا"):
    ok(t.call("set_delivery_location", {"area": area}))
    ok(t.call("add_item", {"item_id": "chicken_12", "selections": ["عادي"]}))  # Family Chicken Meal


def test_v1_never_offers(tools):
    _family_order(tools)
    assert "addon_offer" not in ok(tools.call("get_quote", {}))


def test_v2_offers_once_and_never_repeats_after_decline(v2):
    _family_order(v2)
    q1 = ok(v2.call("get_quote", {}))
    assert q1["addon_offer"]["item_id"] == "beverages_02" and q1["addon_offer"]["price"] == 14
    assert v2.s.offers_made == ["family_addon"]
    # caller declines, then changes something else -> new read-back, but no second offer
    ok(v2.call("update_item", {"line_id": 1, "qty": 2}))
    assert "addon_offer" not in ok(v2.call("get_quote", {}))


def test_v2_accepting_adds_the_item_and_requires_new_quote(v2):
    _family_order(v2)
    offer = ok(v2.call("get_quote", {}))["addon_offer"]
    ok(v2.call("add_item", {"item_id": offer["item_id"], "qty": offer["qty"], "selections": offer["selections"]}))
    q2 = ok(v2.call("get_quote", {}))
    assert "addon_offer" not in q2 and q2["total"] == 119 + 14 + 9


def test_v2_skips_unavailable_candidate_and_non_family_orders(v2, catalog, store):
    _family_order(v2, area="النرجس")  # soft drink is not sold at Narjis -> next candidate
    assert ok(v2.call("get_quote", {}))["addon_offer"]["item_id"] == "desserts_04"
    plain = Tools(OrderState("p"), catalog, store, load_config("configs/agent.v2.json"))
    ok(plain.call("set_pickup_branch", {"branch": "olaya"}))
    ok(plain.call("add_item", {"item_id": "rice_01", "selections": ["family"]}))  # family portion also triggers
    assert "addon_offer" in ok(plain.call("get_quote", {}))
    plain2 = Tools(OrderState("q"), catalog, store, load_config("configs/agent.v2.json"))
    ok(plain2.call("set_pickup_branch", {"branch": "olaya"}))
    ok(plain2.call("add_item", {"item_id": "rice_01", "selections": ["single"]}))
    assert "addon_offer" not in ok(plain2.call("get_quote", {}))
