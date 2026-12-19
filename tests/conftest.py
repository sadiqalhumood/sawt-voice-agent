import pytest

from sawt.data import Catalog
from sawt.orders import OrderStore
from sawt.state import OrderState
from sawt.tools import Tools


@pytest.fixture(scope="session")
def catalog():
    return Catalog()


@pytest.fixture
def store(tmp_path):
    return OrderStore(tmp_path / "orders.json")


@pytest.fixture
def tools(catalog, store):
    return Tools(OrderState("test-session"), catalog, store)


def ok(res):
    assert res["ok"], res
    return res
