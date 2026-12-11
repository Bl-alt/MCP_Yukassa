from pathlib import Path

import pytest
import yaml

from cafe.inventory import Inventory, OutOfStock
from cafe.menu import Menu, OrderLine

ROOT = Path(__file__).resolve().parent.parent


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def menu():
    return Menu.load()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def inv(menu, clock):
    inventory = Inventory(menu, ":memory:", clock=clock)
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        inventory.load_stock(yaml.safe_load(f))
    yield inventory
    inventory.close()


OAT_L = OrderLine("latte", "L", modifiers={"milk": "oat"})
OAT_S = OrderLine("latte", "S", modifiers={"milk": "oat"})


def test_seed_covers_all_ingredients(menu):
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        assert set(yaml.safe_load(f)) == set(menu.ingredients)


def test_can_make_depends_on_size_and_milk(inv):
    # овсяного 300 мл: на S (180) хватает, на L (380) нет
    assert inv.can_make(OAT_S)
    assert not inv.can_make(OAT_L)
    assert inv.can_make(OrderLine("latte", "L"))  # на обычном можно
    assert not inv.can_make(OrderLine("napoleon"))


def test_check_cart_suggests_alternatives(inv, menu):
    result = inv.check_cart([OAT_L, OrderLine("medovik")])
    assert not result.ok
    assert len(result.problems) == 1
    problem = result.problems[0]
    assert problem.index == 0
    assert problem.shortages[0].ingredient == "milk_oat"
    assert problem.shortages[0].missing == 80
    # первым предлагаем тот же латте в размере, на который хватает молока
    assert problem.alternatives[0] == OAT_L.with_(size="M")  # овсяного 300 мл, на M нужно 250
    for alt in problem.alternatives:
        assert inv.can_make(alt)
    assert any(a.modifiers.get("milk") != "oat" for a in problem.alternatives)
    assert "Овсяное" in result.summary()


def test_check_cart_counts_whole_cart(inv):
    # каждый медовик по отдельности есть, но их 2, а просят 3
    assert inv.check_cart([OrderLine("medovik", qty=2)]).ok
    result = inv.check_cart([OrderLine("medovik", qty=2), OrderLine("medovik")])
    assert not result.ok
    assert inv.check_cart([OrderLine("medovik", qty=3)]).problems[0].alternatives[0] == OrderLine("medovik", qty=2)
    # десерты-замены: чизкейк в наличии, наполеона нет
    alt_items = {a.item for p in result.problems for a in p.alternatives}
    assert "cheesecake" in alt_items
    assert "napoleon" not in alt_items


def test_out_of_stock_variant(inv):
    result = inv.check_cart([OrderLine("lemonade", "M", "Манго-маракуйя")])
    assert not result.ok
    assert any(a.variant == "Цитрус" for a in result.problems[0].alternatives)


def test_reservation_blocks_second_order(inv):
    inv.reserve("order-1", [OrderLine("medovik", qty=2)])
    assert inv.available("medovik") == 0
    assert inv.qty("medovik") == 2  # физически ещё лежат
    with pytest.raises(OutOfStock) as e:
        inv.reserve("order-2", [OrderLine("medovik")])
    assert e.value.shortages[0].ingredient == "medovik"
    # заказ-2 не оставил частичного резерва
    assert inv.available("cup_M") == 100


def test_re_reserve_replaces_previous(inv):
    inv.reserve("order-1", [OrderLine("medovik", qty=2)])
    inv.reserve("order-1", [OrderLine("medovik")])  # клиент передумал: «нет, один»
    assert inv.available("medovik") == 1
    # проверка корзины для того же заказа не считает его собственный резерв занятым
    assert inv.check_cart([OrderLine("medovik", qty=2)], order_id="order-1").ok
    assert not inv.check_cart([OrderLine("medovik", qty=2)]).ok


def test_commit_deducts_and_logs(inv):
    inv.reserve("order-1", [OAT_S, OrderLine("medovik")])
    inv.commit("order-1")
    assert inv.qty("milk_oat") == 120
    assert inv.qty("medovik") == 1
    assert inv.available("medovik") == 1  # резерв снят
    moves = inv.moves("order-1")
    assert {m["ingredient"] for m in moves} == {"coffee_beans", "milk_oat", "cup_S", "medovik"}
    assert all(m["reason"] == "sale" and m["delta"] < 0 for m in moves)
    with pytest.raises(ValueError, match="уже списан"):
        inv.commit("order-1")


def test_expired_reservation_is_released(inv, clock):
    inv.reserve("order-1", [OrderLine("medovik", qty=2)])  # payment_timeout_min = 5
    clock.now += 4 * 60
    assert inv.available("medovik") == 0
    clock.now += 2 * 60
    assert inv.available("medovik") == 2  # просроченный резерв уже не учитывается
    assert inv.expire() == ["order-1"]
    assert inv.expire() == []


def test_late_payment_commits_by_cart(inv, clock):
    cart = [OrderLine("medovik")]
    inv.reserve("order-1", cart)
    clock.now += 10 * 60
    inv.expire()
    with pytest.raises(ValueError, match="нет резерва"):
        inv.commit("order-1")
    inv.commit("order-1", cart=cart)
    assert inv.qty("medovik") == 1


def test_release(inv):
    inv.reserve("order-1", [OrderLine("medovik", qty=2)])
    inv.release("order-1")
    assert inv.available("medovik") == 2


def test_return_order_full_and_partial(inv):
    cart = [OrderLine("latte", "M"), OrderLine("medovik")]
    inv.reserve("order-1", cart)
    inv.commit("order-1")
    inv.return_order("order-1", cart=[OrderLine("medovik")])  # частичный: медовик не отдали
    assert inv.qty("medovik") == 2
    inv.return_order("order-1")  # остаток заказа целиком
    assert inv.qty("milk_cow") == 10000
    assert inv.qty("medovik") == 2  # медовик второй раз не вернулся
    assert inv.return_order("order-1") == {}


def test_mark_out_and_restock(inv):
    affected = inv.mark_out("milk_almond")
    assert "latte" in affected
    assert inv.qty("milk_almond") == 0
    assert inv.menu_availability()["latte"]["options"]["milk"]["almond"] is False
    inv.restock("milk_almond", 1000)
    assert inv.menu_availability()["latte"]["options"]["milk"]["almond"] is True
    with pytest.raises(ValueError):
        inv.restock("milk_almond", -5)


def test_menu_availability(inv):
    a = inv.menu_availability()
    assert a["napoleon"]["available"] is False
    assert a["medovik"]["available"] is True
    assert a["latte"]["sizes"] == {"S": True, "M": True, "L": True}
    assert a["latte"]["options"]["milk"]["oat"] is True  # на S хватает
    assert a["lemonade"]["variants"]["Манго-маракуйя"] is False
    assert a["latte"]["options"]["syrup"]["salted_caramel"] is True


def test_low_stock(inv):
    low = {r["ingredient"] for r in inv.low_stock()}
    assert {"milk_oat", "medovik", "napoleon", "lemonade_mango", "syrup_salted_caramel"} <= low
    assert "milk_cow" not in low


def test_persists_between_connections(menu, tmp_path):
    db = tmp_path / "inv.db"
    first = Inventory(menu, db)
    first.restock("medovik", 5)
    first.reserve("order-1", [OrderLine("medovik")])
    first.close()
    second = Inventory(menu, db)
    assert second.qty("medovik") == 5
    assert second.available("medovik") == 4
    second.close()
