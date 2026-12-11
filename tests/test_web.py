from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from cafe.inventory import Inventory
from cafe.menu import Menu, OrderLine
from cafe.orders import OrderService
from cafe.payments import FakePayments
from cafe.web import create_app

ROOT = Path(__file__).resolve().parent.parent


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(clock):
    menu = Menu.load()
    inv = Inventory(menu, ":memory:", clock=clock)
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        inv.load_stock(yaml.safe_load(f))
    return OrderService(inv, FakePayments())


class NoLLM:
    """Обычные тесты сайта модель не трогают."""
    name = "none"

    def chat(self, messages, tools):
        raise AssertionError("модель не должна вызываться")


@pytest.fixture
def client(svc):
    with TestClient(create_app(svc, background=False, llm=NoLLM())) as c:
        yield c


LATTE = {"item": "latte", "size": "M", "modifiers": {"syrup": ["vanilla"]}, "qty": 2}
MEDOVIK = {"item": "medovik"}


def test_price(svc):
    menu = svc.menu
    assert menu.price(OrderLine("latte", "M")) == 270
    assert menu.price(OrderLine("latte", "L", modifiers={"milk": "oat", "syrup": ["vanilla"], "extra_shot": 1})) == 320 + 60 + 40 + 60
    assert menu.price(OrderLine("croissant", variant="Миндальный", qty=2)) == 420
    assert menu.price(OrderLine("medovik")) == 250


def test_pages_open(client):
    for path in ("/", "/barista", "/order/x", "/pay/x", "/static/style.css", "/static/common.js"):
        assert client.get(path).status_code == 200, path


def test_menu_shows_availability(client):
    data = client.get("/api/menu").json()
    assert data["payments"] == "fake"
    items = {i["id"]: i for c in data["categories"] for i in c["items"]}
    assert items["napoleon"]["available"] is False
    latte = items["latte"]
    assert [s["id"] for s in latte["sizes"]] == ["S", "M", "L"]
    milk = next(m for m in latte["modifiers"] if m["id"] == "milk")
    assert milk["type"] == "slot" and milk["default"] == "cow"
    mango = next(v for v in items["lemonade"]["variants"] if v["name"] == "Манго-маракуйя")
    assert mango["available"] is False


def test_quote(client):
    q = client.post("/api/quote", json={"cart": [LATTE, MEDOVIK]}).json()
    assert q["ok"] is True
    assert q["total"] == (270 + 40) * 2 + 250
    assert q["lines"][0]["description"] == "Латте M, Ванильный ×2"


def test_quote_reports_problems(client):
    q = client.post("/api/quote", json={"cart": [{"item": "latte", "size": "L", "modifiers": {"milk": "oat"}}]}).json()
    assert q["ok"] is False
    p = q["problems"][0]
    assert p["missing"] == ["Молоко овсяное"]
    assert p["alternatives"][0]["line"]["size"] == "M"


def test_bad_line_is_400(client):
    r = client.post("/api/quote", json={"cart": [{"item": "latte"}]})
    assert r.status_code == 400
    assert "размер" in r.json()["error"]
    assert client.post("/api/quote", json={"cart": [{"item": "latte", "size": "M", "qty": 999}]}).status_code == 400


def test_full_flow(client, svc):
    r = client.post("/api/orders", json={"cart": [LATTE, MEDOVIK]})
    assert r.status_code == 200
    order = r.json()
    oid = order["id"]
    assert order["status"] == "awaiting_payment"
    assert order["payment_url"] == f"/pay/{oid}"
    assert svc.inv.available("medovik") == 1  # зарезервирован

    barista = client.get("/api/barista").json()
    assert [o["id"] for o in barista["awaiting"]] == [oid]
    assert barista["paid"] == []

    paid = client.post(f"/api/fake-pay/{oid}", json={"action": "pay"}).json()
    assert paid["status"] == "paid"
    assert svc.inv.qty("medovik") == 1  # списан
    assert svc.inv.qty("syrup_vanilla") == 700 - 30

    barista = client.get("/api/barista").json()
    assert [o["id"] for o in barista["paid"]] == [oid]

    assert client.post(f"/api/orders/{oid}/ready").json()["status"] == "ready"
    assert client.get("/api/barista").json()["paid"] == []
    assert client.post(f"/api/orders/{oid}/ready").status_code == 400


def test_cancel_releases_stock(client, svc):
    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]
    order = client.post(f"/api/fake-pay/{oid}", json={"action": "cancel"}).json()
    assert order["status"] == "cancelled"
    assert svc.inv.available("medovik") == 2
    assert client.post(f"/api/fake-pay/{oid}", json={"action": "pay"}).status_code == 400


def test_out_of_stock_order_is_409(client):
    r = client.post("/api/orders", json={"cart": [{"item": "medovik", "qty": 3}]})
    assert r.status_code == 409
    assert r.json()["problems"][0]["alternatives"][0]["line"]["qty"] == 2


def test_reservation_blocks_parallel_order(client):
    client.post("/api/orders", json={"cart": [{"item": "medovik", "qty": 2}]})
    assert client.post("/api/orders", json={"cart": [MEDOVIK]}).status_code == 409


def test_unpaid_order_expires(client, svc, clock):
    oid = client.post("/api/orders", json={"cart": [{"item": "medovik", "qty": 2}]}).json()["id"]
    clock.now += 4 * 60
    assert svc.tick() == []
    clock.now += 2 * 60
    assert svc.tick() == [oid]
    order = client.get(f"/api/orders/{oid}").json()
    assert order["status"] == "cancelled"
    assert order["cancel_reason"] == "не оплачен вовремя"
    assert svc.inv.available("medovik") == 2


def expire_order(client, svc, clock, cart):
    oid = client.post("/api/orders", json={"cart": cart}).json()["id"]
    clock.now += 6 * 60
    assert svc.tick() == [oid]
    return oid


def test_late_payment_with_stock_is_accepted(client, svc, clock):
    oid = expire_order(client, svc, clock, [MEDOVIK])
    order = svc.get(oid)
    svc.payments.complete(order["payment_id"])  # ЮKassa держит ссылку час: клиент оплатил позже
    svc.tick()
    order = client.get(f"/api/orders/{oid}").json()
    assert order["status"] == "paid"
    assert order["cancel_reason"] is None
    assert "после отмены" in order["note"]
    assert svc.inv.qty("medovik") == 1
    assert [o["id"] for o in client.get("/api/barista").json()["paid"]] == [oid]


def test_late_payment_without_stock_needs_refund(client, svc, clock):
    oid = expire_order(client, svc, clock, [{"item": "medovik", "qty": 2}])
    other = client.post("/api/orders", json={"cart": [{"item": "medovik", "qty": 2}]}).json()["id"]
    client.post(f"/api/fake-pay/{other}", json={"action": "pay"})  # медовики забрал другой клиент
    svc.payments.complete(svc.get(oid)["payment_id"])
    order = client.get(f"/api/orders/{oid}").json()  # клиент вернулся со страницы оплаты
    assert order["status"] == "refund_needed"
    assert "Медовик" in order["note"]
    assert svc.inv.qty("medovik") == 0
    assert [o["id"] for o in client.get("/api/barista").json()["refund_needed"]] == [oid]


def test_late_payment_watch_stops(client, svc, clock):
    oid = expire_order(client, svc, clock, [MEDOVIK])
    svc.payments.complete(svc.get(oid)["payment_id"], succeeded=False)  # ЮKassa отменила сама
    svc.tick()
    order = svc.get(oid)
    assert order["status"] == "cancelled"
    assert order["payment_status"] == "canceled"


def test_old_db_is_migrated(svc):
    # база от прошлой версии: в orders нет новых колонок
    conn = svc.inv.conn
    conn.execute("DROP TABLE orders")
    conn.execute(
        "CREATE TABLE orders (id TEXT PRIMARY KEY, status TEXT NOT NULL, cart TEXT NOT NULL, total INTEGER NOT NULL, "
        "payment_id TEXT, payment_url TEXT, created_at REAL NOT NULL, expires_at REAL NOT NULL, paid_at REAL, "
        "ready_at REAL, cancel_reason TEXT)"
    )
    migrated = OrderService(svc.inv, FakePayments())
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(orders)")}
    assert {"payment_status", "note"} <= columns
    assert migrated.create([OrderLine("medovik")], "/order/{order_id}")["payment_status"] == "pending"


def paid_order(client, cart):
    oid = client.post("/api/orders", json={"cart": cart}).json()["id"]
    assert client.post(f"/api/fake-pay/{oid}", json={"action": "pay"}).json()["status"] == "paid"
    return oid


def test_refund_whole_order_not_started(client, svc):
    oid = paid_order(client, [LATTE, MEDOVIK])
    assert svc.inv.qty("medovik") == 1
    r = client.post(f"/api/orders/{oid}/refund", json={"lines": None, "restock": True})
    assert r.status_code == 200
    order = r.json()
    assert order["status"] == "refunded"
    assert order["refunded_amount"] == order["total"] == 870
    assert svc.inv.qty("medovik") == 2          # продукты вернулись на склад
    assert svc.inv.qty("syrup_vanilla") == 700
    barista = client.get("/api/barista").json()
    assert barista["paid"] == []
    assert client.post(f"/api/orders/{oid}/refund", json={}).status_code == 400  # второй раз нельзя


def test_refund_one_line(client, svc):
    oid = paid_order(client, [LATTE, MEDOVIK])
    order = client.post(f"/api/orders/{oid}/refund", json={"lines": [1], "restock": True}).json()
    assert order["status"] == "paid"            # латте всё ещё готовим
    assert order["refunded_amount"] == 250
    assert [c["refunded_qty"] for c in order["cart"]] == [0, 1]
    assert svc.inv.qty("medovik") == 2
    r = client.post(f"/api/orders/{oid}/refund", json={"lines": [1]})
    assert r.status_code == 400 and "уже вернули" in r.json()["detail"]
    # вернули оставшееся → заказ закрыт
    assert client.post(f"/api/orders/{oid}/refund", json={"lines": [0]}).json()["status"] == "refunded"


def test_refund_already_made_keeps_stock_written_off(client, svc):
    oid = paid_order(client, [MEDOVIK])
    order = client.post(f"/api/orders/{oid}/refund", json={"restock": False}).json()
    assert order["status"] == "refunded"
    assert order["refunds"][0]["restock"] == 0
    assert svc.inv.qty("medovik") == 1


def test_refund_over_threshold_needs_owner(client, svc):
    big = {"item": "sandwich_salmon", "qty": 3}  # 3 × 420 = 1260 ₽ > 1000
    oid = paid_order(client, [big])
    r = client.post(f"/api/orders/{oid}/refund", json={})
    assert r.status_code == 403 and "владельца" in r.json()["detail"]
    assert svc.get(oid)["status"] == "paid"     # ничего не поменялось
    assert client.post(f"/api/orders/{oid}/refund", json={"owner_approved": True}).json()["status"] == "refunded"


def test_cannot_refund_unpaid_or_ready(client):
    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]
    assert client.post(f"/api/orders/{oid}/refund", json={}).status_code == 400
    oid = paid_order(client, [MEDOVIK])
    client.post(f"/api/orders/{oid}/ready")
    assert client.post(f"/api/orders/{oid}/refund", json={}).status_code == 400
    assert client.post("/api/orders/nope/refund", json={}).status_code == 404
    assert client.post(f"/api/orders/{oid}/refund", json={"lines": "all"}).status_code == 400


def test_refund_needed_order_is_closed_by_refund(client, svc, clock):
    oid = expire_order(client, svc, clock, [{"item": "medovik", "qty": 2}])
    other = client.post("/api/orders", json={"cart": [{"item": "medovik", "qty": 2}]}).json()["id"]
    client.post(f"/api/fake-pay/{other}", json={"action": "pay"})
    svc.payments.complete(svc.get(oid)["payment_id"])
    assert client.get(f"/api/orders/{oid}").json()["status"] == "refund_needed"
    order = client.post(f"/api/orders/{oid}/refund", json={"restock": True}).json()
    assert order["status"] == "refunded"
    assert order["refunds"][0]["restock"] == 0  # продукты по этому заказу не списывали — и не возвращаем
    assert svc.inv.qty("medovik") == 0


def test_barista_cancels_unpaid_order(client, svc):
    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]
    assert svc.inv.available("medovik") == 1
    order = client.post(f"/api/orders/{oid}/cancel").json()
    assert order["status"] == "cancelled"
    assert order["cancel_reason"] == "отменён бариста"
    assert svc.inv.available("medovik") == 2    # резерв снят
    assert client.get("/api/barista").json()["awaiting"] == []
    assert client.post(f"/api/orders/{oid}/cancel").status_code == 400


def test_cancel_unpaid_but_just_paid(client, svc):
    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]
    svc.payments.complete(svc.get(oid)["payment_id"])  # оплатил, пока бариста тянулся к кнопке
    r = client.post(f"/api/orders/{oid}/cancel")
    assert r.status_code == 400 and "уже оплатил" in r.json()["detail"]
    assert svc.get(oid)["status"] == "paid"


def test_paid_after_barista_cancel_is_refunded_automatically(client, svc):
    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]
    client.post(f"/api/orders/{oid}/cancel")
    svc.payments.complete(svc.get(oid)["payment_id"])  # клиент оплатил по старой ссылке
    svc.tick()
    order = svc.get(oid)
    assert order["status"] == "refunded"
    assert order["refunded_amount"] == 250
    assert "автоматически" in order["note"]
    assert svc.inv.qty("medovik") == 2          # склад не трогали


def test_expired_order_cancelled_even_if_yookassa_down(client, svc, clock, monkeypatch):
    from cafe.payments import ProviderUnavailable

    oid = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()["id"]

    def down(payment_id):
        raise ProviderUnavailable("нет сети")

    monkeypatch.setattr(svc.payments, "status", down)
    clock.now += 6 * 60
    assert svc.tick() == [oid]
    assert svc.get(oid)["status"] == "cancelled"
    assert svc.inv.available("medovik") == 2


def test_barista_stock_actions(client):
    r = client.post("/api/stock/milk_almond/out").json()
    assert "Латте" in r["affected"]
    q = client.post("/api/quote", json={"cart": [{"item": "latte", "size": "M", "modifiers": {"milk": "almond"}}]}).json()
    assert q["ok"] is False
    assert client.post("/api/stock/milk_almond/restock", json={"qty": 1000}).json()["qty"] == 1000
    assert client.post("/api/stock/milk_almond/restock", json={"qty": -1}).status_code == 400
    assert client.post("/api/stock/unicorn/out").status_code == 400


def test_unknown_order_404(client):
    assert client.get("/api/orders/nope").status_code == 404
