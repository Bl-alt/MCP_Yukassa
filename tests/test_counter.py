"""Продажа на кассе (наличные, терминал, QR у стойки) и закрытие смены."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from fastapi.testclient import TestClient

from cafe.inventory import Inventory
from cafe.menu import Menu
from cafe.orders import OrderService
from cafe.owner_agent import OwnerAgent
from cafe.payments import FakePayments
from cafe.web import create_app

ROOT = Path(__file__).resolve().parent.parent
MSK = ZoneInfo("Europe/Moscow")


class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 21, 15, 0, tzinfo=MSK).timestamp()

    def __call__(self):
        return self.now


class NoLLM:
    name = "none"

    def chat(self, messages, tools):
        raise AssertionError("модель не нужна")


class NoMCP:
    def __call__(self, tool, args):
        return {"items": []}  # в ЮKassa за период пусто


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


@pytest.fixture
def client(svc):
    with TestClient(create_app(svc, background=False, llm=NoLLM(), mcp_call=NoMCP())) as c:
        yield c


MEDOVIK = {"item": "medovik"}
LATTE = {"item": "latte", "size": "M"}


def test_cash_sale_is_paid_and_stock_written_off(client, svc):
    r = client.post("/api/orders/offline", json={"cart": [MEDOVIK, LATTE], "method": "cash"})
    assert r.status_code == 200
    o = r.json()
    assert o["status"] == "paid" and o["total"] == 520
    assert o["payment_method"] == "cash" and o["payment_method_name"] == "наличные"
    assert o["source"] == "counter" and o["payment_id"] is None
    assert svc.inv.qty("medovik") == 1                       # списано сразу
    assert [m["reason"] for m in svc.inv.moves(o["id"])] == ["sale"] * 4
    queue = client.get("/api/barista").json()["paid"]
    assert [x["id"] for x in queue] == [o["id"]]


def test_terminal_sale(client):
    o = client.post("/api/orders/offline", json={"cart": [MEDOVIK], "method": "terminal"}).json()
    assert o["payment_method_name"] == "карта на терминале"


def test_offline_sale_checks_stock_and_method(client):
    r = client.post("/api/orders/offline", json={"cart": [{"item": "napoleon"}], "method": "cash"})
    assert r.status_code == 409
    assert client.post("/api/orders/offline", json={"cart": [MEDOVIK], "method": "bitcoin"}).status_code == 400
    assert client.post("/api/orders/offline", json={"cart": [], "method": "cash"}).status_code == 400


def test_offline_refund_does_not_touch_yookassa(client, svc):
    o = client.post("/api/orders/offline", json={"cart": [MEDOVIK], "method": "cash"}).json()
    r = client.post(f"/api/orders/{o['id']}/refund", json={"restock": True}).json()
    assert r["status"] == "refunded"
    assert r["refunds"][0]["refund_id"].startswith("manual-cash-")  # деньги отдал бариста
    assert svc.inv.qty("medovik") == 2


def test_counter_qr_sale_is_yookassa_order(client):
    o = client.post("/api/orders", json={"cart": [MEDOVIK], "source": "counter"}).json()
    assert o["status"] == "awaiting_payment" and o["source"] == "counter" and o["payment_method"] == "yookassa"
    assert client.post("/api/orders", json={"cart": [MEDOVIK], "source": "hack"}).status_code == 400


def test_shift_expected_sums_and_close(client, svc, clock):
    client.post("/api/orders/offline", json={"cart": [MEDOVIK], "method": "cash"})          # 250 наличными
    cookie = client.post("/api/orders/offline", json={"cart": [{"item": "cookie", "qty": 2}], "method": "cash"}).json()
    client.post("/api/orders/offline", json={"cart": [LATTE], "method": "terminal"})        # 270 терминал
    online = client.post("/api/orders", json={"cart": [{"item": "croissant", "variant": "Классический"}]}).json()
    client.post(f"/api/fake-pay/{online['id']}", json={"action": "pay"})                    # 150 ЮKassa
    # как будто платёж прошёл через настоящую ЮKassa (у заглушки id начинается с fake-)
    svc.inv.conn.execute("UPDATE orders SET payment_id = ? WHERE id = ?", ("2f1a".ljust(36, "0"), online["id"]))
    client.post(f"/api/orders/{cookie['id']}/refund", json={"lines": [0], "restock": True})  # −240 наличными

    s = client.get("/api/shift").json()
    m = s["methods"]
    assert (m["cash"]["sales"], m["cash"]["refunds"], m["cash"]["expected"]) == (490, 240, 250)
    assert m["terminal"]["expected"] == 270 and m["yookassa"]["expected"] == 150
    assert s["orders"] == 4 and s["total"] == 670

    # в кассе на 50 ₽ меньше, по терминалу всё сходится
    r = client.post("/api/shift/close", json={"cash_counted": 200, "terminal_reported": 270}).json()
    assert r["cash_diff"] == -50 and r["terminal_diff"] == 0 and r["ok"] is False
    assert r["yookassa_sum"] == 150 and r["orders_count"] == 4

    # следующая смена начинается с нуля
    clock.now += 60
    s2 = client.get("/api/shift").json()
    assert s2["total"] == 0 and s2["opened_at"] == r["closed_at"]
    assert client.get("/api/shifts").json()["shifts"][0]["id"] == r["id"]


def test_stub_payments_are_not_money(client, svc):
    # оплата заглушкой (без ЮKassa) — не деньги: в смену не попадает
    o = client.post("/api/orders", json={"cart": [MEDOVIK]}).json()
    client.post(f"/api/fake-pay/{o['id']}", json={"action": "pay"})
    s = client.get("/api/shift").json()
    assert s["methods"]["yookassa"]["expected"] == 0 and s["total"] == 0


def test_close_shift_validation(client):
    assert client.post("/api/shift/close", json={"cash_counted": -1, "terminal_reported": 0}).status_code == 400
    assert client.post("/api/shift/close", json={"cash_counted": "сто", "terminal_reported": 0}).status_code == 400
    assert client.post("/api/shift/close", json={"cash_counted": 0, "terminal_reported": 0}).json()["ok"] is True


def test_owner_sees_offline_sales_and_shifts(svc, clock):
    svc.create_offline(svc_cart(svc, MEDOVIK), "cash")
    svc.create_offline(svc_cart(svc, LATTE), "terminal")
    svc.close_shift(250, 200)  # по терминалу недостача 70
    agent = OwnerAgent(svc, NoLLM(), NoMCP(), now=lambda: datetime.fromtimestamp(clock.now, MSK))

    s = agent.tool_sales_summary({})
    assert s["paid_count"] == 2 and s["revenue"] == 520 and s["average_check"] == 260
    assert s["by_method"] == {"ЮKassa": {"count": 0, "sum": 0}, "наличные": {"count": 1, "sum": 250},
                              "карта на терминале": {"count": 1, "sum": 270}}

    r = agent.tool_reconcile_payments({})
    assert r["problems_count"] == 0 and r["ok"] == {"cash": 1, "terminal": 1}  # не ошибка, а продажа на кассе

    shifts = agent.tool_shift_reports({})
    assert shifts["shifts"][0]["terminal"] == {"expected": 270, "reported": 200, "diff": -70}
    assert shifts["shifts"][0]["ok"] is False

    top = agent.tool_top_items({})
    assert {t["item"] for t in top["top"]} == {"Медовик", "Латте"}  # продажи на кассе попали в популярное


def svc_cart(svc, line):
    from cafe.orders import line_from_dict
    return [line_from_dict(line)]


def test_barista_page_has_counter_and_shift(client):
    html = client.get("/barista").text
    assert "Продажа на кассе" in html and "Закрыть смену" in html
