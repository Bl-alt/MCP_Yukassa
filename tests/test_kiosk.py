"""API голосового киоска на поддельной модели."""

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from cafe.inventory import Inventory
from cafe.llm import LLMError, LLMReply, ToolCall
from cafe.menu import Menu
from cafe.orders import OrderService
from cafe.payments import FakePayments
from cafe.web import create_app

ROOT = Path(__file__).resolve().parent.parent


class ScriptedLLM:
    name = "scripted"

    def __init__(self):
        self.replies = []

    def chat(self, messages, tools):
        if not self.replies:
            raise AssertionError("неожиданный вызов модели")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, **args):
    return LLMReply("", [ToolCall(f"c-{name}", name, args)])


@pytest.fixture
def setup():
    menu = Menu.load()
    inv = Inventory(menu, ":memory:")
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        inv.load_stock(yaml.safe_load(f))
    svc = OrderService(inv, FakePayments())
    llm = ScriptedLLM()
    with TestClient(create_app(svc, background=False, llm=llm)) as client:
        yield client, llm, svc


def test_kiosk_page_opens(setup):
    client, _, _ = setup
    r = client.get("/kiosk")
    assert r.status_code == 200 and "Голосовой заказ" in r.text


def test_dialog_to_paid_order(setup):
    client, llm, svc = setup
    llm.replies = [
        call("add_to_cart", items=[{"item": "latte", "size": "L", "qty": 1}, {"item": "medovik", "qty": 1}]),
        LLMReply("Латте большой и медовик, 570 рублей. Что-нибудь ещё?"),
    ]
    r = client.post("/api/kiosk/message", json={"text": "большой латте и медовик"}).json()
    sid = r["session_id"]
    assert r["reply"].startswith("Латте большой")
    assert r["cart"]["total"] == 570
    assert r["steps"][0]["tool"] == "add_to_cart"
    assert r["order"] is None

    llm.replies = [call("place_order"), LLMReply("Латте и медовик, 570 рублей. Оформляем?")]
    r = client.post("/api/kiosk/message", json={"session_id": sid, "text": "это всё"}).json()
    assert r["order"] is None  # сначала вопрос «Оформляем?»

    llm.replies = [call("place_order"), LLMReply("QR-код для оплаты на экране.")]
    r = client.post("/api/kiosk/message", json={"session_id": sid, "text": "да"}).json()
    order = r["order"]
    assert order["status"] == "awaiting_payment" and order["total"] == 570
    assert order["payment_url"] == f"http://testserver/pay/{order['id']}"

    qr = client.get(order["qr_url"])
    assert qr.status_code == 200 and qr.headers["content-type"].startswith("image/svg+xml")
    assert qr.text.startswith('<svg xmlns="http://www.w3.org/2000/svg"')  # без xmlns <img> не покажет

    svc.payments.complete(svc.get(order["id"])["payment_id"])
    state = client.get(f"/api/kiosk/state?session_id={sid}").json()
    assert state["order"]["status"] == "paid"
    assert svc.inv.qty("medovik") == 1


def test_sessions_are_separate(setup):
    client, llm, _ = setup
    llm.replies = [call("add_to_cart", items=[{"item": "cookie", "qty": 1}]), LLMReply("Печенье.")]
    a = client.post("/api/kiosk/message", json={"text": "печенье"}).json()
    llm.replies = [LLMReply("Что будете заказывать?")]
    b = client.post("/api/kiosk/message", json={"text": "привет"}).json()
    assert a["session_id"] != b["session_id"]
    assert a["cart"]["total"] == 120 and b["cart"]["total"] == 0


def test_reset_and_unknown_session(setup):
    client, llm, _ = setup
    llm.replies = [LLMReply("Здравствуйте!")]
    sid = client.post("/api/kiosk/message", json={"text": "привет"}).json()["session_id"]
    r = client.post("/api/kiosk/reset", json={"session_id": sid}).json()
    assert r["ok"] and "Зерно" in r["greeting"]
    assert client.get(f"/api/kiosk/state?session_id={sid}").status_code == 404


def test_model_down_is_503(setup):
    client, llm, _ = setup
    llm.replies = [LLMError("Ollama недоступна")]
    r = client.post("/api/kiosk/message", json={"text": "латте"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_empty_text_is_400(setup):
    client, _, _ = setup
    assert client.post("/api/kiosk/message", json={"text": "   "}).status_code == 400
    assert client.post("/api/kiosk/message", json={}).status_code == 400


def test_qr_only_for_existing_order(setup):
    client, _, _ = setup
    assert client.get("/api/orders/nope/qr").status_code == 404


def test_session_expires(setup):
    client, llm, _ = setup
    sessions = client.app.state.sessions
    llm.replies = [LLMReply("Здравствуйте!")]
    sid = client.post("/api/kiosk/message", json={"text": "привет"}).json()["session_id"]
    sessions.get(sid).updated_at -= 31 * 60  # клиент ушёл полчаса назад
    assert client.get(f"/api/kiosk/state?session_id={sid}").status_code == 404
