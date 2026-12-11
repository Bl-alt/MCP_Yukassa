"""Помощник владельца на поддельном MCP ЮKassa и поддельной модели."""
import functools

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from fastapi.testclient import TestClient

from cafe.inventory import Inventory
from cafe.llm import LLMReply, ToolCall
from cafe.menu import Menu, OrderLine
from cafe.orders import OrderService
from cafe.owner_agent import OwnerAgent
from cafe.payments import FakePayments, ProviderUnavailable
from cafe.web import create_app

ROOT = Path(__file__).resolve().parent.parent
MSK = ZoneInfo("Europe/Moscow")
NOW = datetime(2026, 11, 21, 15, 0, tzinfo=MSK)  # 12:00 UTC


def pay(pid, value, status, created_utc, desc="Заказ x"):
    return {"id": pid.ljust(36, "0"), "status": status, "amount": {"value": f"{value:.2f}", "currency": "RUB"},
            "created_at": created_utc, "description": desc}


PAYMENTS = [
    pay("p1", 460, "succeeded", "2026-11-21T06:17:31.000Z", "Заказ e281dad9: Американо M; Медовик"),
    pay("p2", 640, "succeeded", "2026-11-21T08:51:57.000Z", "Заказ a3545ec6: Латте M"),
    pay("p3", 220, "succeeded", "2026-11-21T08:58:07.000Z", "Заказ c0e29c46: Чай"),
    pay("p4", 190, "pending", "2026-11-21T08:39:52.000Z", "Заказ 403bc4d1: Эспрессо"),
    pay("p5", 250, "canceled", "2026-11-21T07:10:00.000Z", "Заказ old: Медовик"),
    pay("p6", 300, "succeeded", "2026-11-20T10:00:00.000Z", "Заказ вчера: Раф"),
]
REFUNDS = [
    {"id": "r1".ljust(36, "0"), "payment_id": "p1".ljust(36, "0"), "status": "succeeded",
     "amount": {"value": "250.00", "currency": "RUB"}, "created_at": "2026-11-21T07:00:00.000Z",
     "description": "Возврат по заказу e281dad9: Медовик"},
]


class FakeMCP:
    """Применяет фильтры как настоящий сервер и отдаёт страницы по limit."""

    def __init__(self, payments=None, refunds=None):
        self.calls = []
        self.payments = PAYMENTS if payments is None else payments
        self.refunds = REFUNDS if refunds is None else refunds

    def __call__(self, tool, args):
        from cafe.mcp_yookassa import MCPError

        self.calls.append((tool, dict(args)))
        if tool == "get_payment":
            found = [p for p in self.payments if p["id"] == args["id"]]
            if not found:
                raise MCPError("MCP ЮKassa, get_payment: not_found")
            return found[0]
        source = {"get_payments": self.payments, "get_refunds": self.refunds}[tool]
        items = [x for x in source
                 if args.get("created_at_gte", "") <= x["created_at"] <= args.get("created_at_lte", "9999")
                 and (not args.get("status") or x["status"] == args["status"])
                 and (not args.get("payment_id") or x.get("payment_id") == args["payment_id"])]
        start = int(args.get("next_cursor") or 0)
        limit = args.get("limit", 10)
        page = items[start:start + limit]
        nxt = str(start + limit) if start + limit < len(items) else None
        return {"items": page, **({"next_cursor": nxt} if nxt else {})}


class ScriptedLLM:
    name = "scripted"

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def chat(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)


def call(name, **args):
    return LLMReply("", [ToolCall(f"c-{name}", name, args)])


@pytest.fixture
def svc():
    menu = Menu.load()
    inv = Inventory(menu, ":memory:", clock=lambda: NOW.timestamp())
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        inv.load_stock(yaml.safe_load(f))
    return OrderService(inv, FakePayments())


@pytest.fixture
def owner(svc):
    def make(replies=None, mcp=None):
        mcp = mcp if mcp is not None else FakeMCP()
        return OwnerAgent(svc, ScriptedLLM(replies), mcp, now=lambda: NOW), mcp
    return make


def test_summary_today_counts_only_succeeded_and_subtracts_refunds(owner):
    agent, mcp = owner()
    s = agent.tool_sales_summary({})
    assert s["paid_count"] == 3
    assert s["revenue"] == 1320
    assert s["average_check"] == 440
    assert s["refunds_count"] == 1 and s["refunds_sum"] == 250
    assert s["net_revenue"] == 1070
    assert s["busiest_hour"].startswith("11:00–12:00 (2")  # 08:5x UTC = 11:5x МСК
    # «сегодня» по Москве: 00:00 МСК = 21:00 UTC предыдущего дня
    assert mcp.calls[0] == ("get_payments", {"created_at_gte": "2026-11-20T21:00:00.000Z",
                                            "created_at_lte": "2026-11-21T20:59:59.999Z",
                                            "status": "succeeded", "limit": 100})


def test_summary_yesterday(owner):
    agent, _ = owner()
    s = agent.tool_sales_summary({"date_from": "2026-11-20"})
    assert s["paid_count"] == 1 and s["revenue"] == 300


def test_summary_pages_through_all_payments(owner, monkeypatch):
    agent, mcp = owner()
    monkeypatch.setattr("cafe.owner_agent.MAX_PAGES", 10)
    original = mcp.__call__

    def small_pages(tool, args):
        return original(tool, {**args, "limit": 1})  # сервер отдаёт по одному
    agent.mcp_call = small_pages
    assert agent.tool_sales_summary({})["revenue"] == 1320


def test_find_payment_by_amount_and_time(owner):
    agent, mcp = owner()
    r = agent.tool_yookassa_get_payments({"date_from": "2026-11-21 11:30", "date_to": "2026-11-21 12:00",
                                          "min_amount": 200, "max_amount": 250})
    assert r["found"] == 1
    assert r["payments"][0]["amount"] == 220
    assert r["payments"][0]["time"] == "21.11 11:58"   # показано по Москве
    assert mcp.calls[0][1]["created_at_gte"] == "2026-11-21T08:30:00.000Z"


def test_pending_payments(owner):
    agent, _ = owner()
    r = agent.tool_yookassa_get_payments({"status": "pending"})
    assert [p["amount"] for p in r["payments"]] == [190]
    assert r["sum"] == 190


def test_found_sum_counts_all_not_only_shown(owner):
    agent, _ = owner()
    r = agent.tool_yookassa_get_payments({"status": "succeeded", "limit": 1})
    assert r["shown"] == 1 and r["found"] == 3 and r["sum"] == 1320


def test_get_payment_and_refunds(owner):
    agent, _ = owner()
    assert agent.tool_yookassa_get_payment({"id": "p2".ljust(36, "0")})["payment"]["amount"] == 640
    assert "36 символов" in agent.tool_yookassa_get_payment({"id": "p2"})["error"]
    refunds = agent.tool_yookassa_get_refunds({})
    assert refunds["found"] == 1 and refunds["sum"] == 250
    by_payment = agent.tool_yookassa_get_refunds({"payment_id": "p1".ljust(36, "0")})
    assert by_payment["found"] == 1


def test_bad_date_is_tool_error(owner):
    agent, _ = owner()
    assert "дату" in agent.run_tool("sales_summary", {"date_from": "вчера"})["error"]


def test_mcp_down_is_tool_error(owner):
    def down(tool, args):
        raise ProviderUnavailable("MCP ЮKassa недоступен")
    agent, _ = owner(mcp=down)
    assert "недоступен" in agent.run_tool("sales_summary", {})["error"]


def test_refunds_fall_back_to_api_when_mcp_forbids(svc):
    from cafe.mcp_yookassa import MCPError

    fake = FakeMCP()

    def mcp(tool, args):
        if tool == "get_refunds":  # так отвечает настоящий тестовый магазин
            raise MCPError("MCP ЮKassa, get_refunds: forbidden Unspecified error. Transaction forbidden")
        return fake(tool, args)

    seen = {}

    def api(**flt):
        seen.update(flt)
        return REFUNDS

    agent = OwnerAgent(svc, ScriptedLLM(), mcp, now=lambda: NOW, refunds_api=api)
    s = agent.tool_sales_summary({})
    assert s["refunds_sum"] == 250 and s["net_revenue"] == 1070
    assert "API ЮKassa" in s["via"] and s["via"].startswith("MCP ЮKassa → get_payments")
    assert seen["status"] == "succeeded" and seen["created_at_gte"] == "2026-11-20T21:00:00.000Z"
    assert "API ЮKassa" in agent.tool_yookassa_get_refunds({})["via"]
    # после первого «forbidden» в MCP за возвратами больше не ходим — экономим секунды
    assert sum(1 for t, _ in fake.calls if t == "get_refunds") == 0
    calls_before = len(fake.calls)
    agent.tool_yookassa_get_refunds({})
    assert len(fake.calls) == calls_before


def test_refunds_forbidden_without_fallback_is_clear(svc):
    from cafe.mcp_yookassa import MCPError

    def mcp(tool, args):
        raise MCPError("forbidden")

    agent = OwnerAgent(svc, ScriptedLLM(), mcp, now=lambda: NOW)
    assert "YOOKASSA_SECRET_KEY" in agent.run_tool("yookassa_get_refunds", {})["error"]


def test_no_mcp_configured(svc):
    agent = OwnerAgent(svc, ScriptedLLM(), None, now=lambda: NOW)
    assert "YOOKASSA_MCP_TOKEN" in agent.run_tool("yookassa_get_payments", {})["error"]


def test_top_items_and_stock(owner, svc):
    agent, _ = owner()
    for cart in ([OrderLine("latte", "M", qty=2), OrderLine("medovik")], [OrderLine("latte", "L")]):
        order = svc.create(cart, "/order/{order_id}")
        svc.payments.complete(order["payment_id"])
        svc.refresh(order["id"])
    top = agent.tool_top_items({})
    assert top["orders"] == 2
    assert top["top"][0] == {"item": "Латте", "qty": 3, "revenue": 270 * 2 + 320}
    stock = agent.tool_stock_status({})
    assert "Наполеон (порция)" in stock["out"]
    assert any(x.startswith("Молоко овсяное") for x in stock["low"])


def _order(svc, oid, status, total, payment_id, created_utc="2026-11-21T09:00:00+00:00"):
    created = datetime.fromisoformat(created_utc).timestamp()
    svc.inv.conn.execute(
        "INSERT INTO orders (id, status, cart, total, payment_id, payment_url, created_at, expires_at) "
        "VALUES (?, ?, '[]', ?, ?, '', ?, ?)", (oid, status, total, payment_id, created, created + 300))


def test_reconcile_finds_every_kind_of_mismatch(svc):
    P = lambda pid: pid.ljust(36, "0")  # noqa: E731
    payments = [
        pay("p1", 460, "succeeded", "2026-11-21T06:00:00.000Z"),
        pay("p2", 640, "succeeded", "2026-11-21T07:00:00.000Z"),
        pay("p3", 220, "succeeded", "2026-11-21T08:00:00.000Z"),   # оплатили отменённый
        pay("p4", 190, "pending", "2026-11-21T08:10:00.000Z"),
        pay("p5", 250, "canceled", "2026-11-21T08:20:00.000Z"),
        pay("p6", 300, "succeeded", "2026-11-20T20:59:00.000Z"),   # на границе: вчера по UTC... и МСК
        pay("p9", 120, "succeeded", "2026-11-21T09:30:00.000Z"),   # оплата без заказа
        pay("pa", 450, "succeeded", "2026-11-21T09:40:00.000Z"),   # сумма не та
        pay("pb", 330, "pending", "2026-11-21T09:50:00.000Z"),     # отдали без оплаты
    ]
    _order(svc, "o1", "ready", 460, P("p1"))
    _order(svc, "o2", "paid", 640, P("p2"))
    _order(svc, "o3", "cancelled", 220, P("p3"))
    _order(svc, "o4", "awaiting_payment", 190, P("p4"))
    _order(svc, "o5", "cancelled", 250, P("p5"))
    _order(svc, "o6", "ready", 300, P("p6"), created_utc="2026-11-20T21:00:30+00:00")  # заказ сегодня по МСК
    _order(svc, "o7", "paid", 270, P("lost"))                  # платёж не найти
    _order(svc, "o8", "ready", 150, "fake-o8")                 # оплата заглушкой
    _order(svc, "oa", "ready", 500, P("pa"))
    _order(svc, "ob", "ready", 330, P("pb"))
    _order(svc, "oy", "ready", 999, P("p6"), created_utc="2026-11-19T10:00:00+00:00")  # другой день — не смотрим

    mcp = FakeMCP(payments=payments, refunds=[])
    agent = OwnerAgent(svc, ScriptedLLM(), mcp, now=lambda: NOW)
    r = agent.tool_reconcile_payments({})

    assert r["orders_checked"] == 10
    assert r["ok"] == {"paid_and_served": 2, "paid_in_work": 1, "awaiting_payment": 1,
                       "cancelled_unpaid": 1, "test_stub": 1}
    probs = r["problems"]
    assert [x["order"] for x in probs["оплачен, но заказ отменён"]] == ["o3"]
    assert [x["payment"]["amount"] for x in probs["оплата без заказа"]] == [120]
    assert [x["order"] for x in probs["сумма не совпадает"]] == ["oa"]
    assert [x["order"] for x in probs["заказ отдан или в работе без оплаты"]] == ["ob"]
    assert [x["order"] for x in probs["платёж заказа не найден в ЮKassa"]] == ["o7"]
    assert r["problems_count"] == 5
    assert "верните деньги" in probs["оплачен, но заказ отменён"][0]["action"]
    # p6 не попал в выборку за сегодня — дозапрошен по id, заказ o6 сверен
    assert ("get_payment", {"id": P("p6")}) in mcp.calls
    assert "MCP ЮKassa" in r["via"]


def test_reconcile_all_good(svc):
    _order(svc, "o1", "ready", 460, "p1".ljust(36, "0"))
    agent = OwnerAgent(svc, ScriptedLLM(), FakeMCP(payments=[pay("p1", 460, "succeeded", "2026-11-21T06:00:00.000Z")]),
                       now=lambda: NOW)
    r = agent.tool_reconcile_payments({})
    assert r["problems_count"] == 0 and r["problems"] == {} and r["ok"] == {"paid_and_served": 1}


def test_reconcile_refunds_are_fine(svc):
    _order(svc, "o1", "refunded", 460, "p1".ljust(36, "0"))
    _order(svc, "o2", "refund_needed", 250, "p2".ljust(36, "0"))
    mcp = FakeMCP(payments=[pay("p1", 460, "succeeded", "2026-11-21T06:00:00.000Z"),
                            pay("p2", 250, "succeeded", "2026-11-21T06:30:00.000Z")])
    r = OwnerAgent(svc, ScriptedLLM(), mcp, now=lambda: NOW).tool_reconcile_payments({})
    assert r["ok"] == {"refunded": 1}
    assert [x["order"] for x in r["problems"]["ждёт возврата денег"]] == ["o2"]


def test_dialog_uses_tool_numbers(owner):
    agent, _ = owner([call("sales_summary"), LLMReply("Сегодня выручка 1320 ₽, 3 оплаты, средний чек 440 ₽.")])
    out = agent.reply(agent.new_session("s"), "Сколько заработали сегодня?")
    assert out["reply"].startswith("Сегодня выручка 1320")
    assert out["steps"][0]["result"]["via"] == "MCP ЮKassa → get_payments, get_refunds"


def test_invented_numbers_trigger_retry(owner):
    agent, _ = owner([
        call("sales_summary"),
        LLMReply("Сегодня выручка 15 000 ₽."),                     # выдумала
        LLMReply("Сегодня выручка 1320 ₽, чистыми 1070 ₽."),
    ])
    out = agent.reply(agent.new_session("s"), "Сколько заработали сегодня?")
    assert "1320" in out["reply"]
    assert agent.llm.calls[2][-1]["role"] == "system" and "15 000" in agent.llm.calls[2][-1]["content"]


def test_dates_from_question_are_not_flagged(owner):
    agent, _ = owner([call("sales_summary", date_from="2026-11-20"), LLMReply("20 ноября выручка 300 ₽.")])
    assert agent.reply(agent.new_session("s"), "Сколько было 20 ноября?")["reply"] == "20 ноября выручка 300 ₽."


def test_system_prompt_knows_today_in_moscow(owner):
    agent, _ = owner()
    system = agent.new_session("s").messages[0]["content"]
    assert "«Сегодня» = 2026-11-21" in system and "«вчера» = 2026-11-20" in system and "суббота" in system


def test_owner_api(svc, monkeypatch):
    # время помощника фиксируем: платежи FakeMCP привязаны к NOW, а не к сегодняшней дате
    monkeypatch.setattr("cafe.web.OwnerAgent", functools.partial(OwnerAgent, now=lambda: NOW))
    llm = ScriptedLLM([call("sales_summary"), LLMReply("Выручка сегодня 1320 ₽.")])
    with TestClient(create_app(svc, background=False, llm=llm, mcp_call=FakeMCP())) as client:
        assert client.get("/owner").status_code == 200
        assert client.post("/api/owner/reset", json={}).json()["mcp"] is True
        r = client.post("/api/owner/message", json={"text": "Сколько заработали?"}).json()
        assert r["reply"] == "Выручка сегодня 1320 ₽."
        assert r["steps"][0]["via"].startswith("MCP ЮKassa")
        assert client.post("/api/owner/message", json={"text": ""}).status_code == 400
