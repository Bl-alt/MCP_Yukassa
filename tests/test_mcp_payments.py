"""Платежи через MCP ЮKassa на поддельном MCP-сервере: формат вызовов, сбои сети, возвраты."""

import pytest

from cafe.mcp_yookassa import MCPError, MCPPayments, YooKassaMCP, _describe
from cafe.payments import FakePayments, PaymentError, ProviderUnavailable, Refund, YooKassaPayments, from_env

URL = "https://yoomoney.ru/checkout/payments/v2/contract?orderId=32939b0f"


class FakeMCP:
    """Поддельный MCP-сервер: запоминает вызовы, отвечает по сценарию."""

    def __init__(self, script=None):
        self.calls = []
        self.script = script or {}

    def __call__(self, tool, args):
        self.calls.append((tool, args))
        handler = self.script.get(tool)
        if isinstance(handler, list):
            handler = handler.pop(0)
        if isinstance(handler, Exception):
            raise handler
        if callable(handler):
            return handler(args)
        return handler


def payment(pid="32939b0f-000f-5001-9000-131c25b0a240", status="pending", desc="Заказ abc: Латте M"):
    return {"id": pid, "status": status, "amount": {"value": "270.00", "currency": "RUB"},
            "confirmation_url": URL, "description": desc}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def test_create_payment_via_mcp():
    mcp = FakeMCP({"create_payment": payment()})
    p = MCPPayments(mcp).create("abc", 270, "Заказ abc: Латте M", "http://ignored")
    assert (p.id, p.status, p.confirmation_url) == ("32939b0f-000f-5001-9000-131c25b0a240", "pending", URL)
    assert mcp.calls == [("create_payment", {
        "amount": {"value": "270.00", "currency": "RUB"},
        "description": "Заказ abc: Латте M",
    })]


def test_description_always_has_order_id_and_fits_128():
    mcp = FakeMCP({"create_payment": payment()})
    MCPPayments(mcp).create("abc", 270, "Латте M; " * 30, "")
    desc = mcp.calls[0][1]["description"]
    assert desc.startswith("Заказ abc: ") and len(desc) == 128


def test_network_failure_finds_already_created_payment():
    # create_payment дошёл до ЮKassa, а ответ потерялся. Повторять нельзя: будет второй платёж
    mcp = FakeMCP({
        "create_payment": ProviderUnavailable("обрыв"),
        "get_payments": {"items": [payment(pid="other", desc="Заказ zzz: Чай"), payment()]},
    })
    p = MCPPayments(mcp).create("abc", 270, "Заказ abc: Латте M", "")
    assert p.id == "32939b0f-000f-5001-9000-131c25b0a240"
    assert [c[0] for c in mcp.calls] == ["create_payment", "get_payments"]  # без второго create


def test_network_failure_retries_when_payment_not_found():
    mcp = FakeMCP({
        "create_payment": [ProviderUnavailable("обрыв"), payment()],
        "get_payments": {"items": []},
    })
    p = MCPPayments(mcp).create("abc", 270, "Заказ abc: Латте M", "")
    assert p.confirmation_url == URL
    assert [c[0] for c in mcp.calls] == ["create_payment", "get_payments", "create_payment"]


def test_network_down_completely():
    mcp = FakeMCP({"create_payment": ProviderUnavailable("обрыв"), "get_payments": ProviderUnavailable("обрыв")})
    with pytest.raises(ProviderUnavailable, match="не создан"):
        MCPPayments(mcp).create("abc", 270, "x", "")


def test_missing_confirmation_url():
    mcp = FakeMCP({"create_payment": {"id": "x", "status": "pending"}})
    with pytest.raises(PaymentError, match="ссылку"):
        MCPPayments(mcp).create("abc", 270, "x", "")


def test_status_via_mcp_is_cached_briefly():
    clock = Clock()
    mcp = FakeMCP({"get_payment": [payment(status="pending"), payment(status="succeeded")]})
    provider = MCPPayments(mcp, clock=clock)
    assert provider.status("p1") == "pending"
    clock.now += 1
    assert provider.status("p1") == "pending"   # из кеша: киоск опрашивает часто
    assert len(mcp.calls) == 1
    clock.now += 2
    assert provider.status("p1") == "succeeded"
    assert mcp.calls[0] == ("get_payment", {"id": "p1"})


def test_refund_goes_through_rest_api():
    class Rest:
        def refund(self, payment_id, amount, description, key):
            self.args = (payment_id, amount, key)
            return Refund("r1", "succeeded")

    rest = Rest()
    provider = MCPPayments(FakeMCP(), rest=rest)
    assert provider.refund("p1", 250, "Возврат", "k1").id == "r1"
    assert rest.args == ("p1", 250, "k1")


def test_refund_without_api_keys_is_clear_error():
    with pytest.raises(PaymentError, match="YOOKASSA_SECRET_KEY"):
        MCPPayments(FakeMCP()).refund("p1", 250, "x", "k")


def test_from_env_prefers_mcp(monkeypatch):
    for var in ("YOOKASSA_SHOP_ID", "YOOKASSA_SECRET_KEY", "YOOKASSA_MCP_TOKEN", "PAYMENTS_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("YOOKASSA_MCP_TOKEN", "tok")
    provider = from_env()
    assert isinstance(provider, MCPPayments) and provider.rest is None
    monkeypatch.setenv("YOOKASSA_SHOP_ID", "1")
    monkeypatch.setenv("YOOKASSA_SECRET_KEY", "test_x")
    assert isinstance(from_env().rest, YooKassaPayments)
    monkeypatch.setenv("PAYMENTS_BACKEND", "api")
    assert isinstance(from_env(), YooKassaPayments)
    for var in ("YOOKASSA_SHOP_ID", "YOOKASSA_SECRET_KEY", "YOOKASSA_MCP_TOKEN", "PAYMENTS_BACKEND"):
        monkeypatch.delenv(var)
    assert isinstance(from_env(), FakePayments)


def test_mcp_transport_errors_become_provider_unavailable(monkeypatch):
    client = YooKassaMCP("tok", url="https://127.0.0.1:9", timeout=1)

    async def boom(tool, args):
        raise BaseExceptionGroup("unhandled errors in a TaskGroup", [ConnectionError("handshake timed out")])

    monkeypatch.setattr(client, "_call", boom)
    with pytest.raises(ProviderUnavailable, match="handshake timed out"):
        client.call("get_payment", {"id": "x"})


def test_read_tools_retried_create_not(monkeypatch):
    monkeypatch.setattr("cafe.mcp_yookassa.time.sleep", lambda s: None)
    client = YooKassaMCP("tok")
    attempts = []

    def flaky(tool, args):
        attempts.append(tool)
        if len(attempts) < 3:
            raise ProviderUnavailable("handshake timed out")
        return {"ok": True}

    monkeypatch.setattr(client, "_call_once", flaky)
    assert client.call("get_payments", {}) == {"ok": True}
    assert attempts == ["get_payments"] * 3

    attempts.clear()
    with pytest.raises(ProviderUnavailable):
        client.call("create_payment", {})
    assert attempts == ["create_payment"]  # без повтора: иначе риск второго платежа


def test_mcp_tool_error_passes_through(monkeypatch):
    client = YooKassaMCP("tok")

    async def tool_error(tool, args):
        raise MCPError("MCP ЮKassa, get_payment: not found")

    monkeypatch.setattr(client, "_call", tool_error)
    with pytest.raises(MCPError, match="not found"):
        client.call("get_payment", {"id": "x"})


def test_describe_unwraps_exception_group():
    e = BaseExceptionGroup("g", [BaseExceptionGroup("inner", [TimeoutError("read timeout")])])
    assert _describe(e) == "TimeoutError: read timeout"
