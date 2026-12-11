"""Клиент ЮKassa на поддельном HTTP-транспорте: проверяем запросы и защиту от боевого магазина без сети."""

import base64
import json

import httpx
import pytest

from cafe.payments import (
    FakePayments, LiveShopError, PaymentError, ProviderUnavailable, YooKassaPayments, from_env,
)


def make_client(handler, allow_live=False):
    return YooKassaPayments("123456", "test_secret", allow_live=allow_live, transport=httpx.MockTransport(handler))


def payment_json(test=True, status="pending"):
    return {
        "id": "2f1a-pay",
        "status": status,
        "test": test,
        "amount": {"value": "330.00", "currency": "RUB"},
        "confirmation": {"type": "redirect", "confirmation_url": "https://yoomoney.ru/checkout/payments/v2/contract?orderId=2f1a"},
    }


def test_create_payment_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["request"] = request
        return httpx.Response(200, json=payment_json())

    payment = make_client(handler).create("abc123", 330, "Заказ abc123: Латте M", "http://127.0.0.1:8000/order/abc123")
    assert payment.id == "2f1a-pay"
    assert payment.status == "pending"
    assert payment.confirmation_url.startswith("https://yoomoney.ru/")

    r = seen["request"]
    assert r.method == "POST"
    assert str(r.url) == "https://api.yookassa.ru/v3/payments"
    assert r.headers["Idempotence-Key"] == "order-abc123"
    assert r.headers["Authorization"] == "Basic " + base64.b64encode(b"123456:test_secret").decode()
    body = json.loads(r.content)
    assert body["amount"] == {"value": "330.00", "currency": "RUB"}
    assert body["capture"] is True
    assert body["confirmation"] == {"type": "redirect", "return_url": "http://127.0.0.1:8000/order/abc123"}
    assert body["metadata"] == {"order_id": "abc123"}


def test_status():
    def handler(request):
        assert request.url.path == "/v3/payments/2f1a-pay"
        return httpx.Response(200, json=payment_json(status="succeeded"))

    assert make_client(handler).status("2f1a-pay") == "succeeded"


def test_refund_request():
    seen = {}

    def handler(request):
        seen["request"] = request
        return httpx.Response(200, json={"id": "ref-1", "status": "succeeded", "payment_id": "2f1a-pay"})

    refund = make_client(handler).refund("2f1a-pay", 250, "Возврат по заказу abc", "refund-abc-1x1")
    assert (refund.id, refund.status) == ("ref-1", "succeeded")
    r = seen["request"]
    assert str(r.url) == "https://api.yookassa.ru/v3/refunds"
    assert r.headers["Idempotence-Key"] == "refund-abc-1x1"
    assert json.loads(r.content) == {
        "payment_id": "2f1a-pay",
        "amount": {"value": "250.00", "currency": "RUB"},
        "description": "Возврат по заказу abc",
    }


def test_list_refunds_pages_and_filters():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        if "cursor" not in request.url.params:
            return httpx.Response(200, json={"items": [{"id": "r1"}], "next_cursor": "c2"})
        return httpx.Response(200, json={"items": [{"id": "r2"}]})

    items = make_client(handler).list_refunds(created_at_gte="2026-11-20T21:00:00.000Z", status="succeeded")
    assert [i["id"] for i in items] == ["r1", "r2"]
    assert seen[0] == {"limit": "100", "created_at.gte": "2026-11-20T21:00:00.000Z", "status": "succeeded"}
    assert seen[1]["cursor"] == "c2"


def test_test_shop_passes():
    client = make_client(lambda r: httpx.Response(200, json={"account_id": "123456", "test": True, "status": "enabled"}))
    assert client.ensure_test_shop()["test"] is True


def test_live_shop_is_refused():
    client = make_client(lambda r: httpx.Response(200, json={"account_id": "123456", "test": False}))
    with pytest.raises(LiveShopError):
        client.ensure_test_shop()
    allowed = make_client(lambda r: httpx.Response(200, json={"account_id": "123456", "test": False}), allow_live=True)
    assert allowed.ensure_test_shop()["test"] is False


def test_live_payment_is_refused():
    client = make_client(lambda r: httpx.Response(200, json=payment_json(test=False)))
    with pytest.raises(LiveShopError):
        client.create("abc", 100, "x", "http://127.0.0.1/")


def test_wrong_keys():
    client = make_client(lambda r: httpx.Response(401, json={"type": "error", "code": "invalid_credentials"}))
    with pytest.raises(PaymentError, match="неверный shopId или секретный ключ"):
        client.shop_info()


def test_api_error_description():
    client = make_client(lambda r: httpx.Response(400, json={"type": "error", "description": "Invalid return_url"}))
    with pytest.raises(PaymentError, match="Invalid return_url"):
        client.create("abc", 100, "x", "bad")


def test_flaky_network_is_retried(monkeypatch):
    monkeypatch.setattr("cafe.payments.time.sleep", lambda s: None)
    attempts = []

    def handler(request):
        attempts.append(request.headers.get("Idempotence-Key"))
        if len(attempts) < 3:
            raise httpx.ConnectTimeout("handshake timed out")
        return httpx.Response(200, json=payment_json())

    payment = make_client(handler).create("abc", 100, "x", "http://127.0.0.1/")
    assert payment.id == "2f1a-pay"
    assert attempts == ["order-abc"] * 3  # тот же ключ: ЮKassa не создаст второй платёж


def test_network_error(monkeypatch):
    monkeypatch.setattr("cafe.payments.time.sleep", lambda s: None)

    def handler(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(ProviderUnavailable, match="недоступна"):
        make_client(handler).status("x")
    with pytest.raises(ProviderUnavailable):
        make_client(lambda r: httpx.Response(503, text="busy")).status("x")


def test_from_env(monkeypatch):
    monkeypatch.delenv("YOOKASSA_SHOP_ID", raising=False)
    monkeypatch.delenv("YOOKASSA_SECRET_KEY", raising=False)
    monkeypatch.delenv("YOOKASSA_MCP_TOKEN", raising=False)
    monkeypatch.delenv("PAYMENTS_BACKEND", raising=False)
    assert isinstance(from_env(), FakePayments)
    monkeypatch.setenv("YOOKASSA_SHOP_ID", "123")
    monkeypatch.setenv("YOOKASSA_SECRET_KEY", "test_x")
    provider = from_env()
    assert isinstance(provider, YooKassaPayments)
    assert provider.allow_live is False
