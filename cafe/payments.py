"""Платёжные провайдеры.

FakePayments — тестовая заглушка: «оплата» на нашей же странице /pay/<order_id>.
YooKassaPayments — настоящий платёж через API ЮKassa (тестовый магазин + тестовые карты).

Выбор: если в окружении есть YOOKASSA_SHOP_ID и YOOKASSA_SECRET_KEY, работает ЮKassa.
По умолчанию разрешён только тестовый магазин: для боевого нужно явно задать YOOKASSA_ALLOW_LIVE=1.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

# Статусы платежа, как в ЮKassa: pending | waiting_for_capture | succeeded | canceled
FINAL_STATUSES = {"succeeded", "canceled"}

# Сколько ЮKassa держит неоплаченный платёж (банковская карта, ЮMoney), потом отменяет сама.
PROVIDER_PAYMENT_TTL = 60 * 60


@dataclass
class Payment:
    id: str
    status: str
    confirmation_url: str


@dataclass
class Refund:
    id: str
    status: str  # pending | succeeded | canceled


class PaymentError(Exception):
    pass


class ProviderUnavailable(PaymentError):
    """Сеть или ЮKassa временно недоступны: стоит повторить позже."""


class PaymentProvider(Protocol):
    name: str

    def create(self, order_id: str, amount: int, description: str, return_url: str) -> Payment: ...

    def status(self, payment_id: str) -> str: ...

    def refund(self, payment_id: str, amount: int, description: str, key: str) -> Refund: ...


class FakePayments:
    name = "fake"

    def __init__(self) -> None:
        self._status: dict[str, str] = {}

    def create(self, order_id: str, amount: int, description: str, return_url: str) -> Payment:
        payment_id = f"fake-{order_id}"
        self._status[payment_id] = "pending"
        return Payment(payment_id, "pending", f"/pay/{order_id}")

    def status(self, payment_id: str) -> str:
        if payment_id not in self._status:
            raise PaymentError(f"Нет платежа {payment_id}")
        return self._status[payment_id]

    def complete(self, payment_id: str, succeeded: bool = True) -> None:
        """Кнопка «Оплатить»/«Отменить» на тестовой странице."""
        if self._status.get(payment_id) != "pending":
            raise PaymentError("Платёж уже завершён")
        self._status[payment_id] = "succeeded" if succeeded else "canceled"

    def refund(self, payment_id: str, amount: int, description: str, key: str) -> Refund:
        if self._status.get(payment_id) != "succeeded":
            raise PaymentError("Вернуть можно только успешный платёж")
        return Refund(f"fake-refund-{key}", "succeeded")


class LiveShopError(PaymentError):
    """Ключи от боевого магазина, а боевой режим не разрешён."""


class YooKassaPayments:
    name = "yookassa"
    API = "https://api.yookassa.ru/v3"

    def __init__(self, shop_id: str, secret_key: str, allow_live: bool = False, timeout: float = 15,
                 transport: httpx.BaseTransport | None = None):
        self.allow_live = allow_live
        self.client = httpx.Client(auth=(shop_id, secret_key), timeout=timeout, transport=transport)
        self.shop: dict[str, Any] | None = None

    RETRIES = 3

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        # Сеть до api.yookassa.ru бывает нестабильной (обрывы TLS-рукопожатия), поэтому повторяем.
        # Для POST это безопасно: Idempotence-Key не даст создать второй платёж или возврат.
        last: Exception | None = None
        for attempt in range(self.RETRIES):
            try:
                r = self.client.request(method, f"{self.API}{path}", **kwargs)
                break
            except httpx.HTTPError as e:
                last = e
                if attempt + 1 < self.RETRIES:
                    time.sleep(0.5 * (attempt + 1))
        else:
            raise ProviderUnavailable(f"ЮKassa недоступна: {last}") from last
        if r.status_code >= 500:
            raise ProviderUnavailable(f"ЮKassa {r.status_code}: временная ошибка, повторите позже")
        if r.status_code == 401:
            raise PaymentError("ЮKassa: неверный shopId или секретный ключ (401)")
        if r.status_code >= 400:
            try:
                detail = r.json().get("description") or r.text
            except ValueError:
                detail = r.text
            raise PaymentError(f"ЮKassa {r.status_code}: {detail[:300]}")
        return r.json()

    def shop_info(self) -> dict[str, Any]:
        """GET /me: настройки магазина, в том числе признак test."""
        self.shop = self._request("GET", "/me")
        return self.shop

    def ensure_test_shop(self) -> dict[str, Any]:
        """Проверяет ключи и отказывается работать с боевым магазином без YOOKASSA_ALLOW_LIVE=1."""
        shop = self.shop_info()
        if shop.get("test") is not True and not self.allow_live:
            raise LiveShopError(
                "Ключи от боевого магазина ЮKassa. Для проверки нужен тестовый магазин. "
                "Если вы точно хотите принимать реальные деньги, задайте YOOKASSA_ALLOW_LIVE=1."
            )
        return shop

    def create(self, order_id: str, amount: int, description: str, return_url: str) -> Payment:
        body = {
            "amount": {"value": f"{amount:.2f}", "currency": "RUB"},
            "capture": True,
            "confirmation": {"type": "redirect", "return_url": return_url},
            "description": description[:128],
            "metadata": {"order_id": order_id},
        }
        # Idempotence-Key = order_id: повторный запрос по тому же заказу не создаст второй платёж
        data = self._request("POST", "/payments", json=body, headers={"Idempotence-Key": f"order-{order_id}"})
        if data.get("test") is not True and not self.allow_live:
            raise LiveShopError(f"ЮKassa создала боевой платёж {data.get('id')}, а боевой режим не разрешён")
        return Payment(data["id"], data["status"], data["confirmation"]["confirmation_url"])

    def status(self, payment_id: str) -> str:
        return self._request("GET", f"/payments/{payment_id}")["status"]

    def payment(self, payment_id: str) -> dict[str, Any]:
        return self._request("GET", f"/payments/{payment_id}")

    def list_refunds(self, created_at_gte: str | None = None, created_at_lte: str | None = None,
                     payment_id: str | None = None, status: str | None = None, max_pages: int = 10) -> list[dict[str, Any]]:
        """GET /refunds со всеми страницами. Запасной путь: в MCP get_refunds бывает запрещён."""
        params: dict[str, Any] = {"limit": 100}
        for key, value in (("created_at.gte", created_at_gte), ("created_at.lte", created_at_lte),
                           ("payment_id", payment_id), ("status", status)):
            if value:
                params[key] = value
        items: list[dict[str, Any]] = []
        for _ in range(max_pages):
            page = self._request("GET", "/refunds", params=params)
            items += page.get("items", [])
            if not page.get("next_cursor"):
                break
            params["cursor"] = page["next_cursor"]
        return items

    def refund(self, payment_id: str, amount: int, description: str, key: str) -> Refund:
        """POST /refunds. Через MCP ЮKassa возврат сделать нельзя, поэтому через API.

        key — ключ идемпотентности: повторное нажатие с тем же key не вернёт деньги дважды.
        """
        body = {
            "payment_id": payment_id,
            "amount": {"value": f"{amount:.2f}", "currency": "RUB"},
            "description": description[:250],
        }
        data = self._request("POST", "/refunds", json=body, headers={"Idempotence-Key": key})
        return Refund(data["id"], data["status"])


def from_env() -> PaymentProvider:
    """Выбор провайдера оплаты по .env.

    Есть YOOKASSA_MCP_TOKEN → платежи через MCP ЮKassa (возвраты — через API, если есть ключи).
    PAYMENTS_BACKEND=api — принудительно обычный API. Ничего не задано → заглушка.
    """
    shop_id = os.environ.get("YOOKASSA_SHOP_ID", "").strip()
    secret = os.environ.get("YOOKASSA_SECRET_KEY", "").strip()
    token = os.environ.get("YOOKASSA_MCP_TOKEN", "").strip()
    rest = (YooKassaPayments(shop_id, secret, allow_live=os.environ.get("YOOKASSA_ALLOW_LIVE") == "1")
            if shop_id and secret else None)
    backend = os.environ.get("PAYMENTS_BACKEND", "mcp" if token else "api").strip().lower()
    if backend == "mcp" and token:
        from .mcp_yookassa import MCPPayments, YooKassaMCP
        return MCPPayments(YooKassaMCP(token).call, rest)
    if rest:
        return rest
    return FakePayments()
