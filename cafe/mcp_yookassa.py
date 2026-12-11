"""Платежи через MCP-сервер ЮKassa (https://mcp.yookassa.ru).

Что даёт MCP: create_payment (со ссылкой на оплату), get_payment, get_payments, get_refunds,
get_refund, create_invoice / get_invoice (счета в тестовом магазине недоступны).
Чего в MCP нет: возвратов, return_url, metadata и ключа идемпотентности. Поэтому:
- возвраты делаем через обычный API ЮKassa (YooKassaPayments), если заданы shopId и ключ;
- вместо ключа идемпотентности после сбоя ищем уже созданный платёж по описанию «Заказ <id>».
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .payments import Payment, PaymentError, ProviderUnavailable, Refund, YooKassaPayments

MCP_URL = "https://mcp.yookassa.ru"


class MCPError(PaymentError):
    """MCP-сервер ответил ошибкой инструмента."""


class YooKassaMCP:
    """Синхронная обёртка над асинхронным клиентом MCP: одно подключение на вызов.

    Так проще и надёжнее при нестабильной сети: нет долгоживущего соединения, которое может
    оборваться. Цена — лишнее рукопожатие (~0,3–1 с) на каждый вызов.
    """

    def __init__(self, token: str, url: str = MCP_URL, timeout: float = 15):
        self.token = token
        self.url = url
        self.timeout = timeout

    async def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        # импорт здесь: библиотека mcp нужна только когда MCP включён
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client

        timeout = httpx2.Timeout(self.timeout, read=self.timeout)
        async with create_mcp_http_client(headers={"Authorization": f"Bearer {self.token}"}, timeout=timeout) as http:
            async with streamable_http_client(self.url, http_client=http) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    result = await session.call_tool(tool, args)
        text = " ".join(getattr(c, "text", "") or "" for c in result.content)
        if result.is_error:
            raise MCPError(f"MCP ЮKassa, {tool}: {text[:300] or 'ошибка без описания'}")
        if result.structured_content:
            return dict(result.structured_content)
        try:
            return json.loads(text)
        except ValueError:
            raise MCPError(f"MCP ЮKassa, {tool}: ответ не JSON: {text[:200]}") from None

    READ_RETRIES = 3  # читающие инструменты (get_*) при обрыве сети безопасно повторить

    def _call_once(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return asyncio.run(asyncio.wait_for(self._call(tool, args), self.timeout * 2))
        except MCPError:
            raise
        except BaseException as e:  # сеть, TLS, ExceptionGroup из anyio, таймаут
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            raise ProviderUnavailable(f"MCP ЮKassa недоступен: {_describe(e)}") from e

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Вызвать инструмент MCP из обычного (не async) кода.

        get_* повторяем при обрыве связи. create_* — нет: у MCP нет ключа идемпотентности,
        повтор мог бы создать второй платёж (это решает MCPPayments.create).
        """
        attempts = self.READ_RETRIES if tool.startswith("get_") else 1
        for attempt in range(attempts):
            try:
                return self._call_once(tool, args)
            except ProviderUnavailable:
                if attempt + 1 == attempts:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise AssertionError("unreachable")


def _describe(e: BaseException) -> str:
    """ExceptionGroup из anyio прячет настоящую причину внутри — достаём её."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"[:300]


class MCPPayments:
    """Создание и проверка платежей через MCP ЮKassa, возвраты — через обычный API."""

    name = "yookassa-mcp"
    STATUS_CACHE_SEC = 2.5  # киоск и страница заказа опрашивают статус часто

    def __init__(self, call: Callable[[str, dict[str, Any]], dict[str, Any]],
                 rest: YooKassaPayments | None = None, clock: Callable[[], float] = time.time):
        self.call = call
        self.rest = rest
        self.clock = clock
        self._status_cache: dict[str, tuple[float, str]] = {}
        self.last_tool: str | None = None  # для показа на экране: каким инструментом MCP шли

    @staticmethod
    def _description(order_id: str, description: str) -> str:
        prefix = f"Заказ {order_id}"
        return description if description.startswith(prefix) else f"{prefix}: {description}"

    def _find_existing(self, order_id: str) -> dict[str, Any] | None:
        """После сбоя: вдруг платёж всё-таки создался? Ищем свежий платёж с нашим номером заказа."""
        since = (datetime.now(timezone.utc) - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        data = self.call("get_payments", {"created_at_gte": since, "limit": 50})
        for p in data.get("items", []):
            if (p.get("description") or "").startswith(f"Заказ {order_id}"):
                return p
        return None

    def create(self, order_id: str, amount: int, description: str, return_url: str) -> Payment:
        args = {
            "amount": {"value": f"{amount:.2f}", "currency": "RUB"},
            "description": self._description(order_id, description)[:128],
        }
        self.last_tool = "create_payment"
        try:
            data = self.call("create_payment", args)
        except ProviderUnavailable:
            # ключа идемпотентности в MCP нет: прежде чем повторять, проверяем, не создался ли платёж
            try:
                data = self._find_existing(order_id) or self.call("create_payment", args)
            except ProviderUnavailable as e:
                raise ProviderUnavailable(f"{e}. Платёж для заказа {order_id} не создан") from e
        url = data.get("confirmation_url")
        if not data.get("id") or not url:
            raise PaymentError(f"MCP ЮKassa не вернул ссылку на оплату: {json.dumps(data, ensure_ascii=False)[:200]}")
        return Payment(data["id"], data.get("status", "pending"), url)

    def status(self, payment_id: str) -> str:
        cached = self._status_cache.get(payment_id)
        now = self.clock()
        if cached and now - cached[0] < self.STATUS_CACHE_SEC:
            return cached[1]
        status = self.call("get_payment", {"id": payment_id})["status"]
        self._status_cache[payment_id] = (now, status)
        return status

    def refund(self, payment_id: str, amount: int, description: str, key: str) -> Refund:
        if self.rest is None:
            raise PaymentError("Возврат через MCP ЮKassa невозможен. Для возвратов задайте "
                               "YOOKASSA_SHOP_ID и YOOKASSA_SECRET_KEY в .env")
        self._status_cache.pop(payment_id, None)
        return self.rest.refund(payment_id, amount, description, key)
