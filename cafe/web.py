"""Тестовый сайт заказа кофе + экран бариста.

Запуск:
    .venv/bin/uvicorn cafe.web:create_app --factory --reload
    → http://127.0.0.1:8000          меню и корзина
    → http://127.0.0.1:8000/barista  экран бариста и склад
"""

from __future__ import annotations

import asyncio
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import segno
import yaml
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .agent import CafeAgent, SessionStore
from .owner_agent import OwnerAgent
from .inventory import Inventory
from .llm import LLMClient, LLMError
from .llm import from_env as llm_from_env
from .menu import DEFAULT_MENU, Menu, MenuError
from .orders import CartUnavailable, OrderService, line_from_dict, problems_to_json
from .mcp_yookassa import MCPPayments
from .payments import FakePayments, PaymentError, ProviderUnavailable, YooKassaPayments, from_env

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
TICK_SECONDS = 10


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Минимальный разбор .env: KEY=VALUE, без перезаписи уже заданных переменных."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_service() -> OrderService:
    load_dotenv()
    menu = Menu.load(os.environ.get("MENU_PATH", DEFAULT_MENU))
    inv = Inventory(menu, os.environ.get("INVENTORY_DB", ROOT / "inventory.db"))
    if all(row["qty"] == 0 for row in inv.snapshot()):  # пустая база → демо-остатки
        with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
            inv.load_stock(yaml.safe_load(f))
    payments = from_env()
    rest = payments if isinstance(payments, YooKassaPayments) else getattr(payments, "rest", None)
    if isinstance(payments, MCPPayments):
        print("Платежи: через MCP ЮKassa (create_payment, get_payment); возвраты: "
              + ("через API ЮKassa" if rest else "недоступны — нет YOOKASSA_SECRET_KEY"))
    if rest is not None:
        try:
            shop = rest.ensure_test_shop()  # неверные ключи или боевой магазин → сервер не стартует
            mode = "тестовый" if shop.get("test") else "БОЕВОЙ"
            print(f"ЮKassa: {mode} магазин {shop.get('account_id', '')}")
        except ProviderUnavailable as e:
            # сеть моргнула: стартуем; через API каждый платёж проверяется на test=true
            print(f"⚠ Не удалось проверить магазин при старте ({e}).")
    elif isinstance(payments, MCPPayments):
        print("⚠ Без YOOKASSA_SHOP_ID и YOOKASSA_SECRET_KEY не проверить, что магазин тестовый: "
              "MCP не сообщает этого. Убедитесь, что токен выпущен в тестовом магазине.")
    else:
        print("ЮKassa не настроена (.env): оплата заглушкой")
    return OrderService(inv, payments)


def menu_view(svc: OrderService) -> list[dict[str, Any]]:
    """Меню для сайта: цены, опции и что сейчас есть в наличии."""
    menu = svc.menu
    with svc.lock:
        avail = svc.inv.menu_availability()
    categories = []
    for cat in menu.data["categories"]:
        items = []
        for item in cat["items"]:
            a = avail[item["id"]]
            mods = []
            for group in item.get("modifiers", []):
                g = menu.modifiers[group]
                opts = g.get("options")
                if "slot" in g:
                    kind = "slot"
                elif "portion" in g:
                    kind = "multi"
                elif "adds" in g:
                    kind = "toggle"
                else:
                    kind = "choice"
                if isinstance(opts, dict):
                    options = [
                        {"id": k, "name": o["name"], "price": o.get("price", 0),
                         "available": a["options"].get(group, {}).get(k, True)}
                        for k, o in opts.items()
                    ]
                elif isinstance(opts, list):
                    options = [{"id": o, "name": o, "price": 0, "available": True} for o in opts]
                else:
                    options = []
                mods.append({
                    "id": group, "title": g["title"], "type": kind, "max": g.get("max"),
                    "default": g.get("default"), "price": g.get("price", 0),
                    "available": a["options"].get(group, {}).get("available", True),
                    "options": options,
                })
            items.append({
                "id": item["id"],
                "name": item["name"],
                "note": item.get("note"),
                "available": a["available"],
                "price": item.get("price"),
                "sizes": [
                    {"id": s, "price": p, "volume_ml": menu.data.get("sizes", {}).get(s, {}).get("volume_ml"),
                     "available": a["sizes"][s]}
                    for s, p in (item.get("prices") or {}).items()
                ],
                "variants": [
                    {"name": v, "price": (item.get("price_by_variant") or {}).get(v),
                     "available": a["variants"][v]}
                    for v in item.get("variants") or []
                ],
                "modifiers": mods,
            })
        categories.append({"id": cat["id"], "title": cat["title"], "items": items})
    return categories


def create_app(svc: OrderService | None = None, background: bool = True, llm: LLMClient | None = None,
               mcp_call=None) -> FastAPI:
    svc = svc or build_service()
    llm = llm or llm_from_env()
    agent = CafeAgent(svc, llm)
    sessions = SessionStore(agent)
    # помощник владельца ходит в MCP ЮKassa тем же подключением, что и платежи
    if mcp_call is None and isinstance(svc.payments, MCPPayments):
        mcp_call = svc.payments.call
    rest = svc.payments if isinstance(svc.payments, YooKassaPayments) else getattr(svc.payments, "rest", None)
    owner = OwnerAgent(svc, llm, mcp_call, refunds_api=rest.list_refunds if rest else None)
    owner_sessions = SessionStore(owner)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        if background:
            async def warm_up():
                try:
                    await asyncio.to_thread(agent.warm_up)
                    print(f"Модель {agent.llm.name} загружена")
                except LLMError as e:
                    print(f"⚠ Модель не отвечает: {e}")
            asyncio.create_task(warm_up())

            async def loop():
                while True:
                    await asyncio.sleep(TICK_SECONDS)
                    try:
                        await asyncio.to_thread(svc.tick)
                    except Exception as e:  # фоновая задача не должна падать
                        print(f"tick error: {e}")
            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Кофейня: тестовый заказ", lifespan=lifespan)
    app.state.svc = svc
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(MenuError)
    async def _menu_error(request: Request, e: MenuError):
        return JSONResponse({"error": str(e)}, status_code=400)

    @app.exception_handler(CartUnavailable)
    async def _unavailable(request: Request, e: CartUnavailable):
        return JSONResponse({"error": "Не всё есть в наличии", "problems": problems_to_json(e.check)}, status_code=409)

    @app.exception_handler(PaymentError)
    async def _payment_error(request: Request, e: PaymentError):
        return JSONResponse({"error": f"Ошибка оплаты: {e}"}, status_code=502)

    def get_order(order_id: str, refresh: bool = False) -> dict[str, Any]:
        try:
            order = svc.refresh(order_id) if refresh else svc.get(order_id)
        except KeyError:
            raise HTTPException(404, "Заказ не найден") from None
        order["now"] = svc.clock()
        return order

    def parse_cart(body: dict[str, Any]) -> list:
        cart = body.get("cart")
        if not isinstance(cart, list):
            raise MenuError("cart должен быть списком")
        return [line_from_dict(x) for x in cart]

    # ---------- страницы ----------

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/order/{order_id}", include_in_schema=False)
    def order_page(order_id: str):
        return FileResponse(STATIC / "order.html")

    @app.get("/pay/{order_id}", include_in_schema=False)
    def pay_page(order_id: str):
        return FileResponse(STATIC / "pay.html")

    @app.get("/barista", include_in_schema=False)
    def barista_page():
        return FileResponse(STATIC / "barista.html")

    @app.get("/kiosk", include_in_schema=False)
    def kiosk_page():
        return FileResponse(STATIC / "kiosk.html")

    # ---------- голосовой киоск ----------

    def kiosk_state(request: Request, session) -> dict[str, Any]:
        order = None
        if session.order_id:
            try:
                o = svc.refresh(session.order_id)
            except PaymentError:
                o = svc.get(session.order_id)
            url = o["payment_url"] or ""
            if url.startswith("/"):  # заглушка оплаты: ссылка на наш же сайт
                url = str(request.base_url).rstrip("/") + url
            order = {"id": o["id"], "total": o["total"], "status": o["status"],
                     "payment_url": url, "qr_url": f"/api/orders/{o['id']}/qr"}
        return {
            "session_id": session.id,
            "cart": svc.quote(session.cart),
            "order": order,
            "model": agent.llm.name,
        }

    @app.post("/api/kiosk/message")
    def api_kiosk_message(request: Request, body: dict = Body(...)):
        """Реплика клиента (распознанная речь или текст) → ответ кассира, корзина, заказ."""
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(400, "Пустая реплика")
        session, lock = sessions.get_or_create(body.get("session_id"))
        base = os.environ.get("PUBLIC_URL") or str(request.base_url)
        agent.return_url = base.rstrip("/") + "/order/{order_id}"
        if not lock.acquire(timeout=60):  # клиент нажал дважды — ждём предыдущую реплику
            raise HTTPException(429, "Предыдущая реплика ещё обрабатывается")
        try:
            out = agent.reply(session, text)
        except LLMError as e:
            raise HTTPException(503, f"Модель не отвечает: {e}") from None
        finally:
            lock.release()
        return {**kiosk_state(request, session), "reply": out["reply"],
                "steps": [{"tool": st["tool"], "args": st["args"], "via": st["result"].get("via")}
                          for st in out["steps"]]}

    @app.get("/api/kiosk/state")
    def api_kiosk_state(request: Request, session_id: str):
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Диалог не найден или устарел")
        return kiosk_state(request, session)

    @app.post("/api/kiosk/reset")
    def api_kiosk_reset(body: dict = Body(...)):
        sessions.reset(body.get("session_id"))
        return {"ok": True, "greeting": svc.menu.cafe.get("greeting", "Здравствуйте! Что будете заказывать?")}

    # ---------- помощник владельца ----------

    @app.get("/owner", include_in_schema=False)
    def owner_page():
        return FileResponse(STATIC / "owner.html")

    @app.post("/api/owner/message")
    def api_owner_message(body: dict = Body(...)):
        """Вопрос владельца → ответ. Модель сама выбирает инструменты MCP ЮKassa."""
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(400, "Пустой вопрос")
        session, lock = owner_sessions.get_or_create(body.get("session_id"))
        if not lock.acquire(timeout=120):
            raise HTTPException(429, "Предыдущий вопрос ещё обрабатывается")
        try:
            out = owner.reply(session, text)
        except LLMError as e:
            raise HTTPException(503, f"Модель не отвечает: {e}") from None
        finally:
            lock.release()
        return {
            "session_id": session.id,
            "reply": out["reply"],
            "steps": [{"tool": st["tool"], "args": st["args"], "via": st["result"].get("via"),
                       "error": st["result"].get("error")} for st in out["steps"]],
            "mcp": owner.mcp_call is not None,
            "model": llm.name,
        }

    @app.post("/api/owner/reset")
    def api_owner_reset(body: dict = Body(...)):
        owner_sessions.reset(body.get("session_id"))
        return {"ok": True, "mcp": owner.mcp_call is not None}

    @app.get("/api/orders/{order_id}/qr")
    def api_order_qr(request: Request, order_id: str):
        """QR-код ссылки на оплату заказа (SVG). Генерируется только для существующего заказа."""
        try:
            order = svc.get(order_id)
        except KeyError:
            raise HTTPException(404, "Заказ не найден") from None
        url = order["payment_url"] or ""
        if url.startswith("/"):
            url = str(request.base_url).rstrip("/") + url
        # save(kind="svg") добавляет xmlns: без него браузер не покажет SVG в <img>
        buf = io.BytesIO()
        segno.make(url, error="m").save(buf, kind="svg", scale=8, border=2, dark="#000", light="#fff", xmldecl=False)
        return Response(buf.getvalue(), media_type="image/svg+xml")

    # ---------- API клиента ----------

    app.state.agent = agent
    app.state.sessions = sessions
    app.state.owner = owner

    @app.get("/api/menu")
    def api_menu():
        return {"cafe": svc.menu.cafe.get("name"), "payments": svc.payments.name, "categories": menu_view(svc)}

    @app.post("/api/quote")
    def api_quote(body: dict = Body(...)):
        return svc.quote(parse_cart(body))

    @app.post("/api/orders")
    def api_create_order(request: Request, body: dict = Body(...)):
        """Заказ с оплатой ЮKassa. source=counter — бариста оформил у стойки и показал QR."""
        base = os.environ.get("PUBLIC_URL") or str(request.base_url)
        return_url = base.rstrip("/") + "/order/{order_id}"
        source = body.get("source", "site")
        if source not in ("site", "counter"):
            raise MenuError("source: site или counter")
        return svc.create(parse_cart(body), return_url, source=source)

    @app.post("/api/orders/offline")
    def api_create_offline(body: dict = Body(...)):
        """Продажа на кассе: наличные или банковский терминал. Заказ сразу оплачен, склад списан."""
        return svc.create_offline(parse_cart(body), str(body.get("method", "")))

    # ---------- смена ----------

    @app.get("/api/shift")
    def api_shift():
        return svc.shift_summary()

    @app.post("/api/shift/close")
    def api_shift_close(body: dict = Body(...)):
        try:
            return svc.close_shift(body.get("cash_counted"), body.get("terminal_reported"),
                                   str(body.get("note") or "")[:200])
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/shifts")
    def api_shifts():
        return {"shifts": svc.shifts(limit=10)}

    @app.get("/api/orders/{order_id}")
    def api_order(order_id: str):
        try:
            return get_order(order_id, refresh=True)
        except PaymentError:
            return get_order(order_id)  # провайдер недоступен: показываем то, что знаем

    @app.post("/api/fake-pay/{order_id}")
    def api_fake_pay(order_id: str, body: dict = Body(...)):
        if not isinstance(svc.payments, FakePayments):
            raise HTTPException(404, "Тестовая оплата выключена: подключена ЮKassa")
        order = get_order(order_id)
        try:
            svc.payments.complete(order["payment_id"], succeeded=body.get("action") == "pay")
        except PaymentError as e:
            raise HTTPException(400, str(e)) from None
        return get_order(order_id, refresh=True)

    # ---------- API бариста ----------

    @app.get("/api/barista")
    def api_barista():
        with svc.lock:
            stock = svc.inv.snapshot()
        return {
            "paid": svc.list(("paid",)),
            "awaiting": svc.list(("awaiting_payment",)),
            "refund_needed": svc.list(("refund_needed",)),
            "refund_threshold": svc.refund_threshold(),
            "stock": stock,
            "now": svc.clock(),
        }

    @app.post("/api/orders/{order_id}/ready")
    def api_ready(order_id: str):
        try:
            return svc.mark_ready(order_id)
        except KeyError:
            raise HTTPException(404, "Заказ не найден") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/orders/{order_id}/cancel")
    def api_cancel(order_id: str):
        """Бариста отменяет неоплаченный заказ."""
        try:
            return svc.cancel_unpaid(order_id)
        except KeyError:
            raise HTTPException(404, "Заказ не найден") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/orders/{order_id}/refund")
    def api_refund(order_id: str, body: dict = Body(...)):
        """Бариста отменяет заказ или позиции. body: {lines: [0, 2] | null, restock: bool, reason, owner_approved}."""
        lines = body.get("lines")
        if lines is not None and not (isinstance(lines, list) and all(isinstance(i, int) for i in lines)):
            raise MenuError("lines должен быть списком номеров позиций")
        try:
            return svc.refund(
                order_id,
                lines=lines,
                restock=bool(body.get("restock", True)),
                reason=str(body.get("reason") or "")[:200],
                owner_approved=bool(body.get("owner_approved")),
            )
        except KeyError:
            raise HTTPException(404, "Заказ не найден") from None
        except PermissionError as e:
            raise HTTPException(403, str(e)) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/stock/{ingredient}/out")
    def api_out(ingredient: str):
        with svc.lock:
            items = svc.inv.mark_out(ingredient)
        return {"affected": [svc.menu.item(i)["name"] for i in items]}

    @app.post("/api/stock/{ingredient}/restock")
    def api_restock(ingredient: str, body: dict = Body(...)):
        qty = body.get("qty")
        if not isinstance(qty, (int, float)):
            raise MenuError("qty должен быть числом")
        try:
            with svc.lock:
                return {"qty": svc.inv.restock(ingredient, qty)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    return app
