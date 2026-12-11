"""ИИ-помощник владельца: отвечает на вопросы о деньгах, продажах и складе.

Здесь модель САМА выбирает, какие инструменты MCP ЮKassa вызвать и с какими фильтрами:
«сколько заработали вчера» → get_payments за вчера, «найди платёж на 430 около 14:00» →
get_payments за этот час. Суммы и средние считает код, а не модель: маленькие модели плохо
складывают длинные списки. Помощник только читает: создавать платежи и возвраты он не может.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from .agent import AgentSession
from .llm import LLMClient
from .mcp_yookassa import MCPError
from .menu import MenuError
from .orders import METHOD_NAMES, OFFLINE_METHODS, REVENUE_STATUSES, OrderService, line_from_dict
from .payments import PaymentError

MAX_TOOL_STEPS = 6
MAX_PAGES = 10  # get_payments отдаёт до 100 платежей за раз
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]

SYSTEM_TEMPLATE = """Ты — помощник владельца кофейни «{cafe}». Отвечаешь на вопросы о выручке, платежах, возвратах, продажах и складе.

Сейчас {now} ({weekday}), часовой пояс {tz}. «Сегодня» = {today}, «вчера» = {yesterday}.

Как работать:
- Для выручки, количества оплат, среднего чека, возвратов за период — вызывай sales_summary. Не складывай суммы сам.
- Чтобы найти конкретные платежи (по времени, сумме, статусу) — yookassa_get_payments. Конкретный платёж по id — yookassa_get_payment.
- Возвраты списком — yookassa_get_refunds.
- Что продаётся лучше всего — top_items. Что заканчивается — stock_status.
- Выручка в sales_summary включает и ЮKassa, и продажи на кассе (наличные, терминал); разбивка — в by_method.
- Недостачи и излишки в кассе, итоги смен — shift_reports.
- Сверить платежи с заказами, найти расхождения («всё ли оплаченное отдали», «нет ли потерянных оплат») — reconcile_payments. Перечисли найденные проблемы и что сделать по каждой; если problems_count = 0 — скажи, что всё сходится.
- Даты передавай как ГГГГ-ММ-ДД или «ГГГГ-ММ-ДД ЧЧ:ММ» по местному времени.
- Все числа в ответе бери только из ответов инструментов. Если данных нет — так и скажи.
- Отвечай по-русски, коротко и по делу: 1–4 предложения, суммы в рублях.
- Ты только читаешь данные. Создать платёж или вернуть деньги ты не можешь. Если просят вернуть деньги или отменить заказ — не спрашивай id и не ищи платёж, а сразу ответь: «Возврат делает бариста: экран бариста → карточка заказа → «Отменить заказ»».
- Если в ответе инструмента есть sum — это готовая сумма, не пересчитывай.
"""


def _money(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _rub(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(value, 2)


class OwnerAgent:
    def __init__(self, svc: OrderService, llm: LLMClient,
                 mcp_call: Callable[[str, dict[str, Any]], dict[str, Any]] | None,
                 tz: str | None = None, now: Callable[[], datetime] | None = None,
                 refunds_api: Callable[..., list[dict[str, Any]]] | None = None):
        self.svc = svc
        self.menu = svc.menu
        self.llm = llm
        self.mcp_call = mcp_call
        # запасной путь для возвратов: в тестовом магазине MCP get_refunds отвечает «forbidden»
        self.refunds_api = refunds_api
        self._mcp_refunds_forbidden = False  # после первого отказа сразу идём в API, не теряя секунды
        self.tz = ZoneInfo(tz or self.menu.cafe.get("timezone", "Europe/Moscow"))
        self._now = now or (lambda: datetime.now(self.tz))
        self.tools = self._tool_schemas()

    # ---------- время ----------

    def now(self) -> datetime:
        n = self._now()
        return n if n.tzinfo else n.replace(tzinfo=self.tz)

    def _parse(self, value: str | None, end: bool) -> datetime | None:
        """«2026-11-21» или «2026-11-21 14:00» по местному времени → aware datetime.

        Для конца периода дата без времени означает конец дня.
        """
        if not value:
            return None
        value = value.strip().replace("T", " ")
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(value[:19], fmt)
            except ValueError:
                continue
            if fmt == "%Y-%m-%d" and end:
                dt = dt + timedelta(days=1) - timedelta(milliseconds=1)
            return dt.replace(tzinfo=self.tz)
        raise ValueError(f"Не понимаю дату «{value}»: нужен формат ГГГГ-ММ-ДД или ГГГГ-ММ-ДД ЧЧ:ММ")

    def _period(self, args: dict[str, Any]) -> tuple[datetime, datetime]:
        today = self.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start = self._parse(args.get("date_from"), end=False) or today
        stop = self._parse(args.get("date_to"), end=True)
        if stop is None:
            stop = (self._parse(args.get("date_from"), end=True) if args.get("date_from")
                    else today + timedelta(days=1) - timedelta(milliseconds=1))
        if stop < start:
            start, stop = stop, start
        return start, stop

    @staticmethod
    def _utc(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"

    def _local(self, iso: str | None) -> str:
        if not iso:
            return ""
        try:
            dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        except ValueError:
            return iso
        return dt.astimezone(self.tz).strftime("%d.%m %H:%M")

    # ---------- MCP ----------

    def _mcp(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.mcp_call is None:
            raise PaymentError("MCP ЮKassa не настроен: добавьте YOOKASSA_MCP_TOKEN в .env")
        return self.mcp_call(tool, args)

    def _fetch_all(self, tool: str, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Постранично забрать список через MCP. Возвращает (элементы, обрезано ли)."""
        items: list[dict[str, Any]] = []
        cursor = None
        for _ in range(MAX_PAGES):
            page = self._mcp(tool, {**args, "limit": 100, **({"next_cursor": cursor} if cursor else {})})
            items += page.get("items", [])
            cursor = page.get("next_cursor")
            if not cursor:
                return items, False
        return items, True

    def _refunds(self, flt: dict[str, Any]) -> tuple[list[dict[str, Any]], bool, str]:
        """Возвраты: сначала через MCP, при отказе MCP — через обычный API ЮKassa."""
        fallback_via = "API ЮKassa → /refunds (в MCP get_refunds недоступен)"
        if self._mcp_refunds_forbidden and self.refunds_api is not None:
            return self.refunds_api(**flt), False, fallback_via
        try:
            items, cut = self._fetch_all("get_refunds", flt)
            return items, cut, "MCP ЮKassa → get_refunds"
        except MCPError as e:
            if self.refunds_api is None:
                raise PaymentError(f"{e}. Запасного пути нет: нужны YOOKASSA_SHOP_ID и YOOKASSA_SECRET_KEY") from e
            self._mcp_refunds_forbidden = True
            print(f"[owner] MCP get_refunds отказал ({e}), дальше беру возвраты через API ЮKassa")
            return self.refunds_api(**flt), False, fallback_via

    def _compact_payment(self, p: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": p.get("id"),
            "status": p.get("status"),
            "amount": _rub(_money(p.get("amount", {}).get("value"))),
            "time": self._local(p.get("created_at")),
            "description": (p.get("description") or "")[:80],
        }

    # ---------- описание инструментов ----------

    def _tool_schemas(self) -> list[dict[str, Any]]:
        period = {
            "date_from": {"type": "string", "description": "начало: ГГГГ-ММ-ДД или ГГГГ-ММ-ДД ЧЧ:ММ, местное время; по умолчанию сегодня"},
            "date_to": {"type": "string", "description": "конец включительно: ГГГГ-ММ-ДД или ГГГГ-ММ-ДД ЧЧ:ММ"},
        }

        def fn(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None):
            return {"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required or []},
            }}

        return [
            fn("sales_summary",
               "Сводка за период через MCP ЮKassa: выручка, число оплат, средний чек, возвраты, чистая выручка, "
               "самый загруженный час. Используй для любых сумм и средних.", period),
            fn("yookassa_get_payments",
               "Список платежей через MCP ЮKassa (get_payments): найти платежи за период, по статусу.", {
                   **period,
                   "status": {"type": "string", "enum": ["succeeded", "pending", "canceled", "waiting_for_capture"],
                              "description": "статус: succeeded — оплачен, pending — ждёт оплаты, canceled — отменён"},
                   "min_amount": {"type": "number", "description": "показать платежи не меньше этой суммы"},
                   "max_amount": {"type": "number", "description": "показать платежи не больше этой суммы"},
                   "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "сколько показать, по умолчанию 10"},
               }),
            fn("yookassa_get_payment", "Один платёж по id через MCP ЮKassa (get_payment).", {
                "id": {"type": "string", "description": "id платежа, 36 символов"},
            }, ["id"]),
            fn("yookassa_get_refunds", "Возвраты через MCP ЮKassa (get_refunds) за период или по платежу.", {
                **period,
                "payment_id": {"type": "string", "description": "id платежа, если нужны возвраты по нему"},
            }),
            fn("top_items", "Что продаётся лучше всего за период (по оплаченным заказам кофейни).", {
                **period,
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "сколько позиций, по умолчанию 5"},
            }),
            fn("reconcile_payments",
               "Сверка платежей ЮKassa (через MCP) с заказами кофейни за период: находит оплаченные, но отменённые "
               "заказы, заказы без оплаты, оплаты без заказа, несовпадение сумм.", period),
            fn("shift_reports",
               "Закрытые смены кассы за период: сколько наличных и по терминалу ожидалось и сколько было по факту, "
               "недостачи и излишки; плюс ожидаемые суммы текущей смены.", period),
            fn("stock_status", "Что заканчивается или закончилось на складе.", {}),
        ]

    # ---------- инструменты ----------

    def tool_sales_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        start, stop = self._period(args)
        flt = {"created_at_gte": self._utc(start), "created_at_lte": self._utc(stop)}
        payments, cut_p = self._fetch_all("get_payments", {**flt, "status": "succeeded"})
        refunds, cut_r, refunds_via = self._refunds({**flt, "status": "succeeded"})
        online = sum(_money(p.get("amount", {}).get("value")) for p in payments)
        refunded = sum(_money(r.get("amount", {}).get("value")) for r in refunds)
        hours = Counter()
        for p in payments:
            try:
                hours[datetime.fromisoformat(p["created_at"].replace("Z", "+00:00")).astimezone(self.tz).hour] += 1
            except (KeyError, ValueError):
                pass

        # продажи на кассе (наличные, терминал): в ЮKassa их нет, берём из базы заказов
        offline = self._offline_sales(start, stop)
        for paid_at in offline["paid_at"]:
            hours[datetime.fromtimestamp(paid_at, self.tz).hour] += 1
        refunded += offline["refunds"]
        count = len(payments) + offline["count"]
        revenue = online + offline["sum"]
        busiest = hours.most_common(1)
        result = {
            "period": f"{start:%d.%m.%Y %H:%M} — {stop:%d.%m.%Y %H:%M}",
            "paid_count": count,
            "revenue": _rub(revenue),
            "average_check": _rub(round(revenue / count, 2)) if count else 0,
            "by_method": {
                "ЮKassa": {"count": len(payments), "sum": _rub(online)},
                **{name: {"count": v["count"], "sum": _rub(v["sum"])} for name, v in offline["by_method"].items()},
            },
            "refunds_count": len(refunds) + offline["refunds_count"],
            "refunds_sum": _rub(refunded),
            "net_revenue": _rub(revenue - refunded),
            "busiest_hour": f"{busiest[0][0]:02d}:00–{busiest[0][0] + 1:02d}:00 ({busiest[0][1]} оплат)" if busiest else None,
            "via": ("MCP ЮKassa → get_payments, get_refunds" if refunds_via.startswith("MCP")
                    else f"MCP ЮKassa → get_payments; возвраты: {refunds_via}"),
        }
        if cut_p or cut_r:
            result["warning"] = "платежей очень много, показана только часть"
        return result

    def _offline_sales(self, start: datetime, stop: datetime) -> dict[str, Any]:
        """Продажи на кассе за период из базы заказов: наличные и банковский терминал."""
        marks = ",".join("?" * len(REVENUE_STATUSES))
        with self.svc.lock:
            rows = self.svc.inv.conn.execute(
                f"SELECT payment_method, total, paid_at FROM orders WHERE payment_method IN ('cash', 'terminal') "
                f"AND paid_at BETWEEN ? AND ? AND status IN ({marks})",
                (start.timestamp(), stop.timestamp(), *REVENUE_STATUSES),
            ).fetchall()
            refund_rows = self.svc.inv.conn.execute(
                "SELECT r.amount FROM refunds r JOIN orders o ON o.id = r.order_id "
                "WHERE o.payment_method IN ('cash', 'terminal') AND r.status = 'succeeded' "
                "AND r.created_at BETWEEN ? AND ?", (start.timestamp(), stop.timestamp()),
            ).fetchall()
        by_method: dict[str, dict[str, float]] = {}
        for method in OFFLINE_METHODS:
            picked = [r["total"] for r in rows if r["payment_method"] == method]
            if picked:
                by_method[METHOD_NAMES[method]] = {"count": len(picked), "sum": float(sum(picked))}
        return {
            "count": len(rows),
            "sum": float(sum(r["total"] for r in rows)),
            "by_method": by_method,
            "paid_at": [r["paid_at"] for r in rows],
            "refunds": float(sum(r["amount"] for r in refund_rows)),
            "refunds_count": len(refund_rows),
        }

    def tool_shift_reports(self, args: dict[str, Any]) -> dict[str, Any]:
        """Закрытые смены: ожидание и факт по наличным и терминалу, недостачи и излишки."""
        start, stop = self._period(args)
        shifts = self.svc.shifts(start.timestamp(), stop.timestamp())
        current = self.svc.shift_summary()
        return {
            "shifts": [{
                "closed": datetime.fromtimestamp(s["closed_at"], self.tz).strftime("%d.%m %H:%M"),
                "cash": {"expected": s["cash_expected"], "counted": s["cash_counted"], "diff": s["cash_diff"]},
                "terminal": {"expected": s["terminal_expected"], "reported": s["terminal_reported"],
                             "diff": s["terminal_diff"]},
                "yookassa": s["yookassa_sum"],
                "orders": s["orders_count"],
                "ok": s["ok"],
                "note": s["note"],
            } for s in shifts],
            "current_shift": {
                "since": datetime.fromtimestamp(current["opened_at"], self.tz).strftime("%d.%m %H:%M"),
                "expected": {v["name"]: v["expected"] for v in current["methods"].values()},
            },
            "hint": "diff < 0 — недостача, diff > 0 — излишек (обычно забыли внести продажу или возврат)",
            "via": "смены кассы кофейни",
        }

    def tool_yookassa_get_payments(self, args: dict[str, Any]) -> dict[str, Any]:
        start, stop = self._period(args)
        flt: dict[str, Any] = {"created_at_gte": self._utc(start), "created_at_lte": self._utc(stop)}
        if args.get("status"):
            flt["status"] = args["status"]
        items, cut = self._fetch_all("get_payments", flt)
        lo, hi = args.get("min_amount"), args.get("max_amount")
        if lo is not None:
            items = [p for p in items if _money(p.get("amount", {}).get("value")) >= float(lo)]
        if hi is not None:
            items = [p for p in items if _money(p.get("amount", {}).get("value")) <= float(hi)]
        limit = max(1, min(int(args.get("limit") or 10), 30))
        return {
            "found": len(items),
            "sum": _rub(sum(_money(p.get("amount", {}).get("value")) for p in items)),  # чтобы модель не складывала сама
            "payments": [self._compact_payment(p) for p in items[:limit]],
            "shown": min(limit, len(items)),
            "via": "MCP ЮKassa → get_payments",
            **({"warning": "показана только часть"} if cut else {}),
        }

    def tool_yookassa_get_payment(self, args: dict[str, Any]) -> dict[str, Any]:
        pid = str(args.get("id") or "").strip()
        if len(pid) != 36:
            return {"error": "id платежа должен быть 36 символов — спроси у владельца или найди через yookassa_get_payments"}
        return {"payment": self._compact_payment(self._mcp("get_payment", {"id": pid})),
                "via": "MCP ЮKassa → get_payment"}

    def tool_yookassa_get_refunds(self, args: dict[str, Any]) -> dict[str, Any]:
        flt: dict[str, Any] = {}
        if args.get("payment_id"):
            flt["payment_id"] = args["payment_id"]
        else:
            start, stop = self._period(args)
            flt = {"created_at_gte": self._utc(start), "created_at_lte": self._utc(stop)}
        items, cut, via = self._refunds(flt)
        return {
            "found": len(items),
            "sum": _rub(sum(_money(r.get("amount", {}).get("value")) for r in items if r.get("status") == "succeeded")),
            "refunds": [{
                "id": r.get("id"), "payment_id": r.get("payment_id"), "status": r.get("status"),
                "amount": _rub(_money(r.get("amount", {}).get("value"))), "time": self._local(r.get("created_at")),
                "description": (r.get("description") or "")[:80],
            } for r in items[:20]],
            "via": via,
            **({"warning": "показана только часть"} if cut else {}),
        }

    def tool_top_items(self, args: dict[str, Any]) -> dict[str, Any]:
        start, stop = self._period(args)
        qty: Counter = Counter()
        revenue: defaultdict[str, float] = defaultdict(float)
        with self.svc.lock:
            rows = self.svc.inv.conn.execute(
                "SELECT cart FROM orders WHERE status IN ('paid', 'ready') AND paid_at BETWEEN ? AND ?",
                (start.timestamp(), stop.timestamp()),
            ).fetchall()
        for row in rows:
            for raw in json.loads(row["cart"]):
                try:
                    line = line_from_dict(raw)
                    name = self.menu.item(line.item)["name"]
                    qty[name] += line.qty
                    revenue[name] += self.menu.price(line)
                except MenuError:
                    continue
        limit = max(1, min(int(args.get("limit") or 5), 20))
        return {
            "orders": len(rows),
            "top": [{"item": name, "qty": q, "revenue": _rub(revenue[name])} for name, q in qty.most_common(limit)],
            "via": "база заказов кофейни",
        }

    # ---------- сверка платежей ЮKassa с заказами кофейни ----------

    RECONCILE_LIMIT = 10        # сколько расхождений каждого вида показывать
    RECONCILE_LOOKUPS = 15      # сколько платежей дозапросить по id, если не попали в выборку

    def tool_reconcile_payments(self, args: dict[str, Any]) -> dict[str, Any]:
        """Сверка: платежи из ЮKassa (MCP) ↔ заказы из базы кофейни.

        Сопоставляем по id платежа, который хранится в заказе. Ищем случаи, где деньги и
        заказ разошлись: оплатили отменённый заказ, отдали неоплаченный, платёж без заказа.
        """
        start, stop = self._period(args)
        flt = {"created_at_gte": self._utc(start), "created_at_lte": self._utc(stop)}
        payments, cut = self._fetch_all("get_payments", flt)
        by_id = {p["id"]: p for p in payments if p.get("id")}

        with self.svc.lock:
            rows = self.svc.inv.conn.execute(
                "SELECT id, status, total, payment_id, cancel_reason, note, payment_method FROM orders "
                "WHERE created_at BETWEEN ? AND ? ORDER BY created_at",
                (start.timestamp(), stop.timestamp()),
            ).fetchall()
        orders = [dict(r) for r in rows]

        # заказ есть, а его платёж не попал в выборку (создан на границе периода) — дозапросим по id
        lookups = 0
        for o in orders:
            pid = o["payment_id"] or ""
            if len(pid) == 36 and pid not in by_id and lookups < self.RECONCILE_LOOKUPS:
                lookups += 1
                try:
                    by_id[pid] = self._mcp("get_payment", {"id": pid})
                except PaymentError:
                    pass  # не нашли — ниже попадёт в «платёж не найден»

        issues: dict[str, list[dict[str, Any]]] = defaultdict(list)
        ok = Counter()
        matched_payments: set[str] = set()

        def add(kind: str, order: dict[str, Any] | None, payment: dict[str, Any] | None, action: str) -> None:
            issues[kind].append({
                "order": order["id"] if order else None,
                "order_status": order["status"] if order else None,
                "payment": self._compact_payment(payment) if payment else None,
                "action": action,
            })

        for o in orders:
            pid = o["payment_id"] or ""
            if o.get("payment_method") in OFFLINE_METHODS:
                ok[o["payment_method"]] += 1  # продажа на кассе: в ЮKassa её и не должно быть
                continue
            if pid.startswith("fake-"):
                ok["test_stub"] += 1  # оплата заглушкой, в ЮKassa её и не должно быть
                continue
            p = by_id.get(pid)
            if p is None:
                add("payment_not_found", o, None, "платёж заказа не найден в ЮKassa — проверьте вручную")
                continue
            matched_payments.add(pid)
            paid = p.get("status") == "succeeded"
            amount = _money(p.get("amount", {}).get("value"))
            if paid and abs(amount - o["total"]) > 0.01:
                add("amount_mismatch", o, p, f"сумма заказа {o['total']} ₽, а оплачено {_rub(amount)} ₽")
                continue  # такой заказ — проблема, а не «всё в порядке»
            status = o["status"]
            if status in ("paid", "ready"):
                if paid:
                    ok["paid_and_served" if status == "ready" else "paid_in_work"] += 1
                else:
                    add("served_without_payment", o, p, "заказ в работе или отдан, а платёж не прошёл — проверьте")
            elif status == "refunded":
                ok["refunded"] += 1 if paid else 0
                if not paid:
                    add("refund_without_payment", o, p, "заказ помечен возвращённым, а платёж не прошёл — проверьте")
            elif status == "refund_needed":
                add("refund_needed", o, p, "клиент оплатил, а приготовить не смогли — верните деньги на экране бариста")
            elif status == "cancelled":
                if paid:
                    add("paid_but_cancelled", o, p,
                        "деньги списаны, а заказ отменён — верните деньги или приготовьте заказ")
                else:
                    ok["cancelled_unpaid"] += 1
            elif status == "awaiting_payment":
                if paid:
                    add("paid_not_updated", o, p, "оплата прошла, заказ ещё не обновился — обновится при следующей проверке")
                else:
                    ok["awaiting_payment"] += 1

        for pid, p in by_id.items():
            if pid not in matched_payments and p.get("status") == "succeeded":
                add("payment_without_order", None, p,
                    "оплата есть, а заказа в кофейне нет — разберитесь, за что платили; "
                    "если это продажа у стойки, в следующий раз оформляйте её через «Продажу на кассе»")

        labels = {
            "paid_but_cancelled": "оплачен, но заказ отменён",
            "refund_needed": "ждёт возврата денег",
            "served_without_payment": "заказ отдан или в работе без оплаты",
            "payment_without_order": "оплата без заказа",
            "amount_mismatch": "сумма не совпадает",
            "payment_not_found": "платёж заказа не найден в ЮKassa",
            "refund_without_payment": "возврат без оплаты",
            "paid_not_updated": "оплата прошла, заказ ещё не обновился",
        }
        problems = sum(len(v) for k, v in issues.items() if k != "paid_not_updated")
        return {
            "period": f"{start:%d.%m.%Y %H:%M} — {stop:%d.%m.%Y %H:%M}",
            "orders_checked": len(orders),
            "payments_checked": len(by_id),
            "ok": dict(ok),
            "problems_count": problems,
            "problems": {labels[k]: v[:self.RECONCILE_LIMIT] for k, v in issues.items()},
            "via": "MCP ЮKassa → get_payments, get_payment + база заказов кофейни",
            **({"warning": "платежей очень много, проверена только часть"} if cut else {}),
        }

    def tool_stock_status(self, args: dict[str, Any]) -> dict[str, Any]:
        with self.svc.lock:
            low = self.svc.inv.low_stock()
        return {
            "out": [r["name"] for r in low if r["available"] <= 0],
            "low": [f"{r['name']}: {r['available']:g} {r['unit']}" for r in low if r["available"] > 0],
            "via": "склад кофейни",
        }

    # ---------- диалог ----------

    def new_session(self, session_id: str) -> AgentSession:
        now = self.now()
        system = SYSTEM_TEMPLATE.format(
            cafe=self.menu.cafe.get("name", "кофейня"),
            now=now.strftime("%Y-%m-%d %H:%M"), weekday=WEEKDAYS[now.weekday()], tz=str(self.tz),
            today=now.strftime("%Y-%m-%d"), yesterday=(now - timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        return AgentSession(id=session_id, messages=[{"role": "system", "content": system}])

    def run_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"tool_{name}", None)
        if handler is None:
            return {"error": f"Нет инструмента {name}"}
        try:
            return handler(args)
        except (ValueError, TypeError) as e:
            return {"error": str(e)}
        except PaymentError as e:
            return {"error": f"Не удалось получить данные: {e}"}

    NUMBER = re.compile(r"\d[\d\s ]*(?:[.,]\d+)?")

    def _unsupported_numbers(self, answer: str, question: str, outputs: list[str]) -> list[str]:
        """Числа из ответа, которых нет ни в вопросе, ни в ответах инструментов (вероятно, выдуманы)."""
        haystack = " ".join(outputs) + " " + question
        haystack_digits = re.sub(r"[\s ]", "", haystack)
        bad = []
        for raw in self.NUMBER.findall(answer):
            num = re.sub(r"[\s ]", "", raw).replace(",", ".").rstrip(".")
            if not num or len(num.split(".")[0]) < 2:  # однозначные числа не проверяем
                continue
            base = num.split(".")[0]
            if num not in haystack_digits and base not in haystack_digits:
                bad.append(raw.strip())
        return bad

    def reply(self, session: AgentSession, text: str) -> dict[str, Any]:
        text = text.strip()[:500]
        session.messages.append({"role": "user", "content": text})
        session.updated_at = time.time()
        session.turn += 1
        steps: list[dict[str, Any]] = []
        outputs: list[str] = []
        answer = ""
        checked = False
        for _ in range(MAX_TOOL_STEPS):
            result = self.llm.chat(session.messages, self.tools)
            session.messages.append(result.as_message())
            if not result.tool_calls:
                bad = self._unsupported_numbers(result.content or "", text, outputs)
                if bad and not checked:
                    checked = True
                    print(f"[owner {session.id}] страховка: числа {bad} не из инструментов")
                    session.messages.append({"role": "system", "content": (
                        f"Проверка: в ответе есть числа {', '.join(bad)}, которых нет в ответах инструментов. "
                        "Возьми числа только из ответов инструментов или вызови нужный инструмент.")})
                    continue
                answer = result.content
                break
            for call in result.tool_calls:
                output = self.run_tool(call.name, call.arguments)
                if output.get("error"):
                    print(f"[owner {session.id}] {call.name}({call.arguments}) → {output['error']}")
                steps.append({"tool": call.name, "args": call.arguments, "result": output})
                serialized = json.dumps(output, ensure_ascii=False)
                outputs.append(serialized)
                session.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                         "content": serialized})
        else:
            answer = "Не получилось собрать ответ. Попробуйте спросить иначе."
        return {"reply": answer or "Нет данных.", "steps": steps}
