"""Заказы: корзина → резерв продуктов → платёж → списание → экран бариста.

Статусы: awaiting_payment → paid → ready, или awaiting_payment → cancelled.

Способы оплаты (payment_method): yookassa — платёж ЮKassa (киоск, сайт, QR у стойки);
cash / terminal — продажа на кассе за наличные или по банковскому терминалу: заказ сразу оплачен.
Смена: сколько должно быть наличных и по терминалу с прошлого закрытия ↔ сколько по факту.

Поздняя оплата: мы отменяем счёт через payment_timeout_min (5 мин), но ЮKassa держит ссылку
на оплату час и отменить её через API нельзя. Если клиент оплатил отменённый заказ:
продукты есть → заказ всё равно уходит бариста (paid), нет → refund_needed (вернуть деньги).
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .inventory import CartCheck, Inventory, OutOfStock
from .menu import MenuError, OrderLine
from .payments import FINAL_STATUSES, PROVIDER_PAYMENT_TTL, PaymentError, PaymentProvider, Refund

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id            TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    cart          TEXT NOT NULL,
    total         INTEGER NOT NULL,
    payment_id    TEXT,
    payment_url   TEXT,
    created_at    REAL NOT NULL,
    expires_at    REAL NOT NULL,
    paid_at       REAL,
    ready_at      REAL,
    cancel_reason TEXT,
    payment_status TEXT,
    note          TEXT,
    payment_method TEXT,          -- yookassa | cash | terminal
    source        TEXT            -- kiosk | site | counter
);
CREATE TABLE IF NOT EXISTS shifts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    opened_at         REAL NOT NULL,
    closed_at         REAL NOT NULL,
    cash_expected     INTEGER NOT NULL,
    cash_counted      INTEGER NOT NULL,
    terminal_expected INTEGER NOT NULL,
    terminal_reported INTEGER NOT NULL,
    yookassa_sum      INTEGER NOT NULL,
    orders_count      INTEGER NOT NULL,
    note              TEXT
);
CREATE TABLE IF NOT EXISTS refunds (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id   TEXT NOT NULL,
    refund_id  TEXT NOT NULL,     -- id возврата в ЮKassa
    status     TEXT NOT NULL,
    amount     INTEGER NOT NULL,
    lines      TEXT NOT NULL,     -- [{"index": 0, "qty": 1}]
    restock    INTEGER NOT NULL,  -- продукты вернули на склад
    reason     TEXT,
    created_at REAL NOT NULL
);
"""
# колонки, добавленные после первой версии
MIGRATIONS = {"payment_status": "TEXT", "note": "TEXT", "payment_method": "TEXT", "source": "TEXT"}
REFUNDABLE = ("paid", "refund_needed")
OFFLINE_METHODS = ("cash", "terminal")
METHOD_NAMES = {"yookassa": "ЮKassa", "cash": "наличные", "terminal": "карта на терминале"}
SOURCES = ("kiosk", "site", "counter")
# заказ принёс деньги: оплачен, отдан, возвращён (возврат вычитается отдельно), ждёт возврата
REVENUE_STATUSES = ("paid", "ready", "refunded", "refund_needed")

MAX_QTY = 20
TIMEOUT_REASON = "не оплачен вовремя"
BARISTA_REASON = "отменён бариста"
# после такой отмены платёж в ЮKassa ещё может пройти (ссылка живёт час)
WATCHED_REASONS = (TIMEOUT_REASON, BARISTA_REASON)


class CartUnavailable(Exception):
    def __init__(self, check: CartCheck):
        self.check = check
        super().__init__(check.summary())


def line_from_dict(data: dict[str, Any]) -> OrderLine:
    if not isinstance(data, dict) or not isinstance(data.get("item"), str):
        raise MenuError("Позиция должна содержать item")
    modifiers = data.get("modifiers") or {}
    if not isinstance(modifiers, dict):
        raise MenuError("modifiers должен быть объектом")
    qty = data.get("qty", 1)
    if not isinstance(qty, int) or not 1 <= qty <= MAX_QTY:
        raise MenuError(f"Количество от 1 до {MAX_QTY}")
    return OrderLine(data["item"], data.get("size"), data.get("variant"), modifiers, qty)


def line_to_dict(line: OrderLine) -> dict[str, Any]:
    return asdict(line)


class OrderService:
    def __init__(self, inventory: Inventory, payments: PaymentProvider):
        self.inv = inventory
        self.menu = inventory.menu
        self.payments = payments
        self.clock = inventory.clock
        self.lock = threading.RLock()  # одно соединение SQLite на всё приложение
        self.inv.conn.executescript(SCHEMA)
        columns = {r["name"] for r in self.inv.conn.execute("PRAGMA table_info(orders)")}
        for column, kind in MIGRATIONS.items():
            if column not in columns:
                self.inv.conn.execute(f"ALTER TABLE orders ADD COLUMN {column} {kind}")
        self.timeout = self.menu.cafe.get("payment_timeout_min", 5) * 60

    # ---------- корзина ----------

    def quote(self, cart: list[OrderLine]) -> dict[str, Any]:
        """Цены, описания и проверка наличия без создания заказа (для корзины на сайте)."""
        with self.lock:
            lines = [
                {"line": line_to_dict(ln), "description": self.menu.describe(ln), "price": self.menu.price(ln)}
                for ln in cart
            ]
            check = self.inv.check_cart(cart) if cart else CartCheck(ok=True)
        return {
            "lines": lines,
            "total": sum(x["price"] for x in lines),
            "ok": check.ok,
            "problems": problems_to_json(check),
        }

    def create_offline(self, cart: list[OrderLine], method: str, source: str = "counter") -> dict[str, Any]:
        """Продажа на кассе за наличные или по банковскому терминалу: заказ сразу оплачен.

        Продукты сразу списываются, заказ уходит на экран бариста. В ЮKassa ничего не создаётся.
        """
        if method not in OFFLINE_METHODS:
            raise MenuError(f"Способ оплаты на кассе: {', '.join(OFFLINE_METHODS)}")
        if not cart:
            raise MenuError("Корзина пуста")
        with self.lock:
            total = sum(self.menu.price(ln) for ln in cart)
            check = self.inv.check_cart(cart)
            if not check.ok:
                raise CartUnavailable(check)
            order_id = uuid.uuid4().hex[:8]
            self.inv.commit(order_id, cart=cart)  # списание без резерва: деньги уже получены
            now = self.clock()
            self.inv.conn.execute(
                "INSERT INTO orders (id, status, cart, total, created_at, expires_at, paid_at, "
                "payment_status, payment_method, source) VALUES (?, 'paid', ?, ?, ?, ?, ?, 'offline', ?, ?)",
                (order_id, json.dumps([line_to_dict(ln) for ln in cart], ensure_ascii=False),
                 total, now, now, now, method, source),
            )
            return self.get(order_id)

    def create(self, cart: list[OrderLine], return_url_template: str, source: str = "site") -> dict[str, Any]:
        """return_url_template: ссылка возврата после оплаты, {order_id} подставится."""
        if not cart:
            raise MenuError("Корзина пуста")
        if source not in SOURCES:
            raise MenuError(f"Неизвестный источник заказа: {source}")
        with self.lock:
            total = sum(self.menu.price(ln) for ln in cart)
            check = self.inv.check_cart(cart)
            if not check.ok:
                raise CartUnavailable(check)
            order_id = uuid.uuid4().hex[:8]
            try:
                self.inv.reserve(order_id, cart, ttl_sec=self.timeout)
            except OutOfStock:
                raise CartUnavailable(self.inv.check_cart(cart)) from None
            description = f"Заказ {order_id}: " + "; ".join(self.menu.describe(ln) for ln in cart)
            try:
                payment = self.payments.create(
                    order_id, total, description, return_url_template.format(order_id=order_id)
                )
            except PaymentError:
                self.inv.release(order_id)
                raise
            now = self.clock()
            self.inv.conn.execute(
                "INSERT INTO orders (id, status, cart, total, payment_id, payment_url, created_at, expires_at, "
                "payment_status, payment_method, source) VALUES (?, 'awaiting_payment', ?, ?, ?, ?, ?, ?, ?, 'yookassa', ?)",
                (order_id, json.dumps([line_to_dict(ln) for ln in cart], ensure_ascii=False),
                 total, payment.id, payment.confirmation_url, now, now + self.timeout, payment.status, source),
            )
            return self.get(order_id)

    # ---------- чтение ----------

    def _row(self, order_id: str):
        row = self.inv.conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if row is None:
            raise KeyError(order_id)
        return row

    def _refunded_qty(self, order_id: str) -> dict[int, int]:
        """Сколько штук каждой позиции уже вернули: {номер позиции: штук}."""
        result: dict[int, int] = {}
        for r in self.inv.conn.execute(
            "SELECT lines FROM refunds WHERE order_id = ? AND status != 'canceled'", (order_id,)
        ):
            for x in json.loads(r["lines"]):
                result[x["index"]] = result.get(x["index"], 0) + x["qty"]
        return result

    def _to_dict(self, row) -> dict[str, Any]:
        cart = [line_from_dict(x) for x in json.loads(row["cart"])]
        refunded = self._refunded_qty(row["id"])
        order = dict(row)
        order["cart"] = [
            {
                "line": line_to_dict(ln),
                "description": self.menu.describe(ln),
                "price": self.menu.price(ln),
                "refunded_qty": refunded.get(i, 0),
            }
            for i, ln in enumerate(cart)
        ]
        order["refunds"] = [
            {k: r[k] for k in ("refund_id", "status", "amount", "restock", "reason", "created_at")}
            for r in self.inv.conn.execute("SELECT * FROM refunds WHERE order_id = ? ORDER BY id", (row["id"],))
        ]
        order["refunded_amount"] = sum(r["amount"] for r in order["refunds"] if r["status"] != "canceled")
        order["payment_method"] = order.get("payment_method") or "yookassa"  # заказы до появления колонки
        order["payment_method_name"] = METHOD_NAMES.get(order["payment_method"], order["payment_method"])
        return order

    # ---------- возвраты ----------

    def refund_threshold(self) -> int | None:
        """Порог из refund_policy: дороже — нужно согласие владельца."""
        for rule in self.menu.data.get("refund_policy", {}).get("needs_owner_approval", []):
            if rule.get("reason") == "amount_over":
                return rule.get("threshold")
        return None

    def refund(
        self,
        order_id: str,
        lines: list[int] | None = None,
        restock: bool = True,
        reason: str = "",
        owner_approved: bool = False,
    ) -> dict[str, Any]:
        """Бариста отменяет заказ целиком (lines=None) или отдельные позиции и возвращает деньги.

        restock=True: заказ ещё не готовили, продукты возвращаются на склад.
        restock=False: уже приготовили, продукты остаются списанными.
        """
        with self.lock:
            row = self._row(order_id)
            if row["status"] not in REFUNDABLE:
                raise ValueError("Вернуть деньги можно только за оплаченный и ещё не выданный заказ")
            cart = self._cart(row)
            refunded = self._refunded_qty(order_id)
            remaining = {i: ln.qty - refunded.get(i, 0) for i, ln in enumerate(cart)}
            indexes = sorted(set(lines)) if lines is not None else [i for i, q in remaining.items() if q > 0]
            for i in indexes:
                if i not in remaining:
                    raise ValueError(f"В заказе нет позиции №{i + 1}")
                if remaining[i] <= 0:
                    raise ValueError(f"За «{self.menu.describe(cart[i])}» деньги уже вернули")
            if not indexes:
                raise ValueError("Нечего возвращать")

            refund_lines = [cart[i].with_(qty=remaining[i]) for i in indexes]
            amount = sum(self.menu.price(ln) for ln in refund_lines)
            threshold = self.refund_threshold()
            if threshold is not None and amount > threshold and not owner_approved:
                raise PermissionError(f"Возврат {amount} ₽ больше {threshold} ₽: нужно согласие владельца")

            description = f"Возврат по заказу {order_id}: " + "; ".join(self.menu.describe(ln) for ln in refund_lines)
            # одинаковый набор позиций → тот же ключ: повторное нажатие не вернёт деньги дважды
            key = f"refund-{order_id}-" + "-".join(f"{i}x{remaining[i]}" for i in indexes)
            method = row["payment_method"] or "yookassa"
            if method in OFFLINE_METHODS:
                # продажа на кассе: деньги бариста отдаёт сам (наличными или отменой на терминале)
                result = Refund(f"manual-{method}-{key}", "succeeded")
            else:
                result = self.payments.refund(row["payment_id"], amount, description, key)  # PaymentError → ничего не меняем

            # продукты на склад: только если они были списаны (paid) и заказ не начинали готовить
            restocked = restock and row["status"] == "paid"
            if restocked:
                self.inv.return_order(order_id, cart=refund_lines)
            self.inv.conn.execute(
                "INSERT INTO refunds (order_id, refund_id, status, amount, lines, restock, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (order_id, result.id, result.status, amount,
                 json.dumps([{"index": i, "qty": remaining[i]} for i in indexes]),
                 int(restocked), reason or None, self.clock()),
            )
            if all(remaining[i] == 0 or i in indexes for i in remaining):
                self.inv.conn.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order_id,))
            return self.get(order_id)

    # ---------- смена ----------

    def _shift_start(self) -> float:
        """Начало текущей смены: закрытие прошлой или полночь сегодня по времени кофейни."""
        last = self.inv.conn.execute("SELECT MAX(closed_at) AS t FROM shifts").fetchone()["t"]
        if last:
            return last
        tz = ZoneInfo(self.menu.cafe.get("timezone", "Europe/Moscow"))
        now = datetime.fromtimestamp(self.clock(), tz)
        return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() - 1e-6

    # Период смены — (начало, конец]: всё, что было в момент закрытия, остаётся в закрытой смене

    def shift_summary(self) -> dict[str, Any]:
        """Сколько денег должно быть по каждому способу оплаты с начала смены."""
        with self.lock:
            start, now = self._shift_start(), self.clock()
            marks = ",".join("?" * len(REVENUE_STATUSES))
            # оплата заглушкой (payment_id fake-…) — не деньги, в смену не считаем
            method = ("CASE WHEN {p}payment_id LIKE 'fake-%' THEN 'stub' "
                      "ELSE COALESCE({p}payment_method, 'yookassa') END")
            sales = {r["m"]: (r["n"], r["s"] or 0) for r in self.inv.conn.execute(
                f"SELECT {method.format(p='')} AS m, COUNT(*) AS n, SUM(total) AS s FROM orders "
                f"WHERE paid_at > ? AND paid_at <= ? AND status IN ({marks}) GROUP BY m",
                (start, now, *REVENUE_STATUSES))}
            refunds = {r["m"]: r["s"] or 0 for r in self.inv.conn.execute(
                f"SELECT {method.format(p='o.')} AS m, SUM(r.amount) AS s FROM refunds r "
                "JOIN orders o ON o.id = r.order_id WHERE r.created_at > ? AND r.created_at <= ? AND r.status = 'succeeded' "
                "GROUP BY m", (start, now))}
        methods = {}
        for m in ("cash", "terminal", "yookassa"):
            count, total = sales.get(m, (0, 0))
            methods[m] = {"name": METHOD_NAMES[m], "orders": count, "sales": total,
                          "refunds": refunds.get(m, 0), "expected": total - refunds.get(m, 0)}
        return {
            "opened_at": start,
            "now": now,
            "methods": methods,
            "orders": sum(v["orders"] for v in methods.values()),
            "total": sum(v["expected"] for v in methods.values()),
        }

    def close_shift(self, cash_counted: int, terminal_reported: int, note: str = "") -> dict[str, Any]:
        """Закрыть смену: бариста вводит пересчитанные наличные (без размена) и итог сверки терминала.

        Расхождение = факт − ожидание: меньше нуля — недостача, больше — излишек (забыли внести продажу
        или возврат). Следующая смена начинается с этого момента.
        """
        for name, value in (("наличные", cash_counted), ("терминал", terminal_reported)):
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name}: нужна сумма в рублях, целое число не меньше нуля")
        with self.lock:
            summary = self.shift_summary()
            m = summary["methods"]
            self.inv.conn.execute(
                "INSERT INTO shifts (opened_at, closed_at, cash_expected, cash_counted, terminal_expected, "
                "terminal_reported, yookassa_sum, orders_count, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (summary["opened_at"], summary["now"], m["cash"]["expected"], cash_counted,
                 m["terminal"]["expected"], terminal_reported, m["yookassa"]["expected"], summary["orders"],
                 note or None),
            )
            return self.shift_report(self.inv.conn.execute("SELECT MAX(id) AS id FROM shifts").fetchone()["id"])

    def shift_report(self, shift_id: int) -> dict[str, Any]:
        row = self.inv.conn.execute("SELECT * FROM shifts WHERE id = ?", (shift_id,)).fetchone()
        if row is None:
            raise KeyError(shift_id)
        s = dict(row)
        s["cash_diff"] = s["cash_counted"] - s["cash_expected"]
        s["terminal_diff"] = s["terminal_reported"] - s["terminal_expected"]
        s["ok"] = s["cash_diff"] == 0 and s["terminal_diff"] == 0
        return s

    def shifts(self, since: float | None = None, until: float | None = None, limit: int = 30) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.inv.conn.execute(
                "SELECT id FROM shifts WHERE closed_at BETWEEN ? AND ? ORDER BY closed_at DESC LIMIT ?",
                (since or 0, until or 1e18, limit),
            ).fetchall()
            return [self.shift_report(r["id"]) for r in rows]

    def get(self, order_id: str) -> dict[str, Any]:
        with self.lock:
            return self._to_dict(self._row(order_id))

    def list(self, statuses: tuple[str, ...], limit: int = 50) -> list[dict[str, Any]]:
        marks = ",".join("?" * len(statuses))
        with self.lock:
            rows = self.inv.conn.execute(
                f"SELECT * FROM orders WHERE status IN ({marks}) ORDER BY created_at LIMIT ?",
                (*statuses, limit),
            ).fetchall()
            return [self._to_dict(r) for r in rows]

    # ---------- смена статусов ----------

    def _watching_late_payment(self, row) -> bool:
        """Заказ отменён по таймауту, а платёж в ЮKassa ещё может пройти."""
        return (
            row["status"] == "cancelled"
            and row["cancel_reason"] in WATCHED_REASONS
            and row["payment_status"] not in FINAL_STATUSES
            and self.clock() < row["created_at"] + PROVIDER_PAYMENT_TTL + 600
        )

    def refresh(self, order_id: str) -> dict[str, Any]:
        """Спрашивает статус платежа у провайдера и двигает заказ."""
        with self.lock:
            row = self._row(order_id)
            if row["status"] == "awaiting_payment" or self._watching_late_payment(row):
                status = self.payments.status(row["payment_id"])
                if status != row["payment_status"]:
                    self.inv.conn.execute("UPDATE orders SET payment_status = ? WHERE id = ?", (status, order_id))
                if row["status"] == "awaiting_payment":
                    if status == "succeeded":
                        self._mark_paid(row)
                    elif status == "canceled":
                        self._cancel(order_id, "платёж отменён")
                elif status == "succeeded":
                    if row["cancel_reason"] == BARISTA_REASON:
                        self._auto_refund(row)
                    else:
                        self._late_paid(row)
            return self.get(order_id)

    def cancel_unpaid(self, order_id: str) -> dict[str, Any]:
        """Бариста отменяет неоплаченный заказ: клиент передумал или ошибся.

        Сначала уточняем статус платежа: вдруг клиент только что оплатил — тогда нужен возврат.
        """
        with self.lock:
            if self._row(order_id)["status"] != "awaiting_payment":
                raise ValueError("Отменить без возврата можно только неоплаченный заказ")
            try:
                order = self.refresh(order_id)
            except PaymentError:
                order = self.get(order_id)  # ЮKassa недоступна: если оплата пройдёт, вернём автоматически
            if order["status"] == "paid":
                raise ValueError("Клиент уже оплатил заказ — используйте «Отменить заказ» с возвратом денег")
            if order["status"] == "awaiting_payment":
                self._cancel(order_id, BARISTA_REASON)
            return self.get(order_id)

    def _auto_refund(self, row) -> None:
        """Заказ отменил бариста, а клиент всё равно оплатил: возвращаем деньги сами.

        Продукты по заказу не списывались, поэтому склад не трогаем.
        """
        order_id = row["id"]
        cart = self._cart(row)
        try:
            result = self.payments.refund(
                row["payment_id"], row["total"],
                f"Автовозврат: заказ {order_id} отменён до оплаты", f"refund-{order_id}-auto",
            )
        except PaymentError as e:
            self.inv.conn.execute(
                "UPDATE orders SET status = 'refund_needed', paid_at = ?, note = ? WHERE id = ?",
                (self.clock(), f"Оплачен после отмены бариста, автовозврат не прошёл: {e}", order_id),
            )
            return
        self.inv.conn.execute(
            "INSERT INTO refunds (order_id, refund_id, status, amount, lines, restock, reason, created_at) "
            "VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
            (order_id, result.id, result.status, row["total"],
             json.dumps([{"index": i, "qty": ln.qty} for i, ln in enumerate(cart)]),
             "автовозврат: оплачен после отмены бариста", self.clock()),
        )
        self.inv.conn.execute(
            "UPDATE orders SET status = 'refunded', paid_at = ?, note = ? WHERE id = ?",
            (self.clock(), "Оплачен после отмены — деньги возвращены автоматически", order_id),
        )

    def _cart(self, row) -> list[OrderLine]:
        return [line_from_dict(x) for x in json.loads(row["cart"])]

    def _mark_paid(self, row, note: str | None = None) -> None:
        self.inv.commit(row["id"], cart=self._cart(row))
        self.inv.conn.execute(
            "UPDATE orders SET status = 'paid', paid_at = ?, cancel_reason = NULL, note = ? WHERE id = ?",
            (self.clock(), note, row["id"]),
        )

    def _late_paid(self, row) -> None:
        """Клиент оплатил уже отменённый заказ: готовим, если продукты есть, иначе нужен возврат."""
        try:
            self.inv.reserve(row["id"], self._cart(row))
        except OutOfStock as e:
            self.inv.conn.execute(
                "UPDATE orders SET status = 'refund_needed', paid_at = ?, note = ? WHERE id = ?",
                (self.clock(), f"Оплачен после отмены, а продуктов уже нет: {e}", row["id"]),
            )
            return
        self._mark_paid(row, note="Оплачен после отмены счёта, продукты были: заказ принят")

    def _cancel(self, order_id: str, reason: str) -> None:
        self.inv.release(order_id)
        self.inv.conn.execute(
            "UPDATE orders SET status = 'cancelled', cancel_reason = ? WHERE id = ? AND status = 'awaiting_payment'",
            (reason, order_id),
        )

    def mark_ready(self, order_id: str) -> dict[str, Any]:
        with self.lock:
            if self._row(order_id)["status"] != "paid":
                raise ValueError("Готовым можно отметить только оплаченный заказ")
            self.inv.conn.execute(
                "UPDATE orders SET status = 'ready', ready_at = ? WHERE id = ?", (self.clock(), order_id)
            )
            return self.get(order_id)

    def tick(self) -> list[str]:
        """Фоновая задача: проверить оплату висящих заказов, просроченные отменить."""
        cancelled = []
        with self.lock:
            rows = self.inv.conn.execute(
                "SELECT id, expires_at FROM orders WHERE status = 'awaiting_payment'"
            ).fetchall()
            for row in rows:
                try:
                    status = self.refresh(row["id"])["status"]
                except PaymentError:
                    # ЮKassa недоступна: просроченный заказ всё равно отменяем,
                    # а если оплата всё-таки прошла, её подхватит наблюдение за поздней оплатой
                    status = "awaiting_payment"
                if status == "awaiting_payment" and self.clock() >= row["expires_at"]:
                    self._cancel(row["id"], TIMEOUT_REASON)
                    cancelled.append(row["id"])
            self.inv.expire()

            late = self.inv.conn.execute(
                "SELECT * FROM orders WHERE status = 'cancelled' AND cancel_reason IN (?, ?) AND created_at > ?",
                (*WATCHED_REASONS, self.clock() - PROVIDER_PAYMENT_TTL - 600),
            ).fetchall()
            for row in late:
                if self._watching_late_payment(row):
                    try:
                        self.refresh(row["id"])
                    except PaymentError:
                        continue
        return cancelled


def problems_to_json(check: CartCheck) -> list[dict[str, Any]]:
    return [
        {
            "index": p.index,
            "description": p.description,
            "missing": [s.name for s in p.shortages],
            "alternatives": [
                {"line": line_to_dict(a), "description": d}
                for a, d in zip(p.alternatives, p.alternative_descriptions)
            ],
        }
        for p in check.problems
    ]
