"""Склад кофейни: остатки ингредиентов в SQLite, резервы под неоплаченные заказы, списания.

Жизненный цикл заказа:
    check_cart()  → агент проверяет корзину и получает варианты замены;
    reserve()     → при выставлении счёта ингредиенты резервируются на payment_timeout_min;
    commit()      → платёж прошёл: резерв превращается в списание;
    release() / expire() → счёт отменён или не оплачен вовремя: резерв снимается.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from .menu import Menu, MenuError, OrderLine

EPS = 1e-9

SCHEMA = """
CREATE TABLE IF NOT EXISTS stock (
    ingredient TEXT PRIMARY KEY,
    qty        REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reservations (
    order_id   TEXT NOT NULL,
    ingredient TEXT NOT NULL,
    qty        REAL NOT NULL,
    expires_at REAL NOT NULL,
    PRIMARY KEY (order_id, ingredient)
);
CREATE TABLE IF NOT EXISTS stock_moves (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ingredient TEXT NOT NULL,
    delta      REAL NOT NULL,
    reason     TEXT NOT NULL,   -- sale | restock | writeoff | adjust | return
    order_id   TEXT,
    note       TEXT,
    ts         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS moves_order ON stock_moves(order_id);
"""


@dataclass
class Shortage:
    ingredient: str
    name: str
    unit: str
    need: float
    available: float

    @property
    def missing(self) -> float:
        return self.need - self.available

    def __str__(self) -> str:
        return f"{self.name}: нужно {self.need:g} {self.unit}, есть {max(self.available, 0):g} {self.unit}"


class OutOfStock(Exception):
    def __init__(self, shortages: list[Shortage]):
        self.shortages = shortages
        super().__init__("Не хватает: " + "; ".join(map(str, shortages)))


@dataclass
class LineProblem:
    index: int                  # номер позиции в корзине
    line: OrderLine
    description: str            # «Латте L, Овсяное»
    shortages: list[Shortage]
    alternatives: list[OrderLine] = field(default_factory=list)
    alternative_descriptions: list[str] = field(default_factory=list)


@dataclass
class CartCheck:
    ok: bool
    problems: list[LineProblem] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return "Всё в наличии"
        lines = []
        for p in self.problems:
            text = f"{p.description}: не хватает " + ", ".join(s.name for s in p.shortages)
            if p.alternative_descriptions:
                text += ". Можно: " + "; ".join(p.alternative_descriptions)
            lines.append(text)
        return "\n".join(lines)


class Inventory:
    def __init__(
        self,
        menu: Menu,
        db_path: str | Path = ":memory:",
        clock: Callable[[], float] = time.time,
    ):
        self.menu = menu
        self.clock = clock
        self.conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        now = self.clock()
        self.conn.executemany(
            "INSERT OR IGNORE INTO stock (ingredient, qty, updated_at) VALUES (?, 0, ?)",
            [(ing, now) for ing in menu.ingredients],
        )

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Транзакция с блокировкой на запись: два заказа не заберут один медовик."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # ---------- чтение остатков ----------

    def _check_ingredient(self, ingredient: str) -> None:
        if ingredient not in self.menu.ingredients:
            raise MenuError(f"Нет ингредиента «{ingredient}»")

    def qty(self, ingredient: str) -> float:
        self._check_ingredient(ingredient)
        row = self.conn.execute("SELECT qty FROM stock WHERE ingredient = ?", (ingredient,)).fetchone()
        return row["qty"]

    def _reserved_map(self, exclude_order: str | None = None) -> dict[str, float]:
        rows = self.conn.execute(
            "SELECT ingredient, SUM(qty) AS q FROM reservations "
            "WHERE expires_at > ? AND order_id IS NOT ? GROUP BY ingredient",
            (self.clock(), exclude_order),
        ).fetchall()
        return {r["ingredient"]: r["q"] for r in rows}

    def available_map(self, exclude_order: str | None = None) -> dict[str, float]:
        """Сколько можно потратить: остаток минус активные резервы других заказов."""
        reserved = self._reserved_map(exclude_order)
        rows = self.conn.execute("SELECT ingredient, qty FROM stock").fetchall()
        return {r["ingredient"]: r["qty"] - reserved.get(r["ingredient"], 0) for r in rows}

    def available(self, ingredient: str) -> float:
        self._check_ingredient(ingredient)
        return self.available_map()[ingredient]

    def snapshot(self) -> list[dict[str, Any]]:
        """Таблица остатков для экрана владельца/бариста."""
        reserved = self._reserved_map()
        rows = self.conn.execute("SELECT ingredient, qty FROM stock ORDER BY ingredient").fetchall()
        result = []
        for r in rows:
            info = self.menu.ingredients.get(r["ingredient"])
            if info is None:  # ингредиент убрали из menu.yaml, а строка в базе осталась
                continue
            res = reserved.get(r["ingredient"], 0)
            available = r["qty"] - res
            result.append({
                "ingredient": r["ingredient"],
                "name": info["name"],
                "unit": info["unit"],
                "qty": r["qty"],
                "reserved": res,
                "available": available,
                "min_qty": info.get("min_qty", 0),
                "low": available < info.get("min_qty", 0),
            })
        return result

    def low_stock(self) -> list[dict[str, Any]]:
        return [row for row in self.snapshot() if row["low"]]

    # ---------- проверка корзины ----------

    def _shortages(self, need: dict[str, float], available: dict[str, float]) -> list[Shortage]:
        result = []
        for ing, q in need.items():
            have = available.get(ing, 0)
            if q > have + EPS:
                info = self.menu.ingredients[ing]
                result.append(Shortage(ing, info["name"], info["unit"], q, have))
        return result

    def can_make(self, line: OrderLine) -> bool:
        return not self._shortages(self.menu.requirements(line), self.available_map())

    def check_cart(
        self, cart: list[OrderLine], order_id: str | None = None, max_alternatives: int = 3
    ) -> CartCheck:
        """Хватит ли ингредиентов на всю корзину сразу. Для проблемных позиций предлагает замены.

        order_id: если для заказа уже есть резерв, он не считается занятым (заказ меняют).
        """
        available = self.available_map(exclude_order=order_id)
        needs = [self.menu.requirements(line) for line in cart]
        total: dict[str, float] = {}
        for need in needs:
            for ing, q in need.items():
                total[ing] = total.get(ing, 0) + q
        short = {s.ingredient for s in self._shortages(total, available)}
        if not short:
            return CartCheck(ok=True)

        problems = []
        for i, (line, need) in enumerate(zip(cart, needs)):
            if not short & need.keys():
                continue
            # что останется этой позиции, если остальные позиции корзины уже сделаны
            budget = dict(available)
            for j, other in enumerate(needs):
                if j != i:
                    for ing, q in other.items():
                        budget[ing] = budget.get(ing, 0) - q
            line_short = self._shortages(need, budget) or [
                s for s in self._shortages(total, available) if s.ingredient in need
            ]
            alts = self.alternatives(line, budget, limit=max_alternatives)
            problems.append(LineProblem(
                index=i,
                line=line,
                description=self.menu.describe(line),
                shortages=line_short,
                alternatives=alts,
                alternative_descriptions=[self.menu.describe(a) for a in alts],
            ))
        return CartCheck(ok=False, problems=problems)

    def alternatives(
        self, line: OrderLine, budget: dict[str, float] | None = None, limit: int = 3
    ) -> list[OrderLine]:
        """Похожие позиции, которые можно сделать из того, что есть.

        Порядок: меньше штук → другой размер → другое молоко → другой вариант →
        другая позиция той же категории.
        """
        if budget is None:
            budget = self.available_map()
        line = self.menu.normalize(line)
        item = self.menu.item(line.item)
        candidates: list[OrderLine] = []

        # «три медовика» → «есть два»
        if line.qty > 1:
            one = self.menu.requirements(line.with_(qty=1))
            fits = min(
                (int((budget.get(ing, 0) + EPS) // q) for ing, q in one.items() if q > 0), default=0
            )
            candidates = [line.with_(qty=fits)] if 0 < fits < line.qty else []

        sizes = self.menu.sizes_of(line.item)
        if line.size in sizes:
            pos = sizes.index(line.size)
            # сначала ближайшие, меньший размер раньше большего
            for size in sorted((s for s in sizes if s != line.size), key=lambda s: (abs(sizes.index(s) - pos), sizes.index(s))):
                candidates.append(line.with_(size=size))

        for group in item.get("modifiers", []):
            g = self.menu.modifiers[group]
            if "slot" in g:
                current = line.modifiers.get(group, g["default"])
                for opt in g["options"]:
                    if opt != current:
                        mods = {**line.modifiers, group: opt}
                        if opt == g["default"]:
                            mods.pop(group)
                        candidates.append(line.with_(modifiers=mods))

        for variant in self.menu.variants_of(line.item):
            if variant != line.variant:
                candidates.append(line.with_(variant=variant))

        for other_id, other in self.menu.items.items():
            if other_id == line.item or other["category"] != item["category"]:
                continue
            other_sizes = self.menu.sizes_of(other_id)
            size = line.size if line.size in other_sizes else (other_sizes[0] if other_sizes else None)
            variants = self.menu.variants_of(other_id)
            mods = {k: v for k, v in line.modifiers.items() if k in other.get("modifiers", [])}
            candidates.append(OrderLine(other_id, size, variants[0] if variants else None, mods, line.qty))

        result = []
        for cand in candidates:
            try:
                need = self.menu.requirements(cand)
            except MenuError:
                continue
            if not self._shortages(need, budget):
                result.append(cand)
                if len(result) >= limit:
                    break
        return result

    def menu_availability(self) -> dict[str, dict[str, Any]]:
        """Что из меню можно сделать прямо сейчас: по позициям, размерам и опциям модификаторов.

        Агент берёт это в get_menu(), чтобы не предлагать то, чего нет.
        """
        available = self.available_map()
        result: dict[str, dict[str, Any]] = {}
        for item_id, item in self.menu.items.items():
            lines = self.menu.all_variants(item_id)
            ok_lines = [ln for ln in lines if not self._shortages(self.menu.requirements(ln), available)]
            sizes = {s: any(ln.size == s for ln in ok_lines) for s in self.menu.sizes_of(item_id)}
            variants = {v: any(ln.variant == v for ln in ok_lines) for v in self.menu.variants_of(item_id)}
            options: dict[str, dict[str, bool]] = {}
            for group in item.get("modifiers", []):
                g = self.menu.modifiers[group]
                if "slot" in g:
                    options[group] = {
                        opt: any(ln.modifiers.get(group) == opt for ln in ok_lines) for opt in g["options"]
                    }
                elif "portion" in g:
                    options[group] = {
                        opt: available.get(o["ingredient"], 0) + EPS >= g["portion"]
                        for opt, o in g["options"].items()
                    }
                elif "adds" in g:
                    options[group] = {"available": not self._shortages(g["adds"], available)}
            result[item_id] = {
                "name": item["name"],
                "available": bool(ok_lines),
                "sizes": sizes,
                "variants": variants,
                "options": options,
            }
        return result

    # ---------- резерв и списание ----------

    def reserve(self, order_id: str, cart: list[OrderLine], ttl_sec: float | None = None) -> dict[str, float]:
        """Резервирует ингредиенты под заказ. Повторный вызов заменяет прошлый резерв (заказ изменили)."""
        if ttl_sec is None:
            ttl_sec = self.menu.cafe.get("payment_timeout_min", 5) * 60
        need = self.menu.cart_requirements(cart)
        with self._tx() as db:
            db.execute("DELETE FROM reservations WHERE order_id = ?", (order_id,))
            shortages = self._shortages(need, self.available_map())
            if shortages:
                raise OutOfStock(shortages)
            expires = self.clock() + ttl_sec
            db.executemany(
                "INSERT INTO reservations (order_id, ingredient, qty, expires_at) VALUES (?, ?, ?, ?)",
                [(order_id, ing, q, expires) for ing, q in need.items()],
            )
        return need

    def commit(self, order_id: str, cart: list[OrderLine] | None = None) -> dict[str, float]:
        """Заказ оплачен: списывает ингредиенты.

        Если резерв уже истёк и удалён (оплатили в последний момент), передайте cart:
        спишем по корзине. Остаток может уйти в минус: это видно в отчёте, и бариста отметит,
        чего нет на самом деле.
        """
        with self._tx() as db:
            if db.execute(
                "SELECT 1 FROM stock_moves WHERE order_id = ? AND reason = 'sale' LIMIT 1", (order_id,)
            ).fetchone():
                raise ValueError(f"Заказ {order_id} уже списан")
            rows = db.execute(
                "SELECT ingredient, qty FROM reservations WHERE order_id = ?", (order_id,)
            ).fetchall()
            if rows:
                need = {r["ingredient"]: r["qty"] for r in rows}
            elif cart is not None:
                need = self.menu.cart_requirements(cart)
            else:
                raise ValueError(f"Для заказа {order_id} нет резерва")
            now = self.clock()
            for ing, q in need.items():
                db.execute("UPDATE stock SET qty = qty - ?, updated_at = ? WHERE ingredient = ?", (q, now, ing))
                db.execute(
                    "INSERT INTO stock_moves (ingredient, delta, reason, order_id, ts) VALUES (?, ?, 'sale', ?, ?)",
                    (ing, -q, order_id, now),
                )
            db.execute("DELETE FROM reservations WHERE order_id = ?", (order_id,))
        return need

    def release(self, order_id: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM reservations WHERE order_id = ?", (order_id,))

    def expire(self) -> list[str]:
        """Снимает просроченные резервы. Возвращает id заказов, которые надо отменить."""
        with self._tx() as db:
            now = self.clock()
            orders = [
                r["order_id"]
                for r in db.execute(
                    "SELECT DISTINCT order_id FROM reservations WHERE expires_at <= ?", (now,)
                ).fetchall()
            ]
            db.execute("DELETE FROM reservations WHERE expires_at <= ?", (now,))
        return orders

    def return_order(self, order_id: str, cart: list[OrderLine] | None = None) -> dict[str, float]:
        """Возврат на склад: заказ оплатили, но не начали готовить (полный возврат денег).

        cart: вернуть только эти позиции (частичный возврат). По умолчанию весь заказ.
        """
        with self._tx() as db:
            if cart is not None:
                back = self.menu.cart_requirements(cart)
            else:
                rows = db.execute(
                    "SELECT ingredient, -SUM(delta) AS q FROM stock_moves "
                    "WHERE order_id = ? AND reason IN ('sale', 'return') GROUP BY ingredient",
                    (order_id,),
                ).fetchall()
                back = {r["ingredient"]: r["q"] for r in rows if r["q"] > EPS}
            now = self.clock()
            for ing, q in back.items():
                db.execute("UPDATE stock SET qty = qty + ?, updated_at = ? WHERE ingredient = ?", (q, now, ing))
                db.execute(
                    "INSERT INTO stock_moves (ingredient, delta, reason, order_id, ts) VALUES (?, ?, 'return', ?, ?)",
                    (ing, q, order_id, now),
                )
        return back

    # ---------- ручные операции бариста и владельца ----------

    def _move(self, ingredient: str, new_qty: float | None, delta: float | None, reason: str, note: str | None) -> float:
        self._check_ingredient(ingredient)
        with self._tx() as db:
            old = db.execute("SELECT qty FROM stock WHERE ingredient = ?", (ingredient,)).fetchone()["qty"]
            new = new_qty if new_qty is not None else old + delta
            now = self.clock()
            db.execute("UPDATE stock SET qty = ?, updated_at = ? WHERE ingredient = ?", (new, now, ingredient))
            db.execute(
                "INSERT INTO stock_moves (ingredient, delta, reason, note, ts) VALUES (?, ?, ?, ?, ?)",
                (ingredient, new - old, reason, note, now),
            )
        return new

    def restock(self, ingredient: str, qty: float, note: str | None = None) -> float:
        """Приход: «пришло 10 л молока» → restock("milk_cow", 10000)."""
        if qty <= 0:
            raise ValueError("Количество прихода должно быть больше нуля")
        return self._move(ingredient, None, qty, "restock", note)

    def set_qty(self, ingredient: str, qty: float, note: str | None = None) -> float:
        """Инвентаризация: выставить фактический остаток."""
        if qty < 0:
            raise ValueError("Остаток не может быть отрицательным")
        return self._move(ingredient, qty, None, "adjust", note)

    def mark_out(self, ingredient: str, note: str | None = None) -> list[str]:
        """Бариста: «закончилось». Обнуляет остаток и возвращает позиции, на которые это влияет."""
        self._move(ingredient, 0, None, "writeoff", note or "закончилось")
        return self.menu.items_using(ingredient)

    def load_stock(self, stock: dict[str, float], note: str = "начальные остатки") -> None:
        """Выставить остатки разом (сид для демо, результат инвентаризации)."""
        unknown = [ing for ing in stock if ing not in self.menu.ingredients]
        if unknown:
            raise MenuError("Неизвестные ингредиенты: " + ", ".join(unknown))
        for ing, q in stock.items():
            self.set_qty(ing, q, note)

    def moves(self, order_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if order_id:
            rows = self.conn.execute(
                "SELECT * FROM stock_moves WHERE order_id = ? ORDER BY id", (order_id,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM stock_moves ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
