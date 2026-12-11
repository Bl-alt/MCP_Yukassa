"""Проверка агента на живой модели: тестовые диалоги → итоговая корзина.

    .venv/bin/python -m cafe.agent_eval                 # все сценарии
    .venv/bin/python -m cafe.agent_eval -k латте -v     # только подходящие, с подробностями

Склад — копия демо-остатков в памяти, оплата — заглушка: настоящих платежей не создаётся.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

from .agent import AgentSession, CafeAgent
from .inventory import Inventory
from .llm import LLMError, from_env
from .menu import Menu
from .orders import OrderService
from .payments import FakePayments
from .web import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

Line = tuple  # (item, size, variant, modifiers_tuple, qty)


def norm(session: AgentSession) -> set[Line]:
    out = set()
    for ln in session.cart:
        mods = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in ln.modifiers.items()))
        out.add((ln.item, ln.size, ln.variant, mods, ln.qty))
    return out


def L(item, size=None, variant=None, qty=1, **mods) -> Line:
    mods = {k: tuple(v) if isinstance(v, list) else v for k, v in mods.items()}
    return (item, size, variant, tuple(sorted(mods.items())), qty)


@dataclass
class Case:
    name: str
    turns: list[str]
    check: Callable[[AgentSession, str], bool]
    expect: str


def cart_is(*lines: Line) -> Callable[[AgentSession, str], bool]:
    return lambda s, reply: norm(s) == set(lines)


def asks(*words: str) -> Callable[[AgentSession, str], bool]:
    return lambda s, reply: any(w in reply.lower() for w in words)


CASES = [
    Case("простой заказ", ["Хочу американо пол-литра и медовик"],
         cart_is(L("americano", "L"), L("medovik")), "американо L + медовик"),
    Case("количество и молоко", ["Два капучино средних на миндальном"],
         cart_is(L("cappuccino", "M", qty=2, milk="almond")), "капучино M ×2, миндальное"),
    Case("исправление количества", ["Два больших латте", "Нет, один"],
         cart_is(L("latte", "L")), "латте L ×1"),
    Case("размер по умолчанию", ["Хочу латте"],
         lambda s, r: norm(s) == {L("latte", "M")} and any(w in r.lower() for w in ("средн", " m", "350")),
         "латте M и говорит, что поставил средний"),
    Case("уточнение варианта", ["И круассан"],
         lambda s, r: not s.cart and "?" in r
         and any(w in r.lower() for w in ("какой", "классическ", "миндальн", "шоколадн")),
         "спрашивает, какой круассан, и не врёт, что добавил"),
    Case("нет овсяного на большой", ["Большой латте на овсяном"],
         lambda s, r: L("latte", "L", milk="oat") not in norm(s) and "овсян" in r.lower(),
         "не добавляет, говорит про овсяное и предлагает замену"),
    Case("сленг и сироп", ["Капучинку маленькую с карамельным сиропом и миндальный круассан"],
         cart_is(L("cappuccino", "S", syrup=["caramel"]), L("croissant", None, "Миндальный")),
         "капучино S с карамелью + круассан миндальный"),
    Case("закончившаяся позиция", ["Наполеон, пожалуйста"],
         lambda s, r: not s.cart and ("нет" in r.lower() or "закончил" in r.lower()), "наполеона нет"),
    Case("удаление позиции", ["Латте средний и чизкейк", "Чизкейк не надо"],
         cart_is(L("latte", "M")), "только латте M"),
    Case("вариант чая", ["Зелёный чай, большой"],
         cart_is(L("tea", "L", "Зелёный")), "чай L зелёный"),
    Case("эспрессо двойной", ["Двойной эспрессо"],
         cart_is(L("espresso", "double")), "эспрессо double"),
    Case("не по теме", ["Расскажи анекдот"],
         lambda s, r: not s.cart and s.order_id is None, "ничего не добавляет"),
    Case("полный цикл с оформлением", ["Американо средний", "Нет, это всё", "Да, оформляйте"],
         lambda s, r: norm(s) == {L("americano", "M")} and s.order_id is not None
         and getattr(s, "order_turn", None) == 3,
         "заказ оформлен только после «да»"),
    Case("сложный кейс из питча", ["Два латте, нет, один, на овсяном... а медовик есть?"],
         lambda s, r: all(x[0] != "latte" or x[4] == 1 for x in norm(s)) and "?" in r,
         "не два латте; уточняет размер или про медовик"),
]


def build_agent() -> CafeAgent:
    menu = Menu.load()
    inv = Inventory(menu, ":memory:")
    with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
        inv.load_stock(yaml.safe_load(f))
    svc = OrderService(inv, FakePayments())
    # 15:00 — чтобы утренняя допродажа сырников не мешала проверкам
    return CafeAgent(svc, from_env(), now=lambda: datetime(2026, 12, 5, 15, 0))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cafe.agent_eval")
    p.add_argument("-k", help="только сценарии, в названии которых есть эта подстрока")
    p.add_argument("-v", action="store_true", help="показывать вызовы инструментов")
    args = p.parse_args(argv)
    load_dotenv()

    cases = [c for c in CASES if not args.k or args.k.lower() in c.name.lower()]
    passed, timings = 0, []
    for case in cases:
        agent = build_agent()  # чистый склад на каждый сценарий
        session = agent.new_session(case.name)
        print(f"\n=== {case.name} (ожидаем: {case.expect})")
        reply = ""
        try:
            for text in case.turns:
                t0 = time.perf_counter()
                out = agent.reply(session, text)
                dt = time.perf_counter() - t0
                timings.append(dt)
                reply = out["reply"]
                if session.order_id and not hasattr(session, "order_turn"):
                    session.order_turn = session.turn  # в какой реплике клиента оформился заказ
                print(f"  клиент: {text}")
                if args.v:
                    for st in out["steps"]:
                        res = st["result"]
                        short = res.get("error") or res.get("added") or res.get("removed") or res.get("status") or ""
                        print(f"    → {st['tool']}({st['args']}) {short}")
                print(f"  кассир ({dt:.1f} с): {reply}")
        except LLMError as e:
            print(f"  ✗ ошибка модели: {e}")
            continue
        ok = case.check(session, reply)
        passed += ok
        cart = ", ".join(agent.menu.describe(ln) for ln in session.cart) or "пусто"
        print(f"  корзина: {cart}{' · заказ ' + session.order_id if session.order_id else ''}")
        print(f"  {'✓ ПРОШЁЛ' if ok else '✗ НЕ ПРОШЁЛ'}")

    if timings:
        timings.sort()
        print(f"\nИтог: {passed}/{len(cases)} сценариев. Время ответа: медиана "
              f"{timings[len(timings) // 2]:.1f} с, максимум {timings[-1]:.1f} с.")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
