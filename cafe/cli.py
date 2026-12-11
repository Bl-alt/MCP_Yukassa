"""Консольное управление складом (для разработки и демо).

    python -m cafe.cli seed                     # загрузить stock_seed.yaml
    python -m cafe.cli show [--low]             # остатки
    python -m cafe.cli menu                     # что сейчас можно приготовить
    python -m cafe.cli restock milk_oat 2000    # приход
    python -m cafe.cli set milk_oat 0           # инвентаризация
    python -m cafe.cli out medovik              # «закончилось»
    python -m cafe.cli check latte:L:milk=oat medovik
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from .inventory import Inventory
from .menu import DEFAULT_MENU, Menu, MenuError, OrderLine

ROOT = Path(__file__).resolve().parent.parent


def parse_line(text: str) -> OrderLine:
    """latte:L:milk=oat:syrup=vanilla+caramel:extra_shot=1:x2  |  croissant:Миндальный"""
    item, *parts = text.split(":")
    line = OrderLine(item)
    for part in parts:
        if part.startswith("x") and part[1:].isdigit():
            line.qty = int(part[1:])
        elif "=" in part:
            key, value = part.split("=", 1)
            line.modifiers[key] = value.split("+") if "+" in value or key == "syrup" else value
        elif part in ("S", "M", "L", "single", "double"):
            line.size = part
        else:
            line.variant = part
    return line


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cafe.cli", description="Склад кофейни")
    p.add_argument("--menu", default=os.environ.get("MENU_PATH", DEFAULT_MENU))
    p.add_argument("--db", default=os.environ.get("INVENTORY_DB", ROOT / "inventory.db"))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed", help="загрузить начальные остатки")
    s.add_argument("file", nargs="?", default=ROOT / "stock_seed.yaml")
    s = sub.add_parser("show", help="остатки")
    s.add_argument("--low", action="store_true", help="только то, что заканчивается")
    sub.add_parser("menu", help="что можно приготовить")
    for name, help_ in (("restock", "приход"), ("set", "выставить остаток")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("ingredient")
        s.add_argument("qty", type=float)
    s = sub.add_parser("out", help="ингредиент закончился")
    s.add_argument("ingredient")
    s = sub.add_parser("check", help="проверить корзину")
    s.add_argument("lines", nargs="+")
    args = p.parse_args(argv)

    try:
        menu = Menu.load(args.menu)
        inv = Inventory(menu, args.db)
        if args.cmd == "seed":
            with open(args.file, encoding="utf-8") as f:
                inv.load_stock(yaml.safe_load(f))
            print(f"Остатки загружены из {args.file}")
        elif args.cmd == "show":
            rows = inv.low_stock() if args.low else inv.snapshot()
            for r in rows:
                mark = "  ⚠ мало" if r["low"] else ""
                res = f" (в резерве {r['reserved']:g})" if r["reserved"] else ""
                print(f"{r['name']:<32} {r['available']:>8g} {r['unit']:<3}{res}{mark}")
        elif args.cmd == "menu":
            for item_id, a in inv.menu_availability().items():
                if a["available"]:
                    off = [s for s, ok in a["sizes"].items() if not ok]
                    off += [v for v, ok in a["variants"].items() if not ok]
                    off += [o for g in a["options"].values() for o, ok in g.items() if not ok]
                    print(f"✓ {a['name']}" + (f"  (нет: {', '.join(off)})" if off else ""))
                else:
                    print(f"✗ {a['name']}")
        elif args.cmd == "restock":
            print(f"{menu.ingredient_name(args.ingredient)}: теперь {inv.restock(args.ingredient, args.qty):g}")
        elif args.cmd == "set":
            print(f"{menu.ingredient_name(args.ingredient)}: теперь {inv.set_qty(args.ingredient, args.qty):g}")
        elif args.cmd == "out":
            items = inv.mark_out(args.ingredient)
            names = ", ".join(menu.item(i)["name"] for i in items)
            print(f"Закончилось: {menu.ingredient_name(args.ingredient)}. Затронуто: {names or 'ничего'}")
        elif args.cmd == "check":
            print(inv.check_cart([parse_line(t) for t in args.lines]).summary())
    except (MenuError, ValueError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
