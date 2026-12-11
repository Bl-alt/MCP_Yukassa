"""Меню кофейни: загрузка menu.yaml, проверка и расчёт расхода ингредиентов.

Позиция заказа (OrderLine) раскладывается по техкарте в словарь
{ингредиент: количество}. Остатки этот модуль не знает, ими занимается inventory.py.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MENU = Path(__file__).resolve().parent.parent / "menu.yaml"


class MenuError(ValueError):
    """Ошибка в menu.yaml или в позиции заказа (нет такой позиции, размера и т. п.)."""


@dataclass
class OrderLine:
    """Одна позиция заказа.

    modifiers: {"milk": "oat", "syrup": ["vanilla"], "extra_shot": 1, "sugar": "без сахара"}
    """

    item: str
    size: str | None = None
    variant: str | None = None
    modifiers: dict[str, Any] = field(default_factory=dict)
    qty: int = 1

    def with_(self, **changes: Any) -> "OrderLine":
        data = {
            "item": self.item,
            "size": self.size,
            "variant": self.variant,
            "modifiers": dict(self.modifiers),
            "qty": self.qty,
        }
        data.update(changes)
        return OrderLine(**data)


class Menu:
    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.cafe: dict[str, Any] = data.get("cafe", {})
        self.modifiers: dict[str, Any] = data.get("modifiers", {})
        self.ingredients: dict[str, Any] = data.get("ingredients", {})
        self.recipes: dict[str, Any] = data.get("recipes", {})
        self.items: dict[str, dict[str, Any]] = {}
        for category in data.get("categories", []):
            for item in category.get("items", []):
                self.items[item["id"]] = {**item, "category": category["id"]}

        errors = self.validate()
        if errors:
            raise MenuError("Ошибки в меню:\n- " + "\n- ".join(errors))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MENU) -> "Menu":
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # ---------- справочные методы ----------

    def item(self, item_id: str) -> dict[str, Any]:
        try:
            return self.items[item_id]
        except KeyError:
            raise MenuError(f"Нет позиции «{item_id}» в меню") from None

    def sizes_of(self, item_id: str) -> list[str]:
        return list(self.item(item_id).get("prices") or {})

    def variants_of(self, item_id: str) -> list[str]:
        return list(self.item(item_id).get("variants") or [])

    def slot_groups(self) -> dict[str, str]:
        """{заглушка в рецепте: группа модификаторов}, например {"milk": "milk"}."""
        return {g["slot"]: name for name, g in self.modifiers.items() if "slot" in g}

    def ingredient_name(self, ingredient: str) -> str:
        return self.ingredients.get(ingredient, {}).get("name", ingredient)

    def describe(self, line: OrderLine) -> str:
        """Человекочитаемое описание: «Латте L, Овсяное, Ванильный ×2»."""
        parts = [self.item(line.item)["name"]]
        if line.variant:
            parts[0] += f" {line.variant}"
        if line.size:
            parts[0] += f" {line.size}"
        for group, choice in line.modifiers.items():
            g = self.modifiers.get(group, {})
            options = g.get("options")
            if isinstance(options, dict):
                choices = choice if isinstance(choice, list) else [choice]
                parts += [options[c]["name"] for c in choices if c in options]
            elif "adds" in g and choice:
                parts.append(g["title"] + (f" ×{int(choice)}" if int(choice) > 1 else ""))
            elif choice:
                parts.append(str(choice))
        text = ", ".join(parts)
        return f"{text} ×{line.qty}" if line.qty > 1 else text

    # ---------- расчёт расхода ----------

    def normalize(self, line: OrderLine) -> OrderLine:
        """Подставляет размер/вариант, если выбора нет, и проверяет их."""
        sizes = self.sizes_of(line.item)
        variants = self.variants_of(line.item)
        size, variant = line.size, line.variant
        name = self.item(line.item)["name"]

        if sizes:
            if size is None and len(sizes) == 1:
                size = sizes[0]
            if size not in sizes:
                raise MenuError(f"{name}: нужно выбрать размер из {', '.join(sizes)}")
        elif size is not None:
            raise MenuError(f"{name}: у позиции нет размеров")

        if variants:
            if variant is None and len(variants) == 1:
                variant = variants[0]
            if variant not in variants:
                raise MenuError(f"{name}: нужно выбрать вариант из {', '.join(variants)}")
        elif variant is not None:
            raise MenuError(f"{name}: у позиции нет вариантов")

        if line.qty < 1:
            raise MenuError(f"{name}: количество должно быть больше нуля")
        if size == line.size and variant == line.variant:
            return line
        return line.with_(size=size, variant=variant)

    def requirements(self, line: OrderLine) -> dict[str, float]:
        """Сколько каких ингредиентов уйдёт на позицию (с учётом qty)."""
        line = self.normalize(line)
        item = self.item(line.item)
        recipe = self.recipes.get(line.item)
        if recipe is None:
            raise MenuError(f"Для «{item['name']}» нет рецепта")

        need: dict[str, float] = defaultdict(float)
        slots: dict[str, str] = {}

        def add(parts: dict[str, Any] | None, times: float = 1) -> None:
            for key, qty in (parts or {}).items():
                need[key] += qty * times

        add(recipe.get("base"))
        if line.size is not None:
            if line.size not in recipe.get("sizes", {}):
                raise MenuError(f"В рецепте «{item['name']}» нет размера {line.size}")
            add(recipe["sizes"][line.size])
        if line.variant is not None:
            for key, value in recipe.get("variants", {}).get(line.variant, {}).items():
                if isinstance(value, str):
                    slots[key] = value  # заглушка → конкретный ингредиент
                else:
                    need[key] += value

        allowed = item.get("modifiers", [])
        for group, choice in line.modifiers.items():
            if group not in allowed:
                raise MenuError(f"{item['name']}: модификатор «{group}» недоступен")
            g = self.modifiers[group]
            if "slot" in g:
                if choice not in g["options"]:
                    raise MenuError(f"{g['title']}: нет опции «{choice}»")
                slots[g["slot"]] = g["options"][choice]["ingredient"]
            elif "portion" in g:
                choices = choice if isinstance(choice, list) else [choice]
                if len(choices) > g.get("max", len(choices)):
                    raise MenuError(f"{g['title']}: не больше {g['max']}")
                for c in choices:
                    if c not in g["options"]:
                        raise MenuError(f"{g['title']}: нет опции «{c}»")
                    need[g["options"][c]["ingredient"]] += g["portion"]
            elif "adds" in g:
                add(g["adds"], int(choice))
            # остальные (сахар) ингредиенты не расходуют

        # заглушки без явного выбора → опция по умолчанию (обычное молоко)
        for slot, group in self.slot_groups().items():
            if slot not in slots:
                g = self.modifiers[group]
                slots[slot] = g["options"][g["default"]]["ingredient"]

        result: dict[str, float] = defaultdict(float)
        for key, qty in need.items():
            ingredient = slots.get(key, key)
            if ingredient not in self.ingredients:
                raise MenuError(f"В рецепте «{item['name']}» неизвестный ингредиент «{ingredient}»")
            result[ingredient] += qty * line.qty
        return dict(result)

    def price(self, line: OrderLine) -> int:
        """Цена позиции в рублях с модификаторами и количеством."""
        self.requirements(line)  # заодно проверяет размер, вариант и модификаторы
        line = self.normalize(line)
        item = self.item(line.item)
        if "prices" in item:
            base = item["prices"][line.size]
        elif "price_by_variant" in item:
            base = item["price_by_variant"][line.variant]
        else:
            base = item["price"]
        extras = 0
        for group, choice in line.modifiers.items():
            g = self.modifiers[group]
            options = g.get("options")
            if isinstance(options, dict):
                for c in choice if isinstance(choice, list) else [choice]:
                    extras += options[c].get("price", 0)
            elif "adds" in g:
                extras += g.get("price", 0) * int(choice)
        return (base + extras) * line.qty

    def cart_requirements(self, cart: list[OrderLine]) -> dict[str, float]:
        total: dict[str, float] = defaultdict(float)
        for line in cart:
            for ingredient, qty in self.requirements(line).items():
                total[ingredient] += qty
        return dict(total)

    def items_using(self, ingredient: str) -> list[str]:
        """Позиции, которые в каком-то виде расходуют ингредиент (для сообщений «закончилось X»)."""
        used_by = []
        for item_id in self.items:
            for line in self.all_variants(item_id):
                if ingredient in self.requirements(line):
                    used_by.append(item_id)
                    break
        return used_by

    def all_variants(self, item_id: str) -> list[OrderLine]:
        """Все сочетания размер × вариант × опция заглушки (молоко) для позиции."""
        item = self.item(item_id)
        lines = []
        slot_choices: list[dict[str, Any]] = [{}]
        for group in item.get("modifiers", []):
            if "slot" in self.modifiers.get(group, {}):
                slot_choices = [
                    {**mods, group: opt} for mods in slot_choices for opt in self.modifiers[group]["options"]
                ]
        for size in self.sizes_of(item_id) or [None]:
            for variant in self.variants_of(item_id) or [None]:
                for mods in slot_choices:
                    lines.append(OrderLine(item_id, size, variant, dict(mods)))
        return lines

    # ---------- проверка файла ----------

    def validate(self) -> list[str]:
        errors: list[str] = []
        for name, g in self.modifiers.items():
            options = g.get("options")
            if isinstance(options, dict):
                for opt_id, opt in options.items():
                    ing = opt.get("ingredient")
                    if ing is not None and ing not in self.ingredients:
                        errors.append(f"modifiers.{name}.{opt_id}: неизвестный ингредиент «{ing}»")
                    if ("slot" in g or "portion" in g) and ing is None:
                        errors.append(f"modifiers.{name}.{opt_id}: не указан ingredient")
            if "slot" in g and g.get("default") not in (options or {}):
                errors.append(f"modifiers.{name}: default должен быть одной из опций")
            for ing in g.get("adds", {}):
                if ing not in self.ingredients:
                    errors.append(f"modifiers.{name}.adds: неизвестный ингредиент «{ing}»")

        for recipe_id in self.recipes:
            if recipe_id not in self.items:
                errors.append(f"recipes.{recipe_id}: такой позиции нет в меню")

        for item_id, item in self.items.items():
            if item_id not in self.recipes:
                errors.append(f"{item_id}: нет рецепта")
                continue
            for group in item.get("modifiers", []):
                if group not in self.modifiers:
                    errors.append(f"{item_id}: неизвестный модификатор «{group}»")
            for line in self.all_variants(item_id):
                try:
                    self.requirements(line)
                except MenuError as e:
                    errors.append(f"{item_id}: {e}")
                    break
        return errors
