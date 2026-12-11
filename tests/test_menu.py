import copy

import pytest

from cafe.menu import Menu, MenuError, OrderLine


@pytest.fixture(scope="module")
def menu():
    return Menu.load()


def test_menu_yaml_is_valid(menu):
    # Menu.load уже вызвал validate(): у каждой позиции есть рецепт, все ингредиенты описаны
    assert menu.validate() == []
    assert len(menu.items) == len(menu.recipes)


def test_default_milk_is_cow(menu):
    assert menu.requirements(OrderLine("latte", "L")) == {"coffee_beans": 18, "milk_cow": 380, "cup_L": 1}


def test_milk_modifier_replaces_slot(menu):
    need = menu.requirements(OrderLine("latte", "S", modifiers={"milk": "oat"}))
    assert need["milk_oat"] == 180
    assert "milk_cow" not in need


def test_syrups_extra_shot_and_qty(menu):
    line = OrderLine("cappuccino", "M", modifiers={"syrup": ["vanilla", "caramel"], "extra_shot": 1}, qty=2)
    need = menu.requirements(line)
    assert need["syrup_vanilla"] == 30
    assert need["syrup_caramel"] == 30
    assert need["coffee_beans"] == (18 + 9) * 2
    assert need["cup_M"] == 2


def test_variants(menu):
    assert menu.requirements(OrderLine("croissant", variant="Миндальный")) == {"croissant_almond": 1}
    need = menu.requirements(OrderLine("lemonade", "L", "Ягодный"))
    assert need["lemonade_berry"] == 80
    assert menu.requirements(OrderLine("tea", "M", "Зелёный"))["tea_green"] == 4


def test_single_size_is_filled_in(menu):
    assert menu.requirements(OrderLine("flat_white"))["cup_M"] == 1


@pytest.mark.parametrize("line, message", [
    (OrderLine("borsch"), "Нет позиции"),
    (OrderLine("latte"), "размер"),
    (OrderLine("latte", "XL"), "размер"),
    (OrderLine("medovik", "L"), "нет размеров"),
    (OrderLine("croissant"), "вариант"),
    (OrderLine("espresso", "single", modifiers={"milk": "oat"}), "недоступен"),
    (OrderLine("latte", "M", modifiers={"syrup": ["vanilla", "caramel", "hazelnut"]}), "не больше"),
    (OrderLine("latte", "M", modifiers={"milk": "goat"}), "нет опции"),
])
def test_bad_lines(menu, line, message):
    with pytest.raises(MenuError, match=message):
        menu.requirements(line)


def test_validation_catches_broken_menu(menu):
    data = copy.deepcopy(menu.data)
    del data["recipes"]["latte"]
    data["recipes"]["cappuccino"]["sizes"]["M"]["unicorn_milk"] = 10
    with pytest.raises(MenuError) as e:
        Menu(data)
    assert "latte: нет рецепта" in str(e.value)
    assert "unicorn_milk" in str(e.value)


def test_describe(menu):
    line = OrderLine("latte", "L", modifiers={"milk": "oat", "syrup": ["vanilla"]}, qty=2)
    assert menu.describe(line) == "Латте L, Овсяное, Ванильный ×2"


def test_items_using(menu):
    assert set(menu.items_using("milk_oat")) >= {"latte", "cappuccino", "cocoa"}
    assert "americano" not in menu.items_using("milk_oat")
    assert menu.items_using("medovik") == ["medovik"]
