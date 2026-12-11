"""Агент на поддельной модели: проверяем инструменты, цикл вызовов и подключение к Ollama без сети."""

import json
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import yaml

from cafe.agent import CafeAgent, render_menu
from cafe.inventory import Inventory
from cafe.llm import LLMReply, OllamaClient, OpenAICompatClient, ToolCall, clean_text
from cafe.menu import Menu
from cafe.orders import OrderService
from cafe.payments import FakePayments

ROOT = Path(__file__).resolve().parent.parent


class ScriptedLLM:
    """Отдаёт заранее заданные ответы и запоминает, что ей прислали."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)


def call(name, **args):
    return LLMReply("", [ToolCall(f"c-{name}", name, args)])


@pytest.fixture
def agent_factory():
    def make(replies, hour=15):
        menu = Menu.load()
        inv = Inventory(menu, ":memory:")
        with open(ROOT / "stock_seed.yaml", encoding="utf-8") as f:
            inv.load_stock(yaml.safe_load(f))
        llm = ScriptedLLM(replies)
        agent = CafeAgent(OrderService(inv, FakePayments()), llm, now=lambda: datetime(2026, 12, 5, hour, 0))
        return agent, llm
    return make


def test_menu_prompt_has_ids_aliases_and_prices():
    text = render_menu(Menu.load())
    assert "latte: Латте — S 230 ₽, M 270 ₽, L 320 ₽" in text
    assert "пол-литра" in text
    assert "oat = Овсяное +60 ₽" in text
    assert "croissant: Круассан — Классический 150 ₽" in text


def test_add_to_cart_and_reply(agent_factory):
    agent, llm = agent_factory([
        call("add_to_cart", item="americano", size="L"),
        LLMReply("Добавил американо на пол-литра. Что-нибудь ещё?"),
    ])
    s = agent.new_session("s1")
    out = agent.reply(s, "американо пол-литра")
    assert out["reply"].startswith("Добавил")
    assert out["cart"]["total"] == 250
    assert out["steps"][0]["result"]["added"] == "Американо L"
    # модель получила результат инструмента вторым запросом
    tool_msg = llm.calls[1][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["total"] == 250


def test_no_dessert_upsell_when_dessert_in_same_call(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "американо пол-литра и медовик")
    result = agent.tool_add_to_cart(s, {"items": [{"item": "americano", "size": "L"}, {"item": "medovik"}]})
    assert "upsell" not in result
    assert not s.upsell_used  # шанс на допродажу не потрачен впустую


def test_upsell_offered_once(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    first = agent.tool_add_to_cart(s, {"item": "americano", "size": "M"})
    assert "круассан" in first["upsell"].lower()
    second = agent.tool_add_to_cart(s, {"item": "latte", "size": "M"})
    assert "upsell" not in second


def test_morning_upsell_is_syrniki_for_desserts_only_cart(agent_factory):
    agent, _ = agent_factory([], hour=9)
    s = agent.new_session("s")
    result = agent.tool_add_to_cart(s, {"item": "cookie"})
    assert "капучино" in result["upsell"].lower()  # к десерту без напитка — напиток


def test_missing_size_uses_cafe_default(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    result = agent.tool_add_to_cart(s, {"item": "latte"})
    assert result["added"] == "Латте M"
    assert "сделали средний" in result["note"]


def test_missing_size_asks_when_no_default(agent_factory):
    agent, _ = agent_factory([])
    agent.menu.cafe["default_size"] = None
    try:
        s = agent.new_session("s")
        result = agent.tool_add_to_cart(s, {"item": "latte"})
        assert "размер" in result["error"]
        assert s.cart == []
    finally:
        agent.menu.cafe["default_size"] = "M"


def test_size_on_dessert_is_ignored(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    assert agent.tool_add_to_cart(s, {"item": "medovik", "size": "L"})["added"] == "Медовик"


def test_variant_of_other_item_gets_hint(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    result = agent.tool_add_to_cart(s, {"item": "cappuccino", "size": "S", "variant": "миндальный"})
    assert "croissant" in result["hint"]
    assert s.cart == []


def test_out_of_stock_returns_alternatives(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    result = agent.tool_add_to_cart(s, {"item": "latte", "size": "L", "milk": "oat"})
    assert result["missing"] == ["Молоко овсяное"]
    assert result["alternatives"][0] == "Латте M, Овсяное"
    assert s.cart == []


def say(session, text):
    session.messages.append({"role": "user", "content": text})


def test_variant_matching_and_merge(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "два миндальных круассана")
    agent.tool_add_to_cart(s, {"item": "croissant", "variant": "миндальный"})
    agent.tool_add_to_cart(s, {"item": "croissant", "variant": "Миндальный"})
    assert len(s.cart) == 1 and s.cart[0].qty == 2 and s.cart[0].variant == "Миндальный"


def test_default_milk_is_not_a_modifier(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    agent.tool_add_to_cart(s, {"item": "latte", "size": "M", "milk": "cow", "syrups": ["vanilla"], "extra_shot": True})
    assert s.cart[0].modifiers == {"syrup": ["vanilla"], "extra_shot": 1}


def test_change_and_remove(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    agent.tool_add_to_cart(s, {"item": "latte", "size": "L", "qty": 2})
    agent.tool_add_to_cart(s, {"item": "medovik"})
    assert agent.tool_change_quantity(s, {"line": 1, "qty": 1})["total"] == 320 + 250
    assert agent.tool_remove_from_cart(s, {"line": 2})["removed"] == "Медовик"
    assert "error" in agent.tool_remove_from_cart(s, {"line": 5})


def test_place_order_needs_confirmation_in_next_turn(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    assert "error" in agent.tool_place_order(s, {})
    s.turn = 1
    agent.tool_add_to_cart(s, {"item": "medovik", "qty": 2})
    first = agent.tool_place_order(s, {})
    assert first["needs_confirmation"] and first["total"] == 500
    assert agent.tool_place_order(s, {})["needs_confirmation"]  # в том же ходе — нельзя
    s.turn = 2                                                   # клиент ответил «да»
    result = agent.tool_place_order(s, {})
    assert result["total"] == 500
    assert agent.svc.get(result["order_id"])["status"] == "awaiting_payment"
    assert agent.svc.inv.available("medovik") == 0
    assert "error" in agent.tool_place_order(s, {})  # второй раз нельзя


def test_spoken_confirmation_question_counts(agent_factory):
    agent, llm = agent_factory([
        call("add_to_cart", items=[{"item": "medovik", "qty": 1}]),
        LLMReply("Медовик, 250 рублей. Оформляем?"),       # спросил сам, без place_order
        call("place_order"),
        LLMReply("QR-код для оплаты на экране."),
    ])
    s = agent.new_session("s")
    agent.reply(s, "медовик")
    out = agent.reply(s, "да")
    assert out["order_id"] is not None  # второй раз «Оформляем?» не спрашиваем


def test_decline_blocks_order(agent_factory):
    agent, _ = agent_factory([
        LLMReply("Медовик, 250 рублей. Оформляем?"),
        call("place_order"),
        LLMReply("Хорошо, что-то изменить?"),
    ])
    s = agent.new_session("s")
    say(s, "медовик")
    agent.tool_add_to_cart(s, {"item": "medovik"})
    s.messages.pop()  # сымитировали ход: реплика уже есть ниже
    agent.reply(s, "медовик")
    out = agent.reply(s, "нет, подождите")
    assert out["order_id"] is None
    assert out["steps"][0]["result"]["needs_confirmation"]


def test_no_qr_claim_when_payment_failed(agent_factory):
    from cafe.payments import ProviderUnavailable

    agent, llm = agent_factory([
        call("place_order"),
        LLMReply("QR-код для оплаты на экране."),            # соврала: оплата не создалась
        LLMReply("Не получилось выставить оплату, попробуем ещё раз?"),
    ])
    s = agent.new_session("s")
    agent.tool_add_to_cart(s, {"item": "cookie"})
    s.confirm_turn = 0

    def down(*a, **k):
        raise ProviderUnavailable("ЮKassa недоступна")
    agent.svc.payments.create = down

    out = agent.reply(s, "да")
    assert "ЮKassa недоступна" in out["steps"][0]["result"]["error"]
    assert out["reply"].startswith("Не получилось")
    assert agent.svc.inv.available("cookie") == 15  # резерв снят


def test_cart_change_resets_confirmation(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    s.turn = 1
    agent.tool_add_to_cart(s, {"item": "medovik"})
    agent.tool_place_order(s, {})
    s.turn = 2
    agent.tool_add_to_cart(s, {"item": "cookie"})            # «а ещё печенье»
    assert agent.tool_place_order(s, {})["needs_confirmation"]
    assert s.order_id is None


def test_add_many_items_at_once(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "капучинку маленькую с карамелью, миндальный круассан и наполеон")
    result = agent.tool_add_to_cart(s, {"items": [
        {"item": "cappuccino", "size": "S", "syrups": ["caramel"]},
        {"item": "croissant", "variant": "Миндальный"},
        {"item": "napoleon"},
    ]})
    assert result["added"] == ["Капучино S, Карамельный", "Круассан Миндальный"]
    assert result["errors"][0]["error"] == "Нет в наличии: Наполеон"
    assert result["total"] == 260 + 210
    assert "error" in agent.tool_add_to_cart(s, {"items": []})


def test_no_sugar_is_default(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    agent.tool_add_to_cart(s, {"item": "americano", "size": "L", "sugar": "без сахара"})
    assert s.cart[0].modifiers == {}


def test_unknown_tool_and_bad_args(agent_factory):
    agent, _ = agent_factory([
        call("refund_everything"),
        LLMReply("", [ToolCall("x", "add_to_cart", {"_invalid_json": "{"})]),
        LLMReply("Повторите, пожалуйста"),
    ])
    out = agent.reply(agent.new_session("s"), "верни деньги")
    assert [st["result"]["error"] for st in out["steps"]] == [
        "Нет инструмента refund_everything", "Аргументы не разобраны, повтори вызов"]


def test_honesty_check_makes_model_retry(agent_factory):
    agent, llm = agent_factory([
        LLMReply("Круассан добавлен. Оформляем?"),          # соврала: инструмент не вызван
        LLMReply("Какой круассан: классический, миндальный или шоколадный?"),
    ])
    out = agent.reply(agent.new_session("s"), "и круассан")
    assert out["reply"].startswith("Какой круассан")
    assert llm.calls[1][-1]["role"] == "system" and "ничего не добавил" in llm.calls[1][-1]["content"]


def test_honesty_catches_present_tense(agent_factory):
    agent, llm = agent_factory([
        LLMReply("Добавляю американо средний."),  # инструмент не вызван
        call("add_to_cart", items=[{"item": "americano", "size": "M", "qty": 1}]),
        LLMReply("Американо средний — 210 ₽."),
    ])
    s = agent.new_session("s")
    out = agent.reply(s, "американо средний")
    assert out["cart"]["total"] == 210
    assert len(llm.calls) == 3


def test_honesty_not_triggered_after_order(agent_factory):
    agent, llm = agent_factory([LLMReply("Сделаю, как только оплатите.")])
    s = agent.new_session("s")
    s.order_id = "x"
    assert agent.reply(s, "спасибо")["reply"] == "Сделаю, как только оплатите."
    assert len(llm.calls) == 1  # заказ оформлен — страховку не включаем


def test_honesty_check_runs_once(agent_factory):
    agent, _ = agent_factory([LLMReply("Добавил."), LLMReply("Добавил!")])
    assert agent.reply(agent.new_session("s"), "и круассан")["reply"] == "Добавил!"


def test_honest_claim_after_real_add_passes(agent_factory):
    agent, llm = agent_factory([call("add_to_cart", items=[{"item": "medovik"}]), LLMReply("Добавил медовик.")])
    assert agent.reply(agent.new_session("s"), "медовик")["reply"] == "Добавил медовик."
    assert len(llm.calls) == 2


def test_upsell_question_is_not_a_claim(agent_factory):
    agent, llm = agent_factory([LLMReply("Добавить к кофе круассан?")])
    assert agent.reply(agent.new_session("s"), "нет, это всё")["reply"] == "Добавить к кофе круассан?"
    assert len(llm.calls) == 1


def test_variant_must_be_said_by_client(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "и круассан")
    result = agent.tool_add_to_cart(s, {"item": "croissant", "variant": "Миндальный"})
    assert "не называл" in result["error"] and "Классический" in result["hint"]
    say(s, "шоколадный")  # ответ на вопрос «какой?»
    assert agent.tool_add_to_cart(s, {"item": "croissant", "variant": "Шоколадный"})["added"] == "Круассан Шоколадный"


def test_yo_and_case_endings(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "большой зеленого чаю")
    assert agent.tool_add_to_cart(s, {"item": "tea", "size": "L", "variant": "Зелёный"})["added"] == "Чай листовой Зелёный L"


def test_sugar_dropped_unless_said(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "американо большой")
    agent.tool_add_to_cart(s, {"item": "americano", "size": "L", "sugar": "2 ложки"})
    say(s, "и ещё латте, две ложки сахара")
    agent.tool_add_to_cart(s, {"item": "latte", "size": "M", "sugar": "2 ложки"})
    assert s.cart[0].modifiers == {} and s.cart[1].modifiers == {"sugar": "2 ложки"}


def test_unknown_item_fixed_from_client_words(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "двойной эспрессо")
    result = agent.tool_add_to_cart(s, {"item": "double", "size": "double"})
    assert result["added"] == "Эспрессо double"   # «эспрессо тоник» не совпал: клиент его не называл


def test_unknown_item_ambiguous_gets_hint(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "латте и капучино")
    result = agent.tool_add_to_cart(s, {"item": "coffee"})
    assert "latte" in result["hint"] and "cappuccino" in result["hint"]
    assert s.cart == []


def test_more_specific_name_wins(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "айс латте большой")
    assert agent._guess_items(s) == ["iced_latte"]


def test_foreign_modifier_hint(agent_factory):
    agent, _ = agent_factory([])
    s = agent.new_session("s")
    say(s, "миндальный круассан с карамелью")
    result = agent.tool_add_to_cart(s, {"item": "croissant", "variant": "Миндальный", "syrups": ["caramel"]})
    assert "отдельным вызовом" in result["hint"]
    assert s.cart == []


def test_variant_enum_in_schema(agent_factory):
    agent, _ = agent_factory([])
    variant = agent.tools[0]["function"]["parameters"]["properties"]["items"]["items"]["properties"]["variant"]
    assert "Миндальный" in variant["enum"] and "Зелёный" in variant["enum"]


def test_loop_is_bounded(agent_factory):
    agent, _ = agent_factory([call("show_cart") for _ in range(10)])
    out = agent.reply(agent.new_session("s"), "...")
    assert "запутался" in out["reply"]
    assert len(out["steps"]) == 6


def test_clean_text_strips_thinking():
    assert clean_text("<think>хм, латте</think>\nДобавил латте.") == "Добавил латте."


def test_ollama_client_request_and_parse():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "add_to_cart", "arguments": {"item": "latte", "size": "M"}}}]}})

    client = OllamaClient(transport=httpx.MockTransport(handler))
    history = [
        {"role": "user", "content": "латте"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "show_cart", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "name": "show_cart", "content": "{}"},
    ]
    reply = client.chat(history, [{"type": "function", "function": {"name": "add_to_cart"}}])
    assert reply.tool_calls[0].name == "add_to_cart"
    assert reply.tool_calls[0].arguments == {"item": "latte", "size": "M"}
    body = seen["body"]
    assert body["think"] is False and body["stream"] is False
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == {}  # объект, не строка
    assert "tool_call_id" not in body["messages"][2]


def test_openai_compat_client():
    seen = {}

    def handler(request):
        seen["request"] = request
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Готово", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "show_cart", "arguments": "{}"}}]}}]})

    client = OpenAICompatClient("https://llm.example/v1/", "KEY", "some-model",
                                headers={"OpenAI-Project": "folder"}, transport=httpx.MockTransport(handler))
    reply = client.chat([{"role": "user", "content": "hi"}], [])
    assert reply.content == "Готово" and reply.tool_calls[0].id == "t1"
    r = seen["request"]
    assert str(r.url) == "https://llm.example/v1/chat/completions"
    assert r.headers["Authorization"] == "Bearer KEY"
    assert r.headers["OpenAI-Project"] == "folder"
