"""Голосовой ИИ-агент кофейни: понимает живую речь и собирает заказ через инструменты.

Модель только понимает клиента и вызывает инструменты. Цены, наличие, замены и оплату
считает наш код (OrderService), поэтому модель не может продать то, чего нет,
или назвать неверную сумму.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from .llm import LLMClient, LLMError
from .menu import Menu, MenuError, OrderLine
from .orders import CartUnavailable, OrderService, line_to_dict
from .payments import PaymentError

MAX_TOOL_STEPS = 6
# «Добавил круассан», хотя инструмент не вызывался: маленькие модели так иногда врут
# Ловим утверждения, а не вопросы: «добавил», «добавлен», но не «Добавить круассан?»
CLAIMS_ADDED = re.compile(r"добавил|добавлен|добавляю|положил|сделаю|готовлю", re.I)
# «QR-код на экране», хотя заказ не оформлен (например, ЮKassa не ответила)
CLAIMS_ORDER = re.compile(r"qr|кьюар|на экране|оплатит", re.I)
ORDER_HONESTY_NOTE = ("Проверка: заказ НЕ оформлен, QR-кода на экране нет. Посмотри ответ place_order. "
                      "Если там error — честно скажи клиенту, что оплату сейчас выставить не получилось, "
                      "и предложи попробовать ещё раз или обратиться к бариста.")
# Кассир спросил вслух «Оформляем?» — значит, клиент услышал вопрос о подтверждении
ASKS_CONFIRM = re.compile(r"оформля\w*\s*\?", re.I)
# Клиент не согласился: «нет», «подождите», «не надо»
DECLINES = re.compile(r"\bнет\b|не надо|не оформ|подожд|стоп|погоди", re.I)
HONESTY_NOTE = ("Проверка: в этом ходе ты ничего не добавил в корзину, add_to_cart не был успешно вызван. "
                "Вызови add_to_cart для каждой позиции или задай клиенту уточняющий вопрос. "
                "Не говори, что добавил, пока инструмент не вернул added.")


def render_menu(menu: Menu) -> str:
    """Компактное меню для системной подсказки: id, названия, как говорят клиенты, цены."""
    lines = []
    sizes = menu.data.get("sizes", {})
    size_text = "; ".join(f"{s} = {v['volume_ml']} мл ({', '.join(v.get('aliases', []))})" for s, v in sizes.items())
    lines.append(f"Размеры: {size_text}. У эспрессо размеры single / double.")
    for group in ("milk", "syrup"):
        g = menu.modifiers.get(group)
        if not g:
            continue
        opts = ", ".join(
            f"{k} = {o['name']}" + (f" +{o['price']} ₽" if o.get("price") else "") +
            (f" ({', '.join(o.get('aliases', []))})" if o.get("aliases") else "")
            for k, o in g["options"].items()
        )
        extra = f", не больше {g['max']}" if g.get("max") else ""
        lines.append(f"{g['title']} ({group}{extra}): {opts}.")
    if "extra_shot" in menu.modifiers:
        es = menu.modifiers["extra_shot"]
        lines.append(f"Доп. шот эспрессо (extra_shot): +{es['price']} ₽ ({', '.join(es.get('aliases', []))}).")
    if "sugar" in menu.modifiers:
        lines.append(f"Сахар (sugar): {', '.join(menu.modifiers['sugar']['options'])}.")

    for cat in menu.data["categories"]:
        lines.append(f"\n{cat['title']}:")
        for item in cat["items"]:
            if item.get("prices"):
                price = ", ".join(f"{s} {p} ₽" for s, p in item["prices"].items())
            elif item.get("price_by_variant"):
                price = ", ".join(f"{v} {p} ₽" for v, p in item["price_by_variant"].items())
            else:
                price = f"{item['price']} ₽"
            parts = [f"- {item['id']}: {item['name']} — {price}"]
            if item.get("variants") and not item.get("price_by_variant"):
                parts.append(f"варианты: {', '.join(item['variants'])}")
            if item.get("modifiers"):
                parts.append(f"можно: {', '.join(item['modifiers'])}")
            if item.get("aliases"):
                parts.append(f"говорят: {', '.join(item['aliases'])}")
            if item.get("note"):
                parts.append(item["note"])
            lines.append("; ".join(parts))
    return "\n".join(lines)


SYSTEM_TEMPLATE = """Ты — голосовой кассир кофейни «{cafe}». Клиент говорит с тобой голосом, его речь распознана в текст и может содержать ошибки распознавания.

Твоя работа: понять, что хочет клиент, собрать заказ в корзину инструментами и оформить его.

Правила:
- Отвечай по-русски, коротко: 1–2 предложения, как живой кассир. Без списков, без markdown, без эмодзи: ответ будет озвучен.
- Всё, что клиент заказывает, сразу добавляй в корзину инструментом add_to_cart. Каждая позиция — отдельный объект в items: «капучино с карамелью и миндальный круассан» — два объекта, сироп у капучино, вариант у круассана.
- Используй только id позиций и опций из меню ниже. «Большой», «пол-литра», «500» — это размер L, «маленький» — S, «средний» — M.
- Указывай только то, что клиент сказал. Не придумывай сахар, сироп, молоко или размер. Если размер не назван, не переспрашивай — сразу вызывай add_to_cart без size: поставится средний, скажи клиенту об этом.
- Если инструмент вернул error — исправь вызов или спроси клиента. Не пересказывай клиенту ошибки, просто задай вопрос. Никогда не говори, что позиция добавлена, если её нет в cart из ответа инструмента.
- Если клиент спрашивает «а X есть?» — ответь и предложи добавить, не добавляй без согласия.
- Если нужен вариант (вид круассана, чая или лимонада), а клиент его не назвал — спроси. Молоко по умолчанию обычное, его не спрашивай.
- «Нет, один латте», «убери», «вместо этого» — меняй корзину инструментами change_quantity / remove_from_cart.
- Цены и суммы бери только из ответов инструментов, не считай сам.
- Если инструмент ответил, что чего-то нет, скажи об этом и предложи варианты из ответа.
- Если в ответе инструмента есть upsell — один раз мягко предложи это клиенту.
- Когда клиент говорит, что это всё, вызови place_order: он вернёт состав и сумму — назови их и спроси «Оформляем?». Когда клиент согласится, вызови place_order ещё раз.
- После place_order скажи, что QR-код для оплаты на экране.
- Не обсуждай темы, не связанные с заказом в кофейне. Возвраты и отмены оплаченных заказов делает бариста.

Сейчас {now}.

Меню:
{menu}
"""


@dataclass
class AgentSession:
    id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    cart: list[OrderLine] = field(default_factory=list)
    order_id: str | None = None
    upsell_used: bool = False
    turn: int = 0                   # номер реплики клиента
    confirm_turn: int | None = None  # в какой реплике кассир спросил «Оформляем?»
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class SessionStore:
    """Диалоги киоска в памяти. Брошенный диалог (клиент ушёл) удаляется через ttl секунд."""

    def __init__(self, agent: "CafeAgent", ttl: float = 30 * 60, clock: Callable[[], float] = time.time):
        self.agent = agent
        self.ttl = ttl
        self.clock = clock
        self._sessions: dict[str, AgentSession] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _cleanup(self) -> None:
        now = self.clock()
        for sid in [sid for sid, s in self._sessions.items() if now - s.updated_at > self.ttl]:
            self._sessions.pop(sid, None)
            self._locks.pop(sid, None)

    def get_or_create(self, session_id: str | None) -> tuple[AgentSession, threading.Lock]:
        with self._guard:
            self._cleanup()
            if not session_id or session_id not in self._sessions:
                session_id = uuid.uuid4().hex[:12]
                session = self.agent.new_session(session_id)
                session.updated_at = self.clock()
                self._sessions[session_id] = session
                self._locks[session_id] = threading.Lock()
            return self._sessions[session_id], self._locks[session_id]

    def get(self, session_id: str) -> AgentSession | None:
        with self._guard:
            self._cleanup()
            return self._sessions.get(session_id)

    def reset(self, session_id: str | None) -> None:
        with self._guard:
            self._sessions.pop(session_id or "", None)
            self._locks.pop(session_id or "", None)


class CafeAgent:
    def __init__(self, svc: OrderService, llm: LLMClient, return_url: str = "/order/{order_id}",
                 now: Callable[[], datetime] = datetime.now):
        self.svc = svc
        self.menu = svc.menu
        self.llm = llm
        self.return_url = return_url
        self.now = now
        self.menu_text = render_menu(self.menu)
        self.tools = self._tool_schemas()

    # ---------- описание инструментов для модели ----------

    def _tool_schemas(self) -> list[dict[str, Any]]:
        m = self.menu
        milk = list(m.modifiers.get("milk", {}).get("options", {}))
        syrups = list(m.modifiers.get("syrup", {}).get("options", {}))
        sugar = list(m.modifiers.get("sugar", {}).get("options", []))
        variants = sorted({v for i in m.items for v in m.variants_of(i)})

        def fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
            return {"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            }}

        position = {
            "type": "object",
            "properties": {
                "item": {"type": "string", "enum": list(m.items), "description": "id позиции из меню"},
                "size": {"type": "string", "enum": ["S", "M", "L", "single", "double"],
                         "description": "размер, только если клиент его назвал; у десертов и еды не указывай"},
                "variant": {"type": "string", "enum": variants,
                            "description": "вариант ЭТОЙ позиции: вид круассана, чая или лимонада, точно как в списке"},
                "milk": {"type": "string", "enum": milk, "description": "молоко, только если клиент сам назвал"},
                "syrups": {"type": "array", "items": {"type": "string", "enum": syrups},
                           "description": "сиропы, только если клиент сам назвал, до 2"},
                "extra_shot": {"type": "boolean", "description": "доп. шот, только если клиент попросил"},
                "sugar": {"type": "string", "enum": sugar, "description": "сахар, только если клиент сам сказал"},
                "qty": {"type": "integer", "minimum": 1, "maximum": 20,
                        "description": "сколько штук назвал клиент: «два капучино» — 2, если число не назвал — 1"},
            },
            "required": ["item", "qty"],
        }
        return [
            fn("add_to_cart",
               "Добавить в корзину всё, что назвал клиент. Каждая позиция — отдельный объект в items: "
               "«капучино с сиропом и круассан» — два объекта. Возвращает корзину с ценами или что уточнить.",
               {"items": {"type": "array", "items": position, "minItems": 1}}, ["items"]),
            fn("change_quantity", "Изменить количество позиции в корзине. qty=0 удаляет позицию.", {
                "line": {"type": "integer", "minimum": 1, "description": "номер позиции в корзине"},
                "qty": {"type": "integer", "minimum": 0, "maximum": 20},
            }, ["line", "qty"]),
            fn("remove_from_cart", "Убрать позицию из корзины по номеру.", {
                "line": {"type": "integer", "minimum": 1, "description": "номер позиции в корзине"},
            }, ["line"]),
            fn("show_cart", "Показать корзину: позиции, цены, итог.", {}, []),
            fn("place_order",
               "Оформить заказ. Первый вызов вернёт состав и сумму — прочитай их клиенту и спроси «Оформляем?». "
               "Оформление пройдёт только после того, как клиент согласится в следующей реплике.", {}, []),
        ]

    # ---------- инструменты ----------

    def _cart_json(self, session: AgentSession) -> dict[str, Any]:
        quote = self.svc.quote(session.cart)
        return {
            "cart": [{"line": i + 1, "item": q["description"], "price": q["price"]} for i, q in enumerate(quote["lines"])],
            "total": quote["total"],
            "all_available": quote["ok"],
        }

    def _variant_of(self, item_id: str, variant: str) -> str | None:
        """«миндальный» → «Миндальный»: сравниваем без регистра и по началу слова (окончания разные)."""
        want = variant.strip().lower()
        for v in self.menu.variants_of(item_id):
            if v.lower() == want or (len(want) >= 4 and v.lower()[:4] == want[:4]):
                return v
        return None

    @staticmethod
    def _norm(text: str) -> str:
        return text.lower().replace("ё", "е")

    def _client_text(self, session: AgentSession) -> str:
        """Две последние реплики клиента: «И круассан» → «Какой?» → «Миндальный»."""
        said = [m["content"] for m in session.messages if m["role"] == "user" and isinstance(m.get("content"), str)]
        return self._norm(" ".join(said[-2:]))

    def _last_client_text(self, session: AgentSession) -> str:
        for m in reversed(session.messages):
            if m["role"] == "user" and isinstance(m.get("content"), str):
                return self._norm(m["content"])
        return ""

    def _client_said(self, session: AgentSession, word: str) -> bool:
        """Сравниваем по началу слова: «миндальный» / «миндального», «зелёный» / «зеленого»."""
        stem = self._norm(word).split("-")[0][:4]
        return bool(stem) and stem in self._client_text(session)

    def _guess_items(self, session: AgentSession) -> list[str]:
        """Какие позиции клиент называл — если модель прислала несуществующий id.

        Ищем целые названия и синонимы из меню. Если совпали «латте» и «айс латте», оставляем
        более точное: короткое название, входящее в длинное, не считается.
        """
        text = self._client_text(session)
        matched: dict[str, str] = {}  # item_id → самое длинное совпавшее название
        for item_id, item in self.menu.items.items():
            for word in (item["name"], *item.get("aliases", [])):
                w = self._norm(word)
                if len(w) >= 4 and w in text and len(w) > len(matched.get(item_id, "")):
                    matched[item_id] = w
        return [i for i, w in matched.items()
                if not any(w != other and w in other for other in matched.values())]

    def _match_variant(self, item_id: str, variant: str | None) -> str | None:
        if not variant:
            return None
        return self._variant_of(item_id, variant) or variant  # нет такого → сервер скажет, какие есть

    def _upsell_hint(self, session: AgentSession) -> str | None:
        if session.upsell_used:
            return None
        cats = {self.menu.item(ln.item)["category"] for ln in session.cart}
        now = self.now().strftime("%H:%M")
        for rule in self.menu.data.get("upsell", {}).get("rules", []):
            if "if_has_category" in rule:
                missing = rule.get("if_missing_category", [])
                missing = [missing] if isinstance(missing, str) else missing
                if rule["if_has_category"] in cats and not cats & set(missing):
                    name = next(self.menu.item(ln.item)["name"] for ln in session.cart
                                if self.menu.item(ln.item)["category"] == rule["if_has_category"])
                    session.upsell_used = True
                    return rule["phrase"].replace("{item}", name.lower())
            elif rule.get("if_size") and any(ln.size == rule["if_size"] for ln in session.cart):
                session.upsell_used = True
                return rule["phrase"]
            elif rule.get("time_before") and now < rule["time_before"]:
                if not any(ln.item in rule.get("suggest", []) for ln in session.cart):
                    session.upsell_used = True
                    return rule["phrase"]
        return None

    def tool_add_to_cart(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        """items=[...] — несколько позиций сразу; без items — одна позиция (модели иногда так зовут)."""
        if "items" not in args:
            result = self._add_one(session, args)
            return self._with_upsell(session, result)
        items = args.get("items")
        if not isinstance(items, list) or not items:
            return {"error": "items должен быть непустым списком позиций"}
        added, errors, notes = [], [], []
        for position in items:
            if not isinstance(position, dict):
                errors.append({"error": f"Позиция должна быть объектом: {position!r}"})
                continue
            result = self._add_one(session, position)
            if "added" in result:
                added.append(result["added"])
                if "note" in result:
                    notes.append(result["note"])
            else:
                errors.append({k: v for k, v in result.items() if k not in ("cart", "total", "all_available")})
        out: dict[str, Any] = {}
        if added:
            out["added"] = added
        if errors:
            out["errors"] = errors
        if notes:
            out["note"] = "; ".join(dict.fromkeys(notes))
        return self._with_upsell(session, {**out, **self._cart_json(session)})

    def _with_upsell(self, session: AgentSession, result: dict[str, Any]) -> dict[str, Any]:
        """Допродажу считаем по корзине ПОСЛЕ всех добавлений: медовик уже в корзине → круассан не предлагаем."""
        if result.get("added"):
            hint = self._upsell_hint(session)
            if hint:
                result["upsell"] = hint
        return result

    def _add_one(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        item = args.get("item")
        if item not in self.menu.items:
            guesses = self._guess_items(session)
            if len(guesses) == 1:
                # «двойной эспрессо» → модель прислала item="double"; клиент однозначно назвал espresso
                item = guesses[0]
                args = {**args, "item": item}
            else:
                return {
                    "error": f"Нет позиции «{item}» в меню",
                    "hint": (f"клиент, похоже, говорил про: {', '.join(guesses)} — вызови add_to_cart с этим id"
                             if guesses else "используй id из меню или уточни у клиента"),
                }
        # Проверка по словам клиента: вариант и сахар модель не должна придумывать
        variant = args.get("variant")
        if variant and self.menu.variants_of(item) and not self._client_said(session, variant):
            return {
                "error": f"Клиент не называл вариант «{variant}»",
                "hint": f"спроси клиента, какой именно: {', '.join(self.menu.variants_of(item))}",
            }
        if args.get("sugar") and not any(w in self._client_text(session) for w in ("сахар", "ложк")):
            args = {k: v for k, v in args.items() if k != "sugar"}
        modifiers: dict[str, Any] = {}
        if args.get("milk") and args["milk"] != self.menu.modifiers.get("milk", {}).get("default"):
            modifiers["milk"] = args["milk"]
        if args.get("syrups"):
            modifiers["syrup"] = list(args["syrups"])
        if args.get("extra_shot"):
            modifiers["extra_shot"] = 1
        if args.get("sugar") and args["sugar"] != "без сахара":  # «без сахара» — это и так по умолчанию
            modifiers["sugar"] = args["sugar"]
        notes: list[str] = []
        try:
            sizes = self.menu.sizes_of(item)
            variants = self.menu.variants_of(item)
            size = args.get("size")
            if size and not sizes:
                size = None  # «большой медовик»: у десертов размеров нет, молча игнорируем
            default_size = self.menu.cafe.get("default_size")
            if not size and len(sizes) > 1 and default_size in sizes:
                size = default_size
                notes.append("клиент не назвал размер, сделали средний — скажи своими словами, "
                             "например «сделаю средний, если нужен другой — скажите»")
            variant = args.get("variant")
            if variant and not variants:
                owners = [i for i in self.menu.items if self._variant_of(i, variant)]
                hint = (f"«{variant}» — вариант позиции {', '.join(owners)}: добавь её отдельным вызовом add_to_cart, "
                        f"а {item} — без variant") if owners else f"у {item} нет вариантов, вызови без variant"
                return {"error": f"У позиции {item} нет вариантов", "hint": hint}
            allowed = self.menu.item(item).get("modifiers", [])
            foreign = [g for g in modifiers if g not in allowed]
            if foreign:
                return {
                    "error": f"У позиции {item} не бывает: {', '.join(foreign)}",
                    "hint": "похоже, это относится к другой позиции: добавь каждую позицию отдельным вызовом add_to_cart",
                }
            line = OrderLine(item, size, self._match_variant(item, variant), modifiers, int(args.get("qty") or 1))
            line = self.menu.normalize(line)
            self.menu.price(line)  # проверка модификаторов
        except (MenuError, ValueError, TypeError) as e:
            return {"error": str(e), "hint": "уточни у клиента"}

        check = self.svc.inv.check_cart(session.cart + [line])
        if not check.ok:
            problem = next((p for p in check.problems if p.index == len(session.cart)), check.problems[0])
            return {
                "error": f"Нет в наличии: {problem.description}",
                "missing": [s.name for s in problem.shortages],
                "alternatives": problem.alternative_descriptions,
                "hint": "скажи клиенту, чего нет, и предложи варианты; ничего не добавлено",
            }

        session.confirm_turn = None  # корзина изменилась → подтверждение заново
        for existing in session.cart:  # тот же напиток → увеличиваем количество
            if (existing.item, existing.size, existing.variant, existing.modifiers) == \
               (line.item, line.size, line.variant, line.modifiers):
                existing.qty += line.qty
                break
        else:
            session.cart.append(line)
        result = {"added": self.menu.describe(line), **self._cart_json(session)}
        if notes:
            result["note"] = "; ".join(notes)
        return result

    def _line_index(self, session: AgentSession, args: dict[str, Any]) -> int:
        try:
            index = int(args.get("line")) - 1
        except (TypeError, ValueError):
            raise MenuError("Укажи номер позиции в корзине") from None
        if not 0 <= index < len(session.cart):
            raise MenuError(f"В корзине нет позиции №{index + 1}")
        return index

    def tool_change_quantity(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        try:
            index = self._line_index(session, args)
            qty = int(args.get("qty"))
        except (MenuError, TypeError, ValueError) as e:
            return {"error": str(e)}
        session.confirm_turn = None  # корзина изменилась → подтверждение заново
        if qty <= 0:
            removed = session.cart.pop(index)
            return {"removed": self.menu.describe(removed), **self._cart_json(session)}
        session.cart[index].qty = qty
        return self._cart_json(session)

    def tool_remove_from_cart(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        return self.tool_change_quantity(session, {"line": args.get("line"), "qty": 0})

    def tool_show_cart(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        return self._cart_json(session)

    def tool_place_order(self, session: AgentSession, args: dict[str, Any]) -> dict[str, Any]:
        if session.order_id:
            return {"error": "Заказ уже оформлен", "order_id": session.order_id}
        if not session.cart:
            return {"error": "Корзина пуста"}
        # Подтверждение клиента обеспечивает код, а не подсказка: оформляем только в ход ПОСЛЕ вопроса
        declined = bool(DECLINES.search(self._last_client_text(session)))
        if session.confirm_turn is None or session.confirm_turn >= session.turn or declined:
            session.confirm_turn = session.turn
            return {
                "needs_confirmation": True,
                **self._cart_json(session),
                "hint": ("клиент не подтвердил заказ — уточни, что изменить, или спроси «Оформляем?»" if declined else
                         "назови клиенту состав и итоговую сумму и спроси «Оформляем?». "
                         "Вызови place_order снова, только когда клиент ответит согласием"),
            }
        try:
            order = self.svc.create(session.cart, self.return_url, source="kiosk")
        except CartUnavailable as e:
            return {"error": "Пока оформляли, что-то закончилось", "details": e.check.summary()}
        except (MenuError, PaymentError) as e:
            return {"error": f"Не получилось оформить: {e}"}
        session.order_id = order["id"]
        provider = getattr(self.svc.payments, "name", "")
        via = "MCP ЮKassa → create_payment" if provider == "yookassa-mcp" else f"оплата: {provider}"
        return {"order_id": order["id"], "total": order["total"],
                "status": "ждёт оплаты, QR-код на экране", "via": via}

    # ---------- диалог ----------

    def new_session(self, session_id: str) -> AgentSession:
        system = SYSTEM_TEMPLATE.format(
            cafe=self.menu.cafe.get("name", "кофейня"),
            now=self.now().strftime("%H:%M"),
            menu=self.menu_text,
        )
        return AgentSession(id=session_id, messages=[{"role": "system", "content": system}])

    def run_tool(self, session: AgentSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"tool_{name}", None)
        if handler is None:
            return {"error": f"Нет инструмента {name}"}
        if "_invalid_json" in args:
            return {"error": "Аргументы не разобраны, повтори вызов"}
        with self.svc.lock:
            return handler(session, args)

    def warm_up(self) -> None:
        """Загрузить модель в память заранее: первый запрос к Ollama без этого идёт 10+ секунд."""
        self.llm.chat([{"role": "system", "content": "Ответь одним словом."},
                       {"role": "user", "content": "Привет"}], [])

    def reply(self, session: AgentSession, text: str) -> dict[str, Any]:
        """Один ход: реплика клиента → вызовы инструментов → ответ кассира."""
        text = text.strip()[:500]  # распознанная речь; ограничиваем длину
        session.messages.append({"role": "user", "content": text})
        session.updated_at = time.time()
        session.turn += 1
        steps: list[dict[str, Any]] = []
        answer = ""
        honesty_checked = False
        for _ in range(MAX_TOOL_STEPS):
            result = self.llm.chat(session.messages, self.tools)  # LLMError → наверх
            session.messages.append(result.as_message())
            if not result.tool_calls:
                # корзина в этом ходе реально менялась? тогда «сделаю латте» — правда
                changed = any(
                    st["result"].get("added") or st["result"].get("removed") or st["result"].get("order_id")
                    or (st["tool"] == "change_quantity" and "error" not in st["result"])
                    for st in steps
                )
                # после оформления корзина заморожена: «сделаю, как оплатите» — правда
                note = None
                if not session.order_id and not honesty_checked:
                    if not changed and CLAIMS_ADDED.search(result.content or ""):
                        note = HONESTY_NOTE
                    elif CLAIMS_ORDER.search(result.content or ""):
                        note = ORDER_HONESTY_NOTE
                if note:
                    honesty_checked = True  # один шанс исправиться, дальше не зацикливаемся
                    print(f"[agent {session.id}] страховка: «{result.content}»")
                    session.messages.append({"role": "system", "content": note})
                    continue
                answer = result.content
                break
            for call in result.tool_calls:
                output = self.run_tool(session, call.name, call.arguments)
                if output.get("error"):
                    print(f"[agent {session.id}] {call.name}({call.arguments}) → {output['error']}")
                steps.append({"tool": call.name, "args": call.arguments, "result": output})
                session.messages.append({
                    "role": "tool", "tool_call_id": call.id, "name": call.name,
                    "content": json.dumps(output, ensure_ascii=False),
                })
        else:
            answer = "Извините, я запутался. Повторите, пожалуйста, что вы хотите заказать."
        if not answer:
            answer = "Что-нибудь ещё?"
        if session.cart and not session.order_id and ASKS_CONFIRM.search(answer):
            session.confirm_turn = session.turn  # вопрос задан вслух — в следующей реплике можно оформлять
        return {
            "reply": answer,
            "steps": steps,
            "cart": self.svc.quote(session.cart),
            "cart_lines": [line_to_dict(ln) for ln in session.cart],
            "order_id": session.order_id,
        }
