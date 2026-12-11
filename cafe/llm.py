"""Подключение к языковой модели. Меняется одной строкой в .env:

    LLM_PROVIDER=ollama   # бесплатно, локально (по умолчанию)
    LLM_PROVIDER=openai   # любой OpenAI-совместимый API, например Yandex AI Studio

Внутри всё общается сообщениями в формате OpenAI chat:
    {"role": "system"|"user"|"assistant"|"tool", "content": ..., "tool_calls": [...], "tool_call_id": ...}
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in self.tool_calls
            ]
        return msg


class LLMClient(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply: ...


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_text(text: str | None) -> str:
    """Убирает рассуждения <think>…</think>, которые иногда печатает Qwen."""
    return THINK_RE.sub("", text or "").strip()


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"_invalid_json": str(raw)}
    return value if isinstance(value, dict) else {"_invalid_json": str(raw)}


class OllamaClient:
    """Родной API Ollama (/api/chat): можно выключить у Qwen3 режим рассуждений — так быстрее."""

    def __init__(self, model: str = "qwen3:8b", host: str = "http://127.0.0.1:11434",
                 num_ctx: int = 8192, timeout: float = 120, transport: httpx.BaseTransport | None = None):
        self.name = f"ollama:{model}"
        self.model = model
        self.num_ctx = num_ctx
        self.client = httpx.Client(base_url=host, timeout=timeout, transport=transport)

    def _to_ollama(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    {"function": {"name": c["function"]["name"], "arguments": _parse_args(c["function"]["arguments"])}}
                    for c in m["tool_calls"]
                ]
            m.pop("tool_call_id", None)
            out.append(m)
        return out

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        body = {
            "model": self.model,
            "messages": self._to_ollama(messages),
            "tools": tools,
            "stream": False,
            "think": False,
            "options": {"num_ctx": self.num_ctx, "temperature": 0.2},
        }
        try:
            r = self.client.post("/api/chat", json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama недоступна: {e}. Запущена ли `ollama serve`?") from e
        if r.status_code >= 400:
            raise LLMError(f"Ollama {r.status_code}: {r.text[:300]}")
        msg = r.json().get("message", {})
        calls = [
            ToolCall(f"call_{uuid.uuid4().hex[:8]}", c["function"]["name"], _parse_args(c["function"].get("arguments")))
            for c in msg.get("tool_calls") or []
        ]
        return LLMReply(clean_text(msg.get("content")), calls)


class OpenAICompatClient:
    """POST {base_url}/chat/completions с инструментами. Yandex AI Studio, vLLM, Ollama /v1 и др."""

    def __init__(self, base_url: str, api_key: str, model: str, headers: dict[str, str] | None = None,
                 timeout: float = 60, transport: httpx.BaseTransport | None = None):
        self.name = f"openai:{model}"
        self.model = model
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport,
            headers={"Authorization": f"Bearer {api_key}", **(headers or {})},
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.2}
        try:
            r = self.client.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"Модель недоступна: {e}") from e
        if r.status_code >= 400:
            raise LLMError(f"Модель {r.status_code}: {r.text[:300]}")
        msg = r.json()["choices"][0]["message"]
        calls = [
            ToolCall(c.get("id") or f"call_{uuid.uuid4().hex[:8]}", c["function"]["name"],
                     _parse_args(c["function"].get("arguments")))
            for c in msg.get("tool_calls") or []
        ]
        return LLMReply(clean_text(msg.get("content")), calls)


def from_env() -> LLMClient:
    provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "ollama":
        return OllamaClient(
            model=os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
            host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )
    if provider == "openai":
        base_url = os.environ.get("LLM_BASE_URL", "")
        api_key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "")
        if not (base_url and api_key and model):
            raise LLMError("Для LLM_PROVIDER=openai нужны LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в .env")
        headers = {}
        if os.environ.get("LLM_PROJECT"):  # Yandex: ID каталога
            headers["OpenAI-Project"] = os.environ["LLM_PROJECT"]
        return OpenAICompatClient(base_url, api_key, model, headers)
    raise LLMError(f"Неизвестный LLM_PROVIDER={provider}: ожидается ollama или openai")
