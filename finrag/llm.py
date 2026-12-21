from __future__ import annotations

import json
from typing import Any

import httpx

from finrag.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


def provider_status() -> dict[str, Any]:
    if OPENAI_API_KEY:
        return {"provider": "openai", "model": OPENAI_MODEL, "ready": True}
    if _ollama_ready():
        return {"provider": "ollama", "model": OLLAMA_MODEL, "ready": True}
    return {"provider": "local", "model": "extractive-calculator", "ready": True}


def _ollama_ready() -> bool:
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        if response.status_code != 200:
            return False
        models = [item.get("name", "") for item in response.json().get("models", [])]
        return any(OLLAMA_MODEL.split(":")[0] in name for name in models)
    except Exception:  # noqa: BLE001
        return False


def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    status = provider_status()
    if status["provider"] == "openai":
        return _openai_chat(messages, tools)
    if status["provider"] == "ollama":
        return _ollama_chat(messages, tools)
    raise RuntimeError("No generative model is configured")


def _openai_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": OPENAI_MODEL, "messages": messages, "temperature": 0.1}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    response = httpx.post(
        f"{OPENAI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json=payload,
        timeout=90.0,
    )
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    return {
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
    }


def _ollama_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if tools:
        payload["tools"] = tools
    response = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120.0)
    response.raise_for_status()
    message = response.json().get("message", {})
    tool_calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        tool_calls.append(
            {
                "id": f"ollama-{index}",
                "type": "function",
                "function": {"name": function.get("name"), "arguments": arguments},
            }
        )
    return {"content": message.get("content") or "", "tool_calls": tool_calls}
