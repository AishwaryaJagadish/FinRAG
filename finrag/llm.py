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
        return {"provider": "openai", "model": OPENAI_MODEL, "ready": True, "agent": True}
    ollama_model = _ollama_model()
    if ollama_model:
        return {"provider": "ollama", "model": ollama_model, "ready": True, "agent": True}
    return {"provider": "local", "model": "extractive-calculator", "ready": True, "agent": False}


def _ollama_models() -> list[str]:
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        if response.status_code != 200:
            return []
        return [item.get("name", "") for item in response.json().get("models", []) if item.get("name")]
    except Exception:  # noqa: BLE001
        return []


def _ollama_model() -> str | None:
    models = _ollama_models()
    if not models:
        return None
    wanted = OLLAMA_MODEL.split(":")[0]
    for name in models:
        if name == OLLAMA_MODEL or name.startswith(f"{OLLAMA_MODEL}:") or wanted in name:
            return name
    return models[0]


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    json_mode: bool = False,
) -> dict[str, Any]:
    status = provider_status()
    if status["provider"] == "openai":
        return _openai_chat(messages, tools, json_mode)
    if status["provider"] == "ollama":
        return _ollama_chat(messages, tools, json_mode, status["model"])
    raise RuntimeError("No generative model is configured")


def _openai_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    json_mode: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": OPENAI_MODEL, "messages": messages, "temperature": 0.1}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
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


def _ollama_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    json_mode: bool,
    model: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _ollama_messages(messages),
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if tools:
        payload["tools"] = tools
    if json_mode:
        payload["format"] = "json"
    response = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=240.0)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama chat failed ({response.status_code}): {response.text[:500]}")
    message = response.json().get("message", {})
    tool_calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        tool_calls.append(
            {
                "id": call.get("id") or f"ollama-{index}",
                "type": "function",
                "function": {"name": function.get("name"), "arguments": arguments or "{}"},
            }
        )
    return {"content": message.get("content") or "", "tool_calls": tool_calls}


def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for message in messages:
        item = {"role": message["role"], "content": message.get("content") or ""}
        if message.get("tool_calls"):
            item["tool_calls"] = [_ollama_tool_call(call) for call in message["tool_calls"]]
        converted.append(item)
    return converted


def _ollama_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    function = dict(call.get("function") or {})
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    function["arguments"] = arguments if isinstance(arguments, dict) else {"value": arguments}
    return {"function": function}
