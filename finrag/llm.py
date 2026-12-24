from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import tiktoken

from finrag.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_PREVIOUS_NUM_CTX,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)

logger = logging.getLogger("finrag.llm")
_PROMPT_LOG: list[dict[str, Any]] = []
_TOKENIZER = None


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


def reset_prompt_log() -> None:
    _PROMPT_LOG.clear()


def prompt_log() -> list[dict[str, Any]]:
    return list(_PROMPT_LOG)


def prompt_cutoff_report() -> dict[str, Any]:
    earlier = [row for row in _PROMPT_LOG if row.get("cut_off_at_previous_ctx")]
    current = [row for row in _PROMPT_LOG if row.get("cut_off_at_num_ctx")]
    return {
        "n_prompts": len(_PROMPT_LOG),
        "num_ctx": OLLAMA_NUM_CTX,
        "previous_num_ctx": OLLAMA_PREVIOUS_NUM_CTX,
        "cut_off_at_previous_ctx": len(earlier),
        "cut_off_at_num_ctx": len(current),
        "max_prompt_tokens": max((row["prompt_tokens"] for row in _PROMPT_LOG), default=0),
        "prompts": list(_PROMPT_LOG),
    }


def _tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = tiktoken.get_encoding("cl100k_base")
    return _TOKENIZER


def _count_prompt_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
    parts = []
    for message in messages:
        parts.append(str(message.get("role") or ""))
        parts.append(str(message.get("content") or ""))
        if message.get("tool_calls"):
            parts.append(json.dumps(message["tool_calls"]))
    if tools:
        parts.append(json.dumps(tools))
    return len(_tokenizer().encode("\n".join(parts)))


def _record_prompt(prompt_tokens: int, reported_tokens: int | None = None) -> dict[str, Any]:
    used = reported_tokens if reported_tokens is not None else prompt_tokens
    row = {
        "prompt_tokens": prompt_tokens,
        "reported_tokens": reported_tokens,
        "num_ctx": OLLAMA_NUM_CTX,
        "cut_off_at_previous_ctx": prompt_tokens > OLLAMA_PREVIOUS_NUM_CTX,
        "cut_off_at_num_ctx": used >= OLLAMA_NUM_CTX or prompt_tokens > OLLAMA_NUM_CTX,
    }
    _PROMPT_LOG.append(row)
    logger.info(
        "Ollama prompt tokens=%s reported=%s num_ctx=%s previous_ctx=%s cut_off_previously=%s",
        prompt_tokens,
        reported_tokens,
        OLLAMA_NUM_CTX,
        OLLAMA_PREVIOUS_NUM_CTX,
        row["cut_off_at_previous_ctx"],
    )
    print(
        f"Ollama prompt tokens: {prompt_tokens}"
        + (f" (reported {reported_tokens})" if reported_tokens is not None else "")
        + f"; num_ctx={OLLAMA_NUM_CTX}"
        + ("; would have been cut off at the previous 2048 context" if row["cut_off_at_previous_ctx"] else "")
    )
    return row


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
    converted = _ollama_messages(messages)
    prompt_tokens = _count_prompt_tokens(converted, tools)
    payload: dict[str, Any] = {
        "model": model,
        "messages": converted,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": OLLAMA_NUM_CTX},
    }
    if tools:
        payload["tools"] = tools
    if json_mode:
        payload["format"] = "json"
    response = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=600.0)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama chat failed ({response.status_code}): {response.text[:500]}")
    body = response.json()
    _record_prompt(prompt_tokens, body.get("prompt_eval_count"))
    message = body.get("message", {})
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
