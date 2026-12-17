"""Thin LLM clients built on the standard library. Keys come from environment variables."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

LLMClient = Callable[[str, str], str]  # (system, user) -> text


class LLMError(Exception):
    """Raised when an LLM call fails or returns unusable output."""


def _post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 90) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise LLMError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LLMError(f"request to {url} failed: {exc}") from exc


def qwen_client() -> Optional[LLMClient]:
    """OpenAI-compatible chat endpoint. Needs QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL."""
    base = os.environ.get("QWEN_BASE_URL")
    key = os.environ.get("QWEN_API_KEY")
    model = os.environ.get("QWEN_MODEL")
    if not (base and model):
        return None

    def call(system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = _post_json(
            base.rstrip("/") + "/chat/completions",
            headers,
            {
                "model": model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected Qwen response shape: {str(data)[:200]}") from exc

    return call


def claude_client() -> Optional[LLMClient]:
    """Anthropic Messages API. Needs ANTHROPIC_API_KEY. CLAUDE_MODEL is optional."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

    def call(system: str, user: str) -> str:
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
            {"model": model, "max_tokens": 1500, "system": system, "messages": [{"role": "user", "content": user}]},
        )
        try:
            return "".join(b.get("text", "") for b in data["content"])
        except (KeyError, TypeError) as exc:
            raise LLMError(f"unexpected Claude response shape: {str(data)[:200]}") from exc

    return call


def parse_json_object(text: str) -> Dict[str, Any]:
    """Return the first top-level JSON object found in text."""
    start = text.find("{")
    if start < 0:
        raise LLMError(f"no JSON object in model output: {text[:120]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError as exc:
                    raise LLMError(f"invalid JSON from model: {exc}") from exc
    raise LLMError("unterminated JSON object in model output")
