"""Thin LLM clients built on the standard library. Keys come from environment variables."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

LLMClient = Callable[[str, str], str]  # (system, user) -> text
Check = Callable[[str], Any]  # raises LLMError when a model answer is not acceptable

QWEN_DEFAULT_BASE = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_DEFAULT_MODEL = "qwen-plus"
PROVIDERS = ("auto", "qwen", "claude")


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
    """Qwen through an OpenAI-compatible chat endpoint.

    Available when QWEN_API_KEY (or DASHSCOPE_API_KEY) is set. QWEN_BASE_URL alone also counts,
    for a local endpoint that needs no key. Defaults: the international DashScope endpoint and
    the qwen-plus model. Set QWEN_BASE_URL or QWEN_MODEL to change them, for example for a key
    from the China region.
    """
    key = os.environ.get("QWEN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    base_env = os.environ.get("QWEN_BASE_URL")
    if not key and not base_env:
        return None
    base = base_env or QWEN_DEFAULT_BASE
    model = os.environ.get("QWEN_MODEL") or QWEN_DEFAULT_MODEL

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


class FallbackClient:
    """Try providers in order. The first answer that passes the checks wins.

    A provider is skipped when its call fails, when its answer holds no JSON object, or when the
    caller's own check rejects the answer. `last_provider` names the one that answered.
    """

    def __init__(self, providers: List[Tuple[str, LLMClient]]) -> None:
        self.providers = providers
        self.last_provider = ""

    @property
    def names(self) -> List[str]:
        return [name for name, _ in self.providers]

    def describe(self) -> str:
        if len(self.names) == 1:
            return self.names[0]
        return f"{self.names[0]}, falling back to {', then '.join(self.names[1:])}"

    def ask(self, system: str, user: str, check: Optional[Check] = None) -> str:
        errors: List[str] = []
        for name, client in self.providers:
            try:
                text = client(system, user)
                parse_json_object(text)  # every task here expects a JSON object
                if check is not None:
                    check(text)
            except LLMError as exc:
                log.warning("LLM provider %s unusable, trying the next one: %s", name, exc)
                errors.append(f"{name}: {exc}")
                continue
            self.last_provider = name
            return text
        self.last_provider = ""
        raise LLMError("no LLM provider gave a usable answer (" + "; ".join(errors) + ")")

    def __call__(self, system: str, user: str) -> str:
        return self.ask(system, user)


def build_client(provider: Optional[str] = None) -> Optional[FallbackClient]:
    """Qwen first when its key is set, Claude after it. Returns None when no key is available.

    `provider` (or the LLM_PROVIDER variable) can be "qwen" or "claude" to use only that one.
    """
    choice = (provider or os.environ.get("LLM_PROVIDER") or "auto").strip().lower()
    if choice not in PROVIDERS:
        raise ValueError(f"unknown LLM provider '{choice}'; use one of {', '.join(PROVIDERS)}")
    chain: List[Tuple[str, LLMClient]] = []
    if choice in ("auto", "qwen"):
        qwen = qwen_client()
        if qwen:
            chain.append(("qwen", qwen))
    if choice in ("auto", "claude"):
        claude = claude_client()
        if claude:
            chain.append(("claude", claude))
    return FallbackClient(chain) if chain else None


def ask_json(client: LLMClient, system: str, user: str, check: Optional[Check] = None) -> str:
    """Call any client. A FallbackClient also gets the caller's check; a plain function just answers."""
    ask = getattr(client, "ask", None)
    if ask is not None:
        return ask(system, user, check)
    text = client(system, user)
    if check is not None:
        check(text)
    return text
