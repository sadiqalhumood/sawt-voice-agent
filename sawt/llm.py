"""LLM adapters. One OpenAI-compatible client (OpenAI, Gemini, Groq, OpenRouter, Ollama...) and a scripted fake."""
from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from typing import Any, Callable


class LLMError(Exception):
    """Transient failure (timeout, HTTP error, malformed response): the agent retries, then falls back."""


class LLMConfigError(Exception):
    """Misconfiguration (e.g. no API key): reported to the operator, never to the caller."""


def _is_local(url: str) -> bool:
    return any(h in url for h in ("localhost", "127.0.0.1", "0.0.0.0"))


class OpenAICompatLLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
        if not self.api_key and not _is_local(self.base_url):
            raise LLMConfigError(
                "No LLM configured: set OPENAI_API_KEY (and optionally OPENAI_BASE_URL, LLM_MODEL) - see .env.example. "
                "For a fully local run: OPENAI_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b (Ollama). "
                "To see the pipeline without any LLM: python scripts/demo_scripted.py")

    def complete(self, messages: list[dict], tools: list[dict] | None, timeout: float) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            body["tools"] = tools
        if os.environ.get("LLM_REASONING_EFFORT"):  # e.g. "low" on Gemini 3 / OpenAI reasoning models: less thinking, faster turns
            body["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key or 'local'}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):  # never echo the body: providers include (masked) keys in it
                raise LLMConfigError(f"LLM auth failed ({e.code}) at {self.base_url}: check OPENAI_API_KEY / OPENAI_BASE_URL") from e
            if e.code == 402:
                raise LLMConfigError(f"LLM provider refused for billing (402) at {self.base_url}: add credits or use another provider") from e
            detail = e.read()[:300].decode(errors="replace")
            raise LLMError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            raise LLMError(f"LLM unreachable or timed out: {e}") from e
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"malformed LLM response: {str(data)[:200]}") from e
        # extra_content carries provider data that must be echoed back (Gemini 3 thought_signature).
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "arguments": c["function"].get("arguments") or "{}",
                  **({"extra_content": c["extra_content"]} if c.get("extra_content") else {})}
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        return {"content": msg.get("content") or "", "tool_calls": calls}


# ---------------------------------------------------------------- scripted fake for tests and the offline demo
def say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def call(*calls: tuple[str, dict | str]) -> dict:
    """call(("search_menu", {"query": "x"}), ...) -> a response with tool calls. A str payload is sent raw (invalid JSON tests)."""
    return {"content": "", "tool_calls": [{"id": f"fake_{i}", "name": n, "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)}
                                          for i, (n, a) in enumerate(calls)]}


def tool_result(messages: list[dict], name: str) -> dict | None:
    """Latest tool result for `name` in this turn's messages (used by scripted steps to phrase replies from facts)."""
    ids = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            ids[tc["id"]] = tc["function"]["name"]
    for m in reversed(messages):
        if m.get("role") == "tool" and ids.get(m["tool_call_id"]) == name:
            res = json.loads(m["content"])
            if not res.get("duplicate_call_ignored"):
                return res
    return None


Step = dict | Exception | Callable[[list[dict]], dict]


class FakeLLM:
    """Replays a list of responses. A step may be a response dict, an exception to raise, or a callable(messages)."""

    def __init__(self, script: list[Step]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], tools: list[dict] | None, timeout: float) -> dict:
        self.calls.append(messages)
        if not self.script:
            raise LLMError("FakeLLM script exhausted")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(messages) if callable(step) else step
