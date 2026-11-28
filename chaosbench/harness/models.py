"""OpenAI-compatible chat adapter for Ollama, OpenRouter, OpenAI and Groq.

A model is named `provider:model`, e.g. `ollama:qwen3:8b`, `openrouter:anthropic/claude-sonnet-4.5`,
`openai:gpt-4.1-mini`, `groq:openai/gpt-oss-120b`. Every call records tokens and latency.

Thinking is off by default for Ollama models (qwen3 otherwise spends ~800 tokens of
reasoning per turn); pass thinking=True to keep it. Other providers use their own default.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import OpenAI

PROVIDERS = {
    "ollama": {"base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), "key_env": None},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY"},
    # Groq hosts OpenAI's open-weight gpt-oss models; its free tier is heavily rate limited.
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
}

# OpenRouter hosts that drop free-form object tool arguments, so gpt-oss writes arrive with no
# `body` (API answers 422 and the agent loops to max_steps). Counted from trajectories 2026-11-28:
# AkashML, PrimeIntellect and DeepInfra dropped every body; the hosts in OPENROUTER_ONLY kept every one.
OPENROUTER_IGNORE = ["AkashML", "PrimeIntellect", "DeepInfra"]
# Models we have checked host by host are pinned to those hosts, with no fallback to others.
OPENROUTER_ONLY = {
    "openai/gpt-oss-120b": ["Near AI", "BaseTen", "Amazon Bedrock"],
    "openai/gpt-oss-20b": ["Groq", "Darkbloom"],
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall]
    message: dict[str, Any]  # assistant message to append to the conversation
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    served_by: Optional[str] = None  # the host OpenRouter routed this call to


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def add(self, r: Reply) -> None:
        self.calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.latency_s += r.latency_s


@dataclass
class ChatModel:
    spec: str
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 600.0
    thinking: bool = False
    provider: str = field(init=False)
    model: str = field(init=False)

    def __post_init__(self) -> None:
        self.provider, _, self.model = self.spec.partition(":")
        if self.provider not in PROVIDERS or not self.model:
            raise ValueError(f"model must look like provider:model with provider in {sorted(PROVIDERS)}; got {self.spec!r}")
        p = PROVIDERS[self.provider]
        key = os.environ.get(p["key_env"]) if p["key_env"] else "ollama"
        if not key:
            raise ValueError(f"set {p['key_env']} to use {self.provider}")
        self._client = OpenAI(base_url=p["base_url"], api_key=key, timeout=self.timeout_s, max_retries=2)
        self._n = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        extra: Optional[dict[str, Any]] = None
        if self.provider == "ollama" and not self.thinking:
            extra = {"reasoning_effort": "none"}
        elif self.provider == "openrouter":
            only = OPENROUTER_ONLY.get(self.model)
            extra = {"provider": {"only": only, "allow_fallbacks": False} if only else {"ignore": OPENROUTER_IGNORE}}
        t0 = time.monotonic()
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages, tools=tools,
            temperature=self.temperature, max_tokens=self.max_tokens, extra_body=extra,
        )
        latency = time.monotonic() - t0
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            self._n += 1
            calls.append(ToolCall(id=tc.id or f"call_{self._n}", name=tc.function.name,
                                  arguments=tc.function.arguments or "{}"))
        message: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if calls:
            message["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments}} for c in calls]
        usage = resp.usage
        return Reply(
            content=msg.content or "",
            tool_calls=calls,
            message=message,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
            served_by=getattr(resp, "provider", None),
        )
