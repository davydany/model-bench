"""Deterministic mock provider. Never makes network calls."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from model_bench.config import ModelConfig
from model_bench.providers.base import Provider
from model_bench.providers.http_util import now_ms
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import CompletionRequest, CompletionResponse, TokenUsage


class MockProvider(Provider):
    name = "mock"

    def __init__(self, config: ModelConfig, **_: Any):
        super().__init__(config)
        self.spec = config.mock
        self.oracle: dict[str, Any] = {}

    def set_oracle(self, mapping: dict[str, Any]) -> None:
        self.oracle = mapping

    def _oracle_content(self, request: CompletionRequest) -> str | None:
        user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        joined = "\n".join(m.content for m in request.messages)
        if "You are grading an eval item." in joined:
            return '{"score": 1.0, "reason": "mock judge"}'
        for key, value in self.oracle.items():
            if key and (key in user or key == user or key in joined):
                if isinstance(value, str):
                    return value
                return json.dumps(value)
        return None

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        started = now_ms()
        await asyncio.sleep(self.spec.latency_ms / 1000.0)
        mode = self.spec.mode
        content: str
        if mode == "fixed":
            content = self.spec.fixed_content or ""
        elif mode == "echo":
            content = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        else:
            oracle = self._oracle_content(request)
            if oracle is None:
                content = self.spec.fixed_content or '{"ok": true}'
            elif mode == "noisy" and (sum(oracle.encode("utf-8")) % 2 == 0):
                content = '{"incorrect": true}'
            else:
                content = oracle
        latency_ms = now_ms() - started
        return CompletionResponse(
            content=content,
            reasoning_content=None,
            finish_reason="stop",
            usage=TokenUsage(
                input_tokens=estimate_message_tokens(request.messages),
                output_tokens=estimate_tokens(content),
                estimated=True,
            ),
            latency_ms=latency_ms,
            ttft_ms=min(self.spec.ttft_ms, latency_ms),
            raw={"mock": True, "mode": mode},
        )
