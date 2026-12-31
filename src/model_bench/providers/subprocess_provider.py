"""Subprocess adapter for custom local runtimes."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from model_bench.config import ModelConfig
from model_bench.providers.base import Provider, ProviderError
from model_bench.providers.http_util import lookup_path, now_ms
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import CompletionRequest, CompletionResponse, TokenUsage


class SubprocessProvider(Provider):
    name = "subprocess"

    def __init__(self, config: ModelConfig, **_: Any):
        super().__init__(config)
        if config.subprocess is None:
            raise ValueError(f"Model {config.id} uses provider subprocess but has no subprocess: block")
        self.spec = config.subprocess

    def _prompt(self, request: CompletionRequest) -> str:
        return "\n\n".join(f"{m.role}: {m.content}" for m in request.messages)

    def _stdin(self, request: CompletionRequest) -> bytes | None:
        if self.spec.stdin_mode == "none":
            return None
        if self.spec.stdin_mode == "json":
            payload = {
                "model": request.model,
                "messages": [m.model_dump() for m in request.messages],
                "temperature": request.params.temperature,
                "max_tokens": request.params.max_tokens,
                "reasoning": request.reasoning.model_dump(),
            }
            return json.dumps(payload).encode("utf-8")
        return self._prompt(request).encode("utf-8")

    def _command(self, request: CompletionRequest) -> list[str]:
        mapping = {
            "model": request.model,
            "prompt": self._prompt(request),
            "temperature": "" if request.params.temperature is None else str(request.params.temperature),
            "max_tokens": "" if request.params.max_tokens is None else str(request.params.max_tokens),
            "effort": request.reasoning.effort or "",
        }
        command = []
        for part in self.spec.command:
            rendered = part
            for key, value in mapping.items():
                rendered = rendered.replace("{" + key + "}", value)
            command.append(rendered)
        return command

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        env = os.environ.copy()
        env.update(self.spec.env)
        started = now_ms()
        proc = await asyncio.create_subprocess_exec(
            *self._command(request),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.spec.cwd,
            env=env,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(self._stdin(request)),
                timeout=self.spec.timeout_s,
            )
        except TimeoutError as exc:
            proc.kill()
            raise ProviderError(f"Subprocess timed out after {self.spec.timeout_s}s") from exc
        latency_ms = now_ms() - started
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace")[:500]
            raise ProviderError(f"Subprocess exited {proc.returncode}: {err}")
        text = stdout.decode("utf-8", errors="replace").strip()
        content = text
        reasoning = None
        input_tokens = None
        output_tokens = None
        finish = None
        if self.spec.parse_json:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ProviderError(f"Subprocess did not return JSON: {text[:200]}") from exc
            extracted = lookup_path(data, self.spec.content_path)
            content = extracted if isinstance(extracted, str) else json.dumps(extracted)
            reasoning = data.get("reasoning_content") or data.get("reasoning")
            usage = data.get("usage") or {}
            input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens")
            output_tokens = usage.get("output_tokens") or usage.get("completion_tokens")
            finish = data.get("finish_reason")
        estimated = False
        if input_tokens is None:
            input_tokens = estimate_message_tokens(request.messages)
            estimated = True
        if output_tokens is None:
            output_tokens = estimate_tokens(content)
            estimated = True
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning if isinstance(reasoning, str) else None,
            finish_reason=finish,
            usage=TokenUsage(
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                estimated=estimated,
            ),
            latency_ms=latency_ms,
            ttft_ms=None,
            raw={"returncode": proc.returncode},
            provider_notes=["subprocess adapter reports total latency only"],
        )
