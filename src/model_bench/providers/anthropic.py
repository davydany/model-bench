"""Anthropic Messages API adapter."""

from __future__ import annotations

import json
from typing import Any

import httpx

from model_bench.config import ModelConfig, require_api_key
from model_bench.providers.base import Provider, ProviderError
from model_bench.providers.http_util import iter_sse, now_ms, request_with_retries
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import ChatMessage, CompletionRequest, CompletionResponse, TokenUsage


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(
        self,
        config: ModelConfig,
        *,
        retries: int = 4,
        backoff_s: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ):
        super().__init__(config)
        self.retries = retries
        self.backoff_s = backoff_s
        self._client = client
        self._owns_client = client is None

    def _client_or_new(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    def _headers(self) -> dict[str, str]:
        key = require_api_key(self.config.api_key_env or "ANTHROPIC_API_KEY")
        headers = {
            "content-type": "application/json",
            "x-api-key": key or "",
            "anthropic-version": "2023-06-01",
            **self.config.extra_headers,
        }
        return headers

    def _split_system(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict[str, str]]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        system = "\n\n".join(system_parts) if system_parts else None
        return system, rest

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        system, messages = self._split_system(request.messages)
        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.params.max_tokens or 1024,
            "stream": request.stream,
        }
        if system:
            body["system"] = system
        if request.params.temperature is not None:
            body["temperature"] = request.params.temperature
        if request.params.top_p is not None:
            body["top_p"] = request.params.top_p
        if request.params.top_k is not None:
            body["top_k"] = request.params.top_k
        if request.params.stop:
            body["stop_sequences"] = request.params.stop
        reasoning = request.reasoning
        notes_mode = reasoning.mode
        if reasoning.enabled is False or notes_mode == "disabled":
            body["thinking"] = {"type": "disabled"}
        elif reasoning.budget_tokens:
            body["thinking"] = {"type": "enabled", "budget_tokens": reasoning.budget_tokens}
        elif reasoning.enabled or reasoning.effort or notes_mode == "adaptive":
            body["thinking"] = {"type": "adaptive"}
        if reasoning.effort:
            body["output_config"] = {"effort": reasoning.effort}
        if reasoning.extra:
            body.update(reasoning.extra)
        if request.params.extra:
            body.update(request.params.extra)
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        client = self._client_or_new()
        base = (self.config.base_url or "https://api.anthropic.com").rstrip("/")
        url = f"{base}/v1/messages"
        body = self.build_body(request)
        started = now_ms()
        if request.stream:
            return await self._stream(client, url, body, request, started)
        response = await request_with_retries(
            client,
            "POST",
            url,
            headers=self._headers(),
            json_body=body,
            timeout_s=request.timeout_s,
            retries=self.retries,
            backoff_s=self.backoff_s,
        )
        data = response.json()
        await response.aclose()
        return self._from_json(data, request, started, None)

    async def _stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        body: dict[str, Any],
        request: CompletionRequest,
        started: float,
    ) -> CompletionResponse:
        response = await request_with_retries(
            client,
            "POST",
            url,
            headers=self._headers(),
            json_body=body,
            timeout_s=request.timeout_s,
            retries=self.retries,
            backoff_s=self.backoff_s,
            stream=True,
        )
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        finish_reason = None
        usage: dict[str, Any] = {}
        ttft_ms: float | None = None
        try:
            async for payload in iter_sse(response):
                event = json.loads(payload)
                etype = event.get("type")
                if etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        piece = delta.get("text") or ""
                        if piece and ttft_ms is None:
                            ttft_ms = now_ms() - started
                        text_parts.append(piece)
                    elif delta.get("type") == "thinking_delta":
                        piece = delta.get("thinking") or ""
                        if piece and ttft_ms is None:
                            ttft_ms = now_ms() - started
                        thinking_parts.append(piece)
                elif etype == "message_delta":
                    finish_reason = (event.get("delta") or {}).get("stop_reason") or finish_reason
                    if event.get("usage"):
                        usage.update(event["usage"])
                elif etype == "message_start":
                    start_usage = ((event.get("message") or {}).get("usage")) or {}
                    usage.update(start_usage)
        finally:
            await response.aclose()
        content = "".join(text_parts)
        reasoning = "".join(thinking_parts) or None
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            usage=self._usage(usage, request, content, reasoning),
            latency_ms=now_ms() - started,
            ttft_ms=ttft_ms,
            raw={"usage": usage},
        )

    def _from_json(
        self,
        data: dict[str, Any],
        request: CompletionRequest,
        started: float,
        ttft_ms: float | None,
    ) -> CompletionResponse:
        blocks = data.get("content") or []
        texts: list[str] = []
        thinks: list[str] = []
        for block in blocks:
            if block.get("type") == "text":
                texts.append(block.get("text") or "")
            elif block.get("type") == "thinking":
                thinks.append(block.get("thinking") or "")
        if not blocks and data.get("error"):
            raise ProviderError(str(data["error"]))
        content = "".join(texts)
        reasoning = "".join(thinks) or None
        usage = data.get("usage") or {}
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=data.get("stop_reason"),
            usage=self._usage(usage, request, content, reasoning),
            latency_ms=now_ms() - started,
            ttft_ms=ttft_ms,
            raw={"id": data.get("id"), "usage": usage},
        )

    def _usage(
        self,
        usage: dict[str, Any],
        request: CompletionRequest,
        content: str,
        reasoning: str | None,
    ) -> TokenUsage:
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        details = usage.get("output_tokens_details") or {}
        reasoning_tokens = details.get("thinking_tokens") if isinstance(details, dict) else None
        estimated = False
        if input_tokens is None:
            input_tokens = estimate_message_tokens(request.messages)
            estimated = True
        if output_tokens is None:
            output_tokens = estimate_tokens(content) + estimate_tokens(reasoning or "")
            estimated = True
        return TokenUsage(
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            reasoning_tokens=int(reasoning_tokens) if reasoning_tokens is not None else None,
            estimated=estimated,
        )

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
