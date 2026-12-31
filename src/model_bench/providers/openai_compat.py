"""OpenAI Chat Completions adapter, also used for xAI and local servers."""

from __future__ import annotations

import json
from typing import Any

import httpx

from model_bench.config import ModelConfig, require_api_key
from model_bench.providers.base import Provider, ProviderError
from model_bench.providers.http_util import iter_sse, now_ms, request_with_retries
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import CompletionRequest, CompletionResponse, TokenUsage


class OpenAICompatibleProvider(Provider):
    name = "openai_compatible"
    default_base_url = "https://api.openai.com/v1"
    key_required = True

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

    def _base_url(self) -> str:
        return (self.config.base_url or self.default_base_url).rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json", **self.config.extra_headers}
        key = require_api_key(self.config.api_key_env, required=self.key_required)
        if key:
            headers["authorization"] = f"Bearer {key}"
        return headers

    def _client_or_new(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "stream": request.stream,
        }
        params = request.params
        if params.temperature is not None:
            body["temperature"] = params.temperature
        if params.max_tokens is not None:
            body["max_tokens"] = params.max_tokens
        if params.top_p is not None:
            body["top_p"] = params.top_p
        if params.seed is not None:
            body["seed"] = params.seed
        if params.stop:
            body["stop"] = params.stop
        reasoning = request.reasoning
        if reasoning.effort:
            body["reasoning_effort"] = reasoning.effort
        if reasoning.enabled is False:
            body.setdefault("reasoning_effort", "none")
        if reasoning.extra:
            body.update(reasoning.extra)
        if params.extra:
            body.update(params.extra)
        if self.config.extra_body:
            body.update(self.config.extra_body)
        if request.stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        client = self._client_or_new()
        url = f"{self._base_url()}/chat/completions"
        body = self.build_body(request)
        started = now_ms()
        if request.stream:
            return await self._complete_stream(client, url, body, request, started)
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
        return self._from_json(data, request, started, ttft_ms=None)

    async def _complete_stream(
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
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason = None
        usage: dict[str, Any] = {}
        ttft_ms: float | None = None
        raw_events: list[Any] = []
        try:
            async for payload in iter_sse(response):
                if payload == "[DONE]":
                    break
                event = json.loads(payload)
                raw_events.append(event)
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                reason_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (piece or reason_piece) and ttft_ms is None:
                    ttft_ms = now_ms() - started
                if piece:
                    content_parts.append(piece)
                if reason_piece:
                    reasoning_parts.append(reason_piece)
        finally:
            await response.aclose()
        latency_ms = now_ms() - started
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts) or None
        token_usage = self._usage_from(usage, request, content, reasoning)
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            usage=token_usage,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            raw={"events": len(raw_events), "usage": usage},
        )

    def _from_json(
        self,
        data: dict[str, Any],
        request: CompletionRequest,
        started: float,
        ttft_ms: float | None,
    ) -> CompletionResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"No choices in response: {data}")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        usage = data.get("usage") or {}
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=choices[0].get("finish_reason"),
            usage=self._usage_from(usage, request, content, reasoning),
            latency_ms=now_ms() - started,
            ttft_ms=ttft_ms,
            raw={"id": data.get("id"), "usage": usage},
        )

    def _usage_from(
        self,
        usage: dict[str, Any],
        request: CompletionRequest,
        content: str,
        reasoning: str | None,
    ) -> TokenUsage:
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
        reasoning_tokens = None
        details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        if isinstance(details, dict):
            reasoning_tokens = details.get("reasoning_tokens")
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


class OpenAIProvider(OpenAICompatibleProvider):
    name = "openai"
    default_base_url = "https://api.openai.com/v1"


class XAIProvider(OpenAICompatibleProvider):
    name = "xai"
    default_base_url = "https://api.x.ai/v1"


class LocalOpenAIProvider(OpenAICompatibleProvider):
    name = "openai_compatible"
    default_base_url = "http://127.0.0.1:11434/v1"
    key_required = False
