"""Google Gemini generateContent adapter."""

from __future__ import annotations

import json
from typing import Any

import httpx

from model_bench.config import ModelConfig, require_api_key
from model_bench.providers.base import Provider
from model_bench.providers.http_util import iter_sse, now_ms, request_with_retries
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import ChatMessage, CompletionRequest, CompletionResponse, TokenUsage


class GoogleProvider(Provider):
    name = "google"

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
        key = require_api_key(self.config.api_key_env or "GOOGLE_API_KEY")
        return {
            "content-type": "application/json",
            "x-goog-api-key": key or "",
            **self.config.extra_headers,
        }

    def _contents(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = []
        for message in messages:
            if message.role == "system":
                continue
            role = "user" if message.role == "user" else "model"
            contents.append({"role": role, "parts": [{"text": message.content}]})
        system = "\n\n".join(system_parts) if system_parts else None
        return system, contents

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        system, contents = self._contents(request.messages)
        generation: dict[str, Any] = {}
        if request.params.temperature is not None:
            generation["temperature"] = request.params.temperature
        if request.params.max_tokens is not None:
            generation["maxOutputTokens"] = request.params.max_tokens
        if request.params.top_p is not None:
            generation["topP"] = request.params.top_p
        if request.params.top_k is not None:
            generation["topK"] = request.params.top_k
        if request.params.stop:
            generation["stopSequences"] = request.params.stop
        reasoning = request.reasoning
        thinking: dict[str, Any] = {}
        if reasoning.enabled is False:
            thinking["thinkingBudget"] = 0
        elif reasoning.budget_tokens is not None:
            thinking["thinkingBudget"] = reasoning.budget_tokens
        if reasoning.effort:
            thinking["thinkingLevel"] = reasoning.effort
        if thinking:
            generation["thinkingConfig"] = thinking
        body: dict[str, Any] = {"contents": contents, "generationConfig": generation}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if reasoning.extra:
            body.update(reasoning.extra)
        if request.params.extra:
            generation.update(request.params.extra)
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    def _url(self, model: str, stream: bool) -> str:
        base = (self.config.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        method = "streamGenerateContent" if stream else "generateContent"
        url = f"{base}/v1beta/models/{model}:{method}"
        if stream:
            url += "?alt=sse"
        return url

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        client = self._client_or_new()
        body = self.build_body(request)
        started = now_ms()
        url = self._url(request.model, request.stream)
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
        texts: list[str] = []
        thoughts: list[str] = []
        finish_reason = None
        usage: dict[str, Any] = {}
        ttft_ms: float | None = None
        try:
            async for payload in iter_sse(response):
                event = json.loads(payload)
                candidates = event.get("candidates") or []
                if event.get("usageMetadata"):
                    usage = event["usageMetadata"]
                if not candidates:
                    continue
                cand = candidates[0]
                finish_reason = cand.get("finishReason") or finish_reason
                parts = ((cand.get("content") or {}).get("parts")) or []
                for part in parts:
                    if part.get("thought") and part.get("text"):
                        if ttft_ms is None:
                            ttft_ms = now_ms() - started
                        thoughts.append(part["text"])
                    elif part.get("text"):
                        if ttft_ms is None:
                            ttft_ms = now_ms() - started
                        texts.append(part["text"])
        finally:
            await response.aclose()
        content = "".join(texts)
        reasoning = "".join(thoughts) or None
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
        candidates = data.get("candidates") or []
        texts: list[str] = []
        thoughts: list[str] = []
        finish_reason = None
        if candidates:
            finish_reason = candidates[0].get("finishReason")
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            for part in parts:
                if part.get("thought") and part.get("text"):
                    thoughts.append(part["text"])
                elif part.get("text"):
                    texts.append(part["text"])
        content = "".join(texts)
        reasoning = "".join(thoughts) or None
        usage = data.get("usageMetadata") or {}
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            usage=self._usage(usage, request, content, reasoning),
            latency_ms=now_ms() - started,
            ttft_ms=ttft_ms,
            raw={"usage": usage},
        )

    def _usage(
        self,
        usage: dict[str, Any],
        request: CompletionRequest,
        content: str,
        reasoning: str | None,
    ) -> TokenUsage:
        input_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount")
        reasoning_tokens = usage.get("thoughtsTokenCount")
        estimated = False
        if input_tokens is None:
            input_tokens = estimate_message_tokens(request.messages)
            estimated = True
        if output_tokens is None:
            output_tokens = estimate_tokens(content)
            estimated = True
        if reasoning_tokens:
            output_tokens = int(output_tokens) + int(reasoning_tokens)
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
