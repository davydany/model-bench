"""Generic HTTP adapter for custom runtimes."""

from __future__ import annotations

import json
from string import Template
from typing import Any

import httpx

from model_bench.config import ModelConfig, require_api_key
from model_bench.providers.base import Provider, ProviderError
from model_bench.providers.http_util import lookup_path, now_ms, request_with_retries
from model_bench.tokens import estimate_message_tokens, estimate_tokens
from model_bench.types import CompletionRequest, CompletionResponse, TokenUsage


def _render(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        return Template(value).safe_substitute(mapping)
    if isinstance(value, list):
        return [_render(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: _render(v, mapping) for k, v in value.items()}
    return value


class HttpProvider(Provider):
    name = "http"

    def __init__(
        self,
        config: ModelConfig,
        *,
        retries: int = 4,
        backoff_s: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ):
        super().__init__(config)
        if config.http is None:
            raise ValueError(f"Model {config.id} uses provider http but has no http: block")
        self.http = config.http
        self.retries = retries
        self.backoff_s = backoff_s
        self._client = client
        self._owns_client = client is None

    def _client_or_new(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    def _prompt(self, request: CompletionRequest) -> str:
        parts = []
        for message in request.messages:
            parts.append(f"{message.role}: {message.content}")
        return "\n\n".join(parts)

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        mapping = {
            "model": request.model,
            "prompt": self._prompt(request),
            "temperature": "" if request.params.temperature is None else str(request.params.temperature),
            "max_tokens": "" if request.params.max_tokens is None else str(request.params.max_tokens),
            "effort": request.reasoning.effort or "",
        }
        if self.http.body_template:
            rendered = _render(self.http.body_template, mapping)
            if isinstance(rendered, dict):
                rendered.setdefault("messages", [m.model_dump() for m in request.messages])
                return rendered
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.params.temperature,
            "max_tokens": request.params.max_tokens,
        }
        if request.reasoning.effort:
            body["reasoning_effort"] = request.reasoning.effort
        if request.reasoning.enabled is not None:
            body["enable_thinking"] = request.reasoning.enabled
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        client = self._client_or_new()
        headers = {"content-type": "application/json", **self.http.headers, **self.config.extra_headers}
        key = require_api_key(self.config.api_key_env, required=False)
        if key and "authorization" not in {k.lower() for k in headers}:
            headers["authorization"] = f"Bearer {key}"
        started = now_ms()
        response = await request_with_retries(
            client,
            self.http.method,
            self.http.url,
            headers=headers,
            json_body=self.build_body(request),
            timeout_s=request.timeout_s,
            retries=self.retries,
            backoff_s=self.backoff_s,
        )
        text = response.text
        await response.aclose()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"content": text}
        content = lookup_path(data, self.http.content_path)
        if content is None:
            content = data.get("content") or data.get("text") or data.get("response") or text
        if not isinstance(content, str):
            content = json.dumps(content)
        reasoning = lookup_path(data, self.http.reasoning_path) if self.http.reasoning_path else None
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning)
        input_tokens = lookup_path(data, self.http.input_tokens_path) if self.http.input_tokens_path else None
        output_tokens = lookup_path(data, self.http.output_tokens_path) if self.http.output_tokens_path else None
        finish = lookup_path(data, self.http.finish_reason_path) if self.http.finish_reason_path else None
        estimated = False
        if input_tokens is None:
            input_tokens = estimate_message_tokens(request.messages)
            estimated = True
        if output_tokens is None:
            output_tokens = estimate_tokens(content)
            estimated = True
        if content is None:
            raise ProviderError(f"Could not find content at path {self.http.content_path}")
        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=str(finish) if finish is not None else None,
            usage=TokenUsage(
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                estimated=estimated,
            ),
            latency_ms=now_ms() - started,
            ttft_ms=None,
            raw={"keys": list(data) if isinstance(data, dict) else []},
            provider_notes=["generic HTTP adapter does not measure TTFT unless the runtime streams"],
        )

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
