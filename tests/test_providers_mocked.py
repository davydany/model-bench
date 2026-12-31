import json

import httpx
import pytest

from model_bench.config import ModelConfig
from model_bench.providers.anthropic import AnthropicProvider
from model_bench.providers.openai_compat import OpenAIProvider
from model_bench.types import ChatMessage, CompletionRequest, GenerationParams


def _request() -> CompletionRequest:
    return CompletionRequest(
        model="demo",
        messages=[ChatMessage(role="user", content="hi")],
        params=GenerationParams(temperature=0, max_tokens=16),
        stream=False,
    )


@pytest.mark.asyncio
async def test_openai_adapter_reads_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        body = {
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    cfg = ModelConfig(id="o", provider="openai", model="gpt-test", api_key_env="OPENAI_API_KEY")
    provider = OpenAIProvider(cfg, client=client, retries=0)
    resp = await provider.complete(_request())
    await client.aclose()
    assert resp.content == "hello"
    assert resp.usage.input_tokens == 3
    assert resp.usage.output_tokens == 1


@pytest.mark.asyncio
async def test_anthropic_adapter_extracts_text(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "claude-test"
        assert request.headers["x-api-key"] == "anth-key"
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 8, "output_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        id="c", provider="anthropic", model="claude-test", api_key_env="ANTHROPIC_API_KEY", stream=False
    )
    provider = AnthropicProvider(cfg, client=client, retries=0)
    req = _request()
    req.model = "claude-test"
    resp = await provider.complete(req)
    await client.aclose()
    assert resp.content == "ok"
    assert resp.usage.output_tokens == 2


@pytest.mark.asyncio
async def test_openai_retries_on_429(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "retry-ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(id="o", provider="openai", model="gpt-test", api_key_env="OPENAI_API_KEY")
    provider = OpenAIProvider(cfg, client=client, retries=2, backoff_s=0.0)
    resp = await provider.complete(_request())
    await client.aclose()
    assert resp.content == "retry-ok"
    assert calls["n"] == 2
