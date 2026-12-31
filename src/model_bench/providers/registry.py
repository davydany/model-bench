"""Construct a provider adapter from model config."""

from __future__ import annotations

import httpx

from model_bench.config import ModelConfig
from model_bench.providers.anthropic import AnthropicProvider
from model_bench.providers.base import Provider
from model_bench.providers.google import GoogleProvider
from model_bench.providers.http_generic import HttpProvider
from model_bench.providers.mock import MockProvider
from model_bench.providers.openai_compat import (
    LocalOpenAIProvider,
    OpenAIProvider,
    XAIProvider,
)
from model_bench.providers.subprocess_provider import SubprocessProvider


def build_provider(
    config: ModelConfig,
    *,
    retries: int = 4,
    backoff_s: float = 1.0,
    client: httpx.AsyncClient | None = None,
) -> Provider:
    kwargs = {"retries": retries, "backoff_s": backoff_s, "client": client}
    if config.provider == "anthropic":
        if not config.api_key_env:
            config.api_key_env = "ANTHROPIC_API_KEY"
        return AnthropicProvider(config, **kwargs)
    if config.provider == "openai":
        if not config.api_key_env:
            config.api_key_env = "OPENAI_API_KEY"
        return OpenAIProvider(config, **kwargs)
    if config.provider == "google":
        if not config.api_key_env:
            config.api_key_env = "GOOGLE_API_KEY"
        return GoogleProvider(config, **kwargs)
    if config.provider == "xai":
        if not config.api_key_env:
            config.api_key_env = "XAI_API_KEY"
        return XAIProvider(config, **kwargs)
    if config.provider == "openai_compatible":
        if not config.api_key_env:
            config.api_key_env = "LOCAL_API_KEY"
        return LocalOpenAIProvider(config, **kwargs)
    if config.provider == "http":
        return HttpProvider(config, **kwargs)
    if config.provider == "subprocess":
        return SubprocessProvider(config)
    if config.provider == "mock":
        return MockProvider(config)
    raise ValueError(f"Unknown provider: {config.provider}")
