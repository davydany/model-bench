"""Provider adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from model_bench.config import ModelConfig
from model_bench.types import CompletionRequest, CompletionResponse


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class Provider(ABC):
    """One adapter per backend. complete() is the only required method."""

    name: str

    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "base_url": self.config.base_url,
        }
