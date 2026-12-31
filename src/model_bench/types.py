"""Shared typed records for requests, responses, scores, and run items."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerationParams(BaseModel):
    temperature: float | None = 0.0
    max_tokens: int | None = 1024
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ReasoningConfig(BaseModel):
    """Provider-agnostic reasoning / thinking settings.

    Adapters map these onto each API. Unsupported fields are omitted and
    recorded on the response so a run stays honest about what was sent.
    """

    enabled: bool | None = None
    effort: str | None = None
    budget_tokens: int | None = None
    mode: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    params: GenerationParams = Field(default_factory=GenerationParams)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    stream: bool = True
    timeout_s: float = 120.0


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    estimated: bool = False


class CompletionResponse(BaseModel):
    content: str
    reasoning_content: str | None = None
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float
    ttft_ms: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
    provider_notes: list[str] = Field(default_factory=list)


class ScoreResult(BaseModel):
    passed: bool
    score: float
    scorer: str
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ItemResult(BaseModel):
    run_id: str
    model_id: str
    suite_id: str
    item_id: str
    category: str | None = None
    passed: bool | None = None
    score: float | None = None
    scorer: str | None = None
    failure_reason: str | None = None
    content: str = ""
    reasoning_content: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    tokens_estimated: bool = False
    latency_ms: float | None = None
    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    cost_usd: float | None = None
    cost_kind: str | None = None
    cached: bool = False
    error: str | None = None
    score_details: dict[str, Any] = Field(default_factory=dict)
