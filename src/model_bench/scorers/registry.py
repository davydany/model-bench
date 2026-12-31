from __future__ import annotations

from model_bench.scorers.base import Scorer
from model_bench.scorers.impl import (
    CodeExecScorer,
    ExactScorer,
    JsonMatchScorer,
    LlmJudgeScorer,
    NumericScorer,
    RegexScorer,
    ThroughputScorer,
)

_REGISTRY: dict[str, Scorer] = {
    "exact": ExactScorer(),
    "regex": RegexScorer(),
    "numeric": NumericScorer(),
    "json_match": JsonMatchScorer(),
    "throughput": ThroughputScorer(),
    "code_exec": CodeExecScorer(),
    "llm_judge": LlmJudgeScorer(),
}


def get_scorer(name: str) -> Scorer:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown scorer '{name}'. Known: {known}") from exc


def register_scorer(scorer: Scorer) -> None:
    _REGISTRY[scorer.name] = scorer


def available_scorers() -> list[str]:
    return sorted(_REGISTRY)
