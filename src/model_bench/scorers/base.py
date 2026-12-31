from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from model_bench.suites import SuiteItem
from model_bench.types import ScoreResult


class Scorer(ABC):
    name: str

    @abstractmethod
    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        raise NotImplementedError
