import pytest

from model_bench.scorers.impl import CodeExecScorer, ExactScorer, NumericScorer, RegexScorer
from model_bench.suites import SuiteItem
from model_bench.types import ChatMessage


def item(**kwargs) -> SuiteItem:
    base = {"id": "x", "messages": [ChatMessage(role="user", content="q")]}
    base.update(kwargs)
    return SuiteItem.model_validate(base)


@pytest.mark.asyncio
async def test_exact_regex_numeric():
    exact = await ExactScorer().score(item(expected="Paris"), "Paris", {})
    assert exact.passed
    regex = await RegexScorer().score(item(pattern=r"\b404\b"), "status 404", {})
    assert regex.passed
    numeric = await NumericScorer().score(item(expected=30, numeric_tolerance=0), "total 30", {})
    assert numeric.passed


@pytest.mark.asyncio
async def test_code_exec_passes_and_fails():
    scorer = CodeExecScorer()
    tests = "assert add(2, 3) == 5\n"
    ok = await scorer.score(item(tests=tests), "def add(a, b):\n    return a + b\n", {})
    assert ok.passed
    bad = await scorer.score(item(tests=tests), "def add(a, b):\n    return a - b\n", {})
    assert not bad.passed
