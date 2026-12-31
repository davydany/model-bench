"""Built-in scorers."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from model_bench.scorers.base import Scorer
from model_bench.scorers.json_util import extract_json_object, is_strict_json, values_equal
from model_bench.suites import SuiteItem
from model_bench.types import ScoreResult


class ExactScorer(Scorer):
    name = "exact"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        expected = "" if item.expected is None else str(item.expected)
        got = output.strip()
        passed = got == expected.strip()
        return ScoreResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            scorer=self.name,
            reason=None if passed else "exact_mismatch",
        )


class RegexScorer(Scorer):
    name = "regex"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        pattern = item.pattern or (str(item.expected) if item.expected is not None else "")
        matched = re.search(pattern, output, flags=re.IGNORECASE | re.DOTALL) is not None
        return ScoreResult(
            passed=matched,
            score=1.0 if matched else 0.0,
            scorer=self.name,
            reason=None if matched else "regex_mismatch",
            details={"pattern": pattern},
        )


class NumericScorer(Scorer):
    name = "numeric"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", output.replace(",", ""))
        if not numbers:
            return ScoreResult(passed=False, score=0.0, scorer=self.name, reason="no_number")
        got = float(numbers[-1])
        expected = float(item.expected)
        tol = item.numeric_tolerance if item.numeric_tolerance is not None else 0.0
        passed = abs(got - expected) <= tol
        return ScoreResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            scorer=self.name,
            reason=None if passed else f"numeric_mismatch(got={got},exp={expected},tol={tol})",
            details={"got": got, "expected": expected, "tolerance": tol},
        )


class JsonMatchScorer(Scorer):
    """Field-level JSON match used by the engineering and practical suites.

    Scoring follows the published grader:
    - parse a JSON object from the response
    - compare numbers by value (211 == 211.0)
    - extra keys are ignored
    - nested objects/lists must match expected structure
    - accepted_alternatives allow listed equivalent strings
    - expected_tool_only checks only the tool field
    - partial score is matched top-level fields / expected fields
    """

    name = "json_match"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        defaults = context.get("suite_defaults") or {}
        numeric_equal = bool(defaults.get("numeric_equal", True))
        strict = is_strict_json(output)
        parsed = extract_json_object(output) if defaults.get("extract_json", True) else (
            json.loads(output) if strict else None
        )
        details: dict[str, Any] = {"strict_json": strict}
        if parsed is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                reason="invalid_or_missing_json",
                details=details,
            )
        if item.expected_tool_only is not None:
            got_tool = parsed.get("tool")
            passed = got_tool == item.expected_tool_only
            return ScoreResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                scorer=self.name,
                reason=None if passed else f"tool_mismatch(got={got_tool!r},exp={item.expected_tool_only!r})",
                details=details,
            )
        expected = item.expected
        if not isinstance(expected, dict):
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                reason="suite_expected_is_not_object",
                details=details,
            )
        alternatives = item.accepted_alternatives or {}
        mismatches: list[str] = []
        matched = 0
        for key, exp_value in expected.items():
            if key not in parsed:
                mismatches.append(f"missing:{key}")
                continue
            got_value = parsed[key]
            ok = values_equal(got_value, exp_value, numeric_equal=numeric_equal)
            if not ok and key in alternatives:
                ok = any(values_equal(got_value, alt, numeric_equal=numeric_equal) for alt in alternatives[key])
            if ok:
                matched += 1
            else:
                mismatches.append(f"mismatch:{key}(got={got_value!r},exp={exp_value!r})")
        total = max(1, len(expected))
        score = matched / total
        passed = matched == len(expected)
        return ScoreResult(
            passed=passed,
            score=round(score, 4),
            scorer=self.name,
            reason=None if passed else "; ".join(mismatches),
            details=details,
        )


class ThroughputScorer(Scorer):
    name = "throughput"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        nonempty = bool(output.strip())
        return ScoreResult(
            passed=nonempty,
            score=1.0 if nonempty else 0.0,
            scorer=self.name,
            reason=None if nonempty else "empty_output",
            details={"note": "speed items record throughput; pass means a nonempty completion"},
        )


class CodeExecScorer(Scorer):
    """Run model-produced Python against unit tests in a subprocess.

    This is a convenience check, not a security sandbox. Suites should only
    include trusted test code.
    """

    name = "code_exec"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        tests = item.tests
        if not tests:
            return ScoreResult(passed=False, score=0.0, scorer=self.name, reason="missing_tests")
        code = _extract_python(output)
        timeout_s = float(context.get("code_timeout_s") or 5.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            path.write_text(code + "\n\n" + tests, encoding="utf-8")
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmp,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            except TimeoutError:
                proc.kill()
                return ScoreResult(passed=False, score=0.0, scorer=self.name, reason="timeout")
        passed = proc.returncode == 0
        return ScoreResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            scorer=self.name,
            reason=None if passed else (stderr.decode("utf-8", errors="replace")[-400:] or "tests_failed"),
            details={"stdout": stdout.decode("utf-8", errors="replace")[-400:]},
        )


class LlmJudgeScorer(Scorer):
    name = "llm_judge"

    async def score(self, item: SuiteItem, output: str, context: dict[str, Any]) -> ScoreResult:
        judge = context.get("judge_complete")
        if judge is None:
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                reason="no_judge_configured",
            )
        rubric = item.rubric or context.get("default_rubric") or (
            "Score the answer from 0 to 1. Reply with JSON {\"score\": number, \"reason\": string}."
        )
        user_prompt = next((m.content for m in item.messages if m.role == "user"), "")
        prompt = (
            f"You are grading an eval item.\nRubric:\n{rubric}\n\n"
            f"Question:\n{user_prompt}\n\nCandidate answer:\n{output}\n"
        )
        raw = await judge(prompt)
        parsed = extract_json_object(raw) or {}
        try:
            score = float(parsed.get("score"))
        except (TypeError, ValueError):
            return ScoreResult(
                passed=False,
                score=0.0,
                scorer=self.name,
                reason="judge_unparseable",
                details={"judge_raw": raw[:500]},
            )
        score = max(0.0, min(1.0, score))
        return ScoreResult(
            passed=score >= 0.5,
            score=score,
            scorer=self.name,
            reason=parsed.get("reason"),
            details={"judge_raw": raw[:500]},
        )


def _extract_python(output: str) -> str:
    fence = re.search(r"```(?:python)?\s*(.*?)```", output, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return output.strip()
