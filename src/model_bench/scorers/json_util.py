"""JSON extraction and value comparison used by the json_match scorer."""

from __future__ import annotations

import json
import re
from typing import Any

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def is_strict_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text or not text.strip():
        return None
    candidates = [text.strip()]
    for match in FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def values_equal(got: Any, expected: Any, *, numeric_equal: bool = True) -> bool:
    if numeric_equal and _is_number(got) and _is_number(expected):
        return float(got) == float(expected)
    if isinstance(expected, dict) and isinstance(got, dict):
        if set(expected) - set(got):
            return False
        return all(values_equal(got[k], expected[k], numeric_equal=numeric_equal) for k in expected)
    if isinstance(expected, list) and isinstance(got, list):
        if len(got) != len(expected):
            return False
        return all(
            values_equal(g, e, numeric_equal=numeric_equal) for g, e in zip(got, expected, strict=True)
        )
    return got == expected


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
