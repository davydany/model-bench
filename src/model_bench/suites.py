"""Load eval suites from YAML or JSON data files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from model_bench.config import SuiteRef
from model_bench.types import ChatMessage


class SuiteItem(BaseModel):
    id: str
    messages: list[ChatMessage]
    category: str | None = None
    scorer: str | None = None
    expected: Any = None
    expected_tool_only: str | None = None
    accepted_alternatives: dict[str, list[Any]] | None = None
    pattern: str | None = None
    numeric_tolerance: float | None = None
    tests: str | None = None
    rubric: str | None = None
    max_tokens: int | None = None
    stratified_subset: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Suite(BaseModel):
    id: str
    version: str = "1.0"
    description: str = ""
    source: str | None = None
    defaults: dict[str, Any] = Field(default_factory=dict)
    items: list[SuiteItem]


def _read_suite_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Suite file must be a mapping: {path}")
    return data


def resolve_suite_path(ref: SuiteRef, suites_dir: Path) -> Path:
    if ref.path:
        path = Path(ref.path)
        if not path.is_absolute():
            path = (suites_dir / path).resolve() if not path.exists() else path.resolve()
        return path
    for suffix in (".yaml", ".yml", ".json"):
        candidate = suites_dir / f"{ref.id}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Suite '{ref.id}' not found in {suites_dir}")


def load_suite(path: Path) -> Suite:
    data = _read_suite_file(path)
    if "id" not in data and "name" in data:
        data["id"] = data["name"]
    if "items" not in data and "tasks" in data:
        data["items"] = data["tasks"]
    if "items" not in data and "prompts" in data:
        data["items"] = data["prompts"]
    return Suite.model_validate(data)


def filter_items(suite: Suite, ref: SuiteRef) -> list[SuiteItem]:
    items = list(suite.items)
    if ref.item_ids:
        wanted = set(ref.item_ids)
        items = [item for item in items if item.id in wanted]
    if ref.categories:
        cats = set(ref.categories)
        items = [item for item in items if item.category in cats]
    if ref.stratified_subset is True:
        items = [item for item in items if item.stratified_subset]
    if ref.limit is not None:
        items = items[: ref.limit]
    return items


def load_suites(refs: list[SuiteRef], suites_dir: str | Path) -> list[tuple[Suite, list[SuiteItem]]]:
    directory = Path(suites_dir)
    loaded: list[tuple[Suite, list[SuiteItem]]] = []
    for ref in refs:
        suite = load_suite(resolve_suite_path(ref, directory))
        loaded.append((suite, filter_items(suite, ref)))
    return loaded
