import json
from pathlib import Path

import pytest
import yaml

from model_bench.scorers.impl import JsonMatchScorer
from model_bench.scorers.json_util import values_equal
from model_bench.suites import SuiteItem, load_suite
from model_bench.types import ChatMessage


def _item(**kwargs) -> SuiteItem:
    defaults = {
        "id": "t",
        "messages": [ChatMessage(role="user", content="q")],
        "scorer": "json_match",
    }
    defaults.update(kwargs)
    return SuiteItem.model_validate(defaults)


@pytest.mark.asyncio
async def test_numeric_values_compare_equal():
    assert values_equal(211.0, 211)
    scorer = JsonMatchScorer()
    item = _item(expected={"subtotal": 211, "tax": 14.77})
    result = await scorer.score(
        item,
        json.dumps({"subtotal": 211.0, "tax": 14.77}),
        {"suite_defaults": {"numeric_equal": True, "extract_json": True}},
    )
    assert result.passed
    assert result.score == 1.0


@pytest.mark.asyncio
async def test_partial_credit_and_tool_only():
    scorer = JsonMatchScorer()
    item = _item(expected={"allowed": 7, "rejected": 2, "remaining_tokens": 0})
    result = await scorer.score(
        item,
        '{"allowed": 5, "rejected": 4, "remaining_tokens": 0}',
        {"suite_defaults": {}},
    )
    assert not result.passed
    assert result.score == pytest.approx(1 / 3, abs=1e-4)

    refusal = _item(expected_tool_only="none")
    ok = await scorer.score(
        refusal,
        '{"tool": "none", "arguments": {"reason": "missing start"}}',
        {"suite_defaults": {}},
    )
    assert ok.passed


@pytest.mark.asyncio
async def test_accepted_alternatives_v12():
    suite = load_suite(Path("suites/engineering_eval_v1.yaml"))
    item = next(i for i in suite.items if i.id == "json_02_migration_plan")
    scorer = JsonMatchScorer()
    payload = dict(item.expected)
    payload["source_version"] = "PostgreSQL 13.14"
    payload["target_version"] = "PostgreSQL 16.4"
    result = await scorer.score(item, json.dumps(payload), {"suite_defaults": suite.defaults})
    assert result.passed


def test_engineering_suite_has_24_items_and_hard_subset():
    suite = load_suite(Path("suites/engineering_eval_v1.yaml"))
    assert suite.version == "1.2"
    assert len(suite.items) == 24
    hard = {i.id for i in suite.items if i.stratified_subset}
    published_n8 = {
        "json_01_invoice_totals",
        "json_04_inventory_reorder",
        "tool_03_tz_rollover",
        "tool_05_missing_param_refusal",
        "logic_01_deploy_order",
        "logic_02_token_bucket",
        "bug_02_python_rate_limit",
        "bug_04_left_join_where",
    }
    assert published_n8 <= hard


def test_practical_and_speed_suites_load():
    practical = load_suite(Path("suites/practical_eval.yaml"))
    speed = load_suite(Path("suites/speed_prompts.yaml"))
    starter = load_suite(Path("suites/starter.yaml"))
    assert len(practical.items) == 12
    assert speed.items[0].id == "eng_hashtable_256"
    assert speed.items[0].max_tokens == 256
    assert {i.scorer for i in starter.items} >= {"regex", "numeric", "code_exec", "llm_judge"}
    # YAML dump should still parse
    yaml.safe_load(Path("suites/practical_eval.yaml").read_text())
