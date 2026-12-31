"""Eval runner: concurrency, cache, resume, dry-run, scoring."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_bench.cache import ResponseCache, cache_key, load_completed_keys
from model_bench.config import BenchConfig, ModelConfig
from model_bench.cost import item_cost_usd
from model_bench.pricing import PricingTable, load_pricing
from model_bench.providers.base import Provider
from model_bench.providers.mock import MockProvider
from model_bench.providers.registry import build_provider
from model_bench.scorers.registry import get_scorer
from model_bench.snapshot import capture_snapshot
from model_bench.suites import Suite, SuiteItem, load_suites
from model_bench.tokens import estimate_message_tokens
from model_bench.types import (
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    GenerationParams,
    ItemResult,
)


class RateGate:
    def __init__(self, requests_per_minute: float | None):
        self.interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        if self.interval <= 0:
            return
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            delay = self._next - now
            if delay > 0:
                await asyncio.sleep(delay)
            self._next = loop.time() + self.interval


def _params_for(model: ModelConfig, item: SuiteItem, seed: int | None) -> GenerationParams:
    params = model.params.model_copy(deep=True)
    if item.max_tokens is not None:
        params.max_tokens = item.max_tokens
    if params.seed is None and seed is not None:
        params.seed = seed
    return params


def _oracle_from_suites(loaded: list[tuple[Suite, list[SuiteItem]]]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for _suite, items in loaded:
        for item in items:
            user = next((m.content for m in item.messages if m.role == "user"), "")
            if item.expected_tool_only:
                mapping[user] = {"tool": item.expected_tool_only, "arguments": {"reason": "mock"}}
            elif item.expected is not None:
                mapping[user] = item.expected
            elif item.pattern:
                mapping[user] = str(item.expected or "ok")
    return mapping


def estimate_dry_run(
    config: BenchConfig,
    pricing: PricingTable,
    loaded: list[tuple[Suite, list[SuiteItem]]],
) -> dict[str, Any]:
    rows = []
    total_cost = 0.0
    unknown = False
    assumed_output = 256
    for model in config.models:
        for suite, items in loaded:
            in_tokens = 0
            out_tokens = 0
            for item in items:
                in_tokens += estimate_message_tokens(item.messages)
                cap = item.max_tokens or model.params.max_tokens or assumed_output
                out_tokens += min(assumed_output, cap)
            # Local cost needs a time estimate; dry-run uses a placeholder of 0
            # and reports token estimates instead of inventing latency.
            cost, kind = item_cost_usd(
                model,
                pricing,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                latency_ms=0.0,
            )
            if cost is None:
                unknown = True
            else:
                total_cost += cost
            rows.append(
                {
                    "model_id": model.id,
                    "suite_id": suite.id,
                    "items": len(items),
                    "est_input_tokens": in_tokens,
                    "est_output_tokens": out_tokens,
                    "est_cost_usd": cost,
                    "cost_kind": kind,
                }
            )
    return {
        "dry_run": True,
        "assumed_output_tokens_per_item": assumed_output,
        "rows": rows,
        "total_est_cost_usd": None if unknown and total_cost == 0 else total_cost,
        "pricing_version": pricing.version,
        "pricing_last_checked": pricing.last_checked,
        "notes": [
            "Token counts are character-based estimates, not tokenizer counts.",
            "Output tokens assume min(256, max_tokens) per item.",
            "Local electricity cost is omitted in dry-run because latency is unknown.",
            "No provider calls were made.",
        ],
    }


async def run_benchmark(
    config: BenchConfig,
    *,
    dry_run: bool = False,
    resume_dir: Path | None = None,
    providers: dict[str, Provider] | None = None,
) -> Path:
    pricing = load_pricing(config.pricing_file)
    loaded = load_suites(config.suite_refs(), config.suites_dir)
    if dry_run:
        estimate = estimate_dry_run(config, pricing, loaded)
        print(json.dumps(estimate, indent=2))
        return Path(".")

    run_id = resume_dir.name if resume_dir else datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    out_dir = resume_dir or Path(config.run.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    snapshot = capture_snapshot(config)
    snapshot["run_id"] = run_id
    snapshot["pricing_version"] = pricing.version
    snapshot["pricing_last_checked"] = pricing.last_checked
    (out_dir / "env_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")

    cache = ResponseCache(config.run.cache_dir, enabled=config.run.cache)
    completed = load_completed_keys(results_path) if config.run.resume else set()
    oracle = _oracle_from_suites(loaded)

    built: dict[str, Provider] = {}
    if providers:
        built.update(providers)
    for model in config.models:
        if model.id not in built:
            built[model.id] = build_provider(
                model, retries=config.run.retries, backoff_s=config.run.retry_backoff_s
            )
        provider = built[model.id]
        if isinstance(provider, MockProvider):
            provider.set_oracle(oracle)

    judge_complete = None
    if config.judge:
        judge_model = next((m for m in config.models if m.id == config.judge.model_id), None)
        if judge_model is None:
            raise RuntimeError(f"Judge model_id '{config.judge.model_id}' is not in models")
        judge_provider = built[judge_model.id]

        async def judge_complete(prompt: str) -> str:  # noqa: F811
            req = CompletionRequest(
                model=judge_model.model,
                messages=[ChatMessage(role="user", content=prompt)],
                params=judge_model.params,
                reasoning=judge_model.reasoning,
                stream=False,
                timeout_s=judge_model.timeout_s,
            )
            resp = await judge_provider.complete(req)
            return resp.content

    write_lock = asyncio.Lock()
    semaphores = {
        model.id: asyncio.Semaphore(model.max_concurrency or config.run.concurrency)
        for model in config.models
    }
    gates = {model.id: RateGate(model.requests_per_minute) for model in config.models}

    async def handle(model: ModelConfig, suite: Suite, item: SuiteItem) -> None:
        key = (model.id, suite.id, item.id)
        if key in completed:
            return
        provider = built[model.id]
        params = _params_for(model, item, config.run.seed)
        request = CompletionRequest(
            model=model.model,
            messages=item.messages,
            params=params,
            reasoning=model.reasoning,
            stream=config.run.stream and model.stream,
            timeout_s=model.timeout_s,
        )
        cached = False
        response: CompletionResponse | None = None
        error: str | None = None
        ck = cache_key(model.id, request)
        cached_resp = cache.get(ck)
        async with semaphores[model.id]:
            await gates[model.id].wait()
            if cached_resp is not None:
                response = cached_resp
                cached = True
            else:
                try:
                    response = await provider.complete(request)
                    cache.put(ck, response)
                except Exception as exc:  # noqa: BLE001 — item errors are recorded, run continues
                    error = str(exc)

        result = ItemResult(
            run_id=run_id,
            model_id=model.id,
            suite_id=suite.id,
            item_id=item.id,
            category=item.category,
            cached=cached,
            error=error,
        )
        if response is not None:
            scorer_name = item.scorer or suite.defaults.get("scorer") or "exact"
            scorer = get_scorer(scorer_name)
            score = await scorer.score(
                item,
                response.content,
                {
                    "suite_defaults": suite.defaults,
                    "judge_complete": judge_complete,
                    "default_rubric": config.judge.rubric if config.judge else None,
                },
            )
            out_tokens = response.usage.output_tokens
            tps = None
            if out_tokens and response.latency_ms:
                tps = out_tokens / (response.latency_ms / 1000.0)
            cost, cost_kind = item_cost_usd(
                model,
                pricing,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_ms=response.latency_ms,
            )
            result.passed = score.passed
            result.score = score.score
            result.scorer = score.scorer
            result.failure_reason = score.reason
            result.content = response.content
            result.reasoning_content = response.reasoning_content
            result.finish_reason = response.finish_reason
            result.input_tokens = response.usage.input_tokens
            result.output_tokens = response.usage.output_tokens
            result.reasoning_tokens = response.usage.reasoning_tokens
            result.tokens_estimated = response.usage.estimated
            result.latency_ms = response.latency_ms
            result.ttft_ms = response.ttft_ms
            result.tokens_per_sec = tps
            result.cost_usd = cost
            result.cost_kind = cost_kind
            result.score_details = score.details

        async with write_lock:
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(result.model_dump_json() + "\n")

    tasks = [
        handle(model, suite, item)
        for model in config.models
        for suite, items in loaded
        for item in items
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for provider in built.values():
            await provider.aclose()

    summary = summarize_results(results_path)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_dir


def load_results(path: Path) -> list[dict[str, Any]]:
    jsonl = path if path.suffix == ".jsonl" else path / "results.jsonl"
    rows = []
    with jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def summarize_results(path: Path) -> dict[str, Any]:
    rows = load_results(path)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model_id"], row["suite_id"])].append(row)
    summaries = []
    for (model_id, suite_id), items in grouped.items():
        scored = [r for r in items if r.get("error") is None]
        n = len(items)
        passed = sum(1 for r in scored if r.get("passed"))
        scores = [float(r["score"]) for r in scored if r.get("score") is not None]
        latencies = [float(r["latency_ms"]) for r in scored if r.get("latency_ms") is not None]
        ttfts = [float(r["ttft_ms"]) for r in scored if r.get("ttft_ms") is not None]
        tps = [float(r["tokens_per_sec"]) for r in scored if r.get("tokens_per_sec") is not None]
        costs = [float(r["cost_usd"]) for r in scored if r.get("cost_usd") is not None]
        summaries.append(
            {
                "model_id": model_id,
                "suite_id": suite_id,
                "n": n,
                "errors": sum(1 for r in items if r.get("error")),
                "passed": passed,
                "accuracy": (passed / len(scored)) if scored else 0.0,
                "mean_score": (sum(scores) / len(scores)) if scores else 0.0,
                "median_latency_ms": _median(latencies),
                "median_ttft_ms": _median(ttfts),
                "median_tokens_per_sec": _median(tps),
                "total_cost_usd": sum(costs) if costs else 0.0,
                "mean_cost_usd": (sum(costs) / len(costs)) if costs else 0.0,
                "input_tokens": sum(int(r["input_tokens"] or 0) for r in scored),
                "output_tokens": sum(int(r["output_tokens"] or 0) for r in scored),
            }
        )
    return {"groups": summaries, "n_items": len(rows)}
