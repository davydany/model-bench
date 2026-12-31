"""Markdown reports and side-by-side comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_bench.charts import write_charts
from model_bench.runner import summarize_results


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(
    summary: dict[str, Any],
    *,
    title: str,
    example: bool = False,
    chart_relpaths: list[str] | None = None,
    snapshot: dict[str, Any] | None = None,
) -> str:
    lines = [f"# {title}", ""]
    if example:
        lines += [
            "> **Example data.** These numbers come from the mock provider or a checked-in fixture.",
            "> They are not measurements of any real model.",
            "",
        ]
    lines += [
        "| Model | Suite | N | Passed | Accuracy | Mean score | Median latency (ms) | Median TTFT (ms) | Median tok/s | Total cost (USD) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in summary.get("groups") or []:
        lines.append(
            "| {model} | {suite} | {n} | {passed} | {acc} | {score} | {lat} | {ttft} | {tps} | {cost} |".format(
                model=group["model_id"],
                suite=group["suite_id"],
                n=group["n"],
                passed=group["passed"],
                acc=_fmt(group["accuracy"], 3),
                score=_fmt(group["mean_score"], 3),
                lat=_fmt(group["median_latency_ms"], 1),
                ttft=_fmt(group["median_ttft_ms"], 1),
                tps=_fmt(group["median_tokens_per_sec"], 2),
                cost=_fmt(group["total_cost_usd"], 6),
            )
        )
    lines.append("")
    if chart_relpaths:
        lines.append("## Charts")
        lines.append("")
        for rel in chart_relpaths:
            lines.append(f"![{Path(rel).stem}]({rel})")
            lines.append("")
    if snapshot:
        lines += [
            "## Environment snapshot",
            "",
            f"- OS: {snapshot.get('os_name')} {snapshot.get('os_release')}",
            f"- Machine: {snapshot.get('machine')} / {snapshot.get('cpu_brand') or snapshot.get('processor')}",
            f"- Python: {snapshot.get('python_version')}",
            f"- Seed: {snapshot.get('seed')}",
            f"- Pricing table: {snapshot.get('pricing_version')} (last checked {snapshot.get('pricing_last_checked')})",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Accuracy is the fraction of items that fully passed the suite scorer.",
        "- Mean score includes partial credit when a scorer reports it (for example JSON field match).",
        "- API cost uses the versioned pricing table. Local cost is an electricity estimate from configured watts and wall time.",
        "- Token counts come from the provider when available; otherwise they are estimated.",
        "",
    ]
    return "\n".join(lines)


def write_report(run_dir: Path, *, example: bool = False) -> Path:
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = summarize_results(run_dir)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    snapshot = None
    snap_path = run_dir / "env_snapshot.json"
    if snap_path.exists():
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    charts = write_charts(summary, run_dir / "charts", example=example)
    rels = [str(Path("charts") / p.name) for p in charts]
    markdown = render_markdown(
        summary,
        title=f"model-bench report: {run_dir.name}",
        example=example,
        chart_relpaths=rels,
        snapshot=snapshot,
    )
    out = run_dir / "report.md"
    out.write_text(markdown, encoding="utf-8")
    return out


def compare_runs(run_dirs: list[Path], out_path: Path | None = None) -> str:
    groups = []
    for run_dir in run_dirs:
        summary_path = Path(run_dir) / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            summary = summarize_results(Path(run_dir))
        for group in summary.get("groups") or []:
            labeled = dict(group)
            labeled["model_id"] = f"{Path(run_dir).name}:{group['model_id']}"
            groups.append(labeled)
    markdown = render_markdown(
        {"groups": groups},
        title="model-bench comparison",
        example=False,
    )
    if out_path:
        out_path.write_text(markdown, encoding="utf-8")
    return markdown
