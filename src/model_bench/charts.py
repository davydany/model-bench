"""Neutral charts for blog-ready reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1f2933"
MUTED = "#52606d"
GRID = "#e4e7eb"
ACCENT = "#3d5a80"
POINT = "#9b2226"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.size": 10,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _scatter(
    groups: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
    path: Path,
    *,
    x_scale: float = 1.0,
) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    for group in groups:
        x = group.get(x_key)
        y = group.get(y_key)
        if x is None or y is None:
            continue
        ax.scatter(float(x) / x_scale, float(y), s=46, color=ACCENT, zorder=3)
        ax.annotate(
            group["model_id"],
            (float(x) / x_scale, float(y)),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color=MUTED,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_charts(summary: dict[str, Any], out_dir: Path, *, example: bool = False) -> list[Path]:
    groups = summary.get("groups") or []
    suffix = " (example data)" if example else ""
    paths = [
        _scatter(
            groups,
            "total_cost_usd",
            "accuracy",
            "Total cost (USD)",
            "Accuracy",
            f"Accuracy vs. cost{suffix}",
            out_dir / "accuracy_vs_cost.png",
        ),
        _scatter(
            groups,
            "median_latency_ms",
            "accuracy",
            "Median latency (s)",
            "Accuracy",
            f"Accuracy vs. latency{suffix}",
            out_dir / "accuracy_vs_latency.png",
            x_scale=1000.0,
        ),
    ]
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    labels = []
    values = []
    for group in groups:
        tps = group.get("median_tokens_per_sec")
        if tps is None:
            continue
        labels.append(f"{group['model_id']}\n{group['suite_id']}")
        values.append(float(tps))
    if labels:
        ax.bar(range(len(labels)), values, color=ACCENT)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Median tokens / sec")
    ax.set_title(f"Generation speed{suffix}")
    fig.tight_layout()
    speed_path = out_dir / "tokens_per_sec.png"
    fig.savefig(speed_path)
    plt.close(fig)
    paths.append(speed_path)
    return paths
