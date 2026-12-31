"""Capture a reproducibility snapshot of the machine and runtime."""

from __future__ import annotations

import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_bench import __version__
from model_bench.config import BenchConfig


def _cpu_brand() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") or line.lower().startswith("cpu model"):
                return line.split(":", 1)[-1].strip()
    brand = platform.processor()
    return brand or None


def _memory_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / 1024 / 1024, 2)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError, AttributeError):
        return None


def capture_snapshot(config: BenchConfig) -> dict[str, Any]:
    uname = platform.uname()
    models = []
    for model in config.models:
        models.append(
            {
                "id": model.id,
                "provider": model.provider,
                "model": model.model,
                "base_url": model.base_url,
                "params": model.params.model_dump(),
                "reasoning": model.reasoning.model_dump(),
                "cost_kind": model.cost_kind,
                "local_cost": model.local_cost.model_dump() if model.local_cost else None,
            }
        )
    return {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "model_bench_version": __version__,
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "os_name": uname.system,
        "os_release": uname.release,
        "os_version": uname.version,
        "machine": uname.machine,
        "processor": uname.processor or _cpu_brand(),
        "cpu_brand": _cpu_brand(),
        "cpu_count": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "hostname": uname.node,
        "seed": config.run.seed,
        "concurrency": config.run.concurrency,
        "models": models,
        "suites": [ref.id for ref in config.suite_refs()],
        "pricing_file": config.pricing_file,
    }
