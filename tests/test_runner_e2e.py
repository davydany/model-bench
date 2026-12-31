import json
from pathlib import Path

import pytest

from model_bench.cli import main
from model_bench.config import load_config
from model_bench.report import write_report
from model_bench.runner import run_benchmark


@pytest.mark.asyncio
async def test_mock_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(Path.cwd())
    cfg = load_config("configs/example.yaml")
    cfg.run.output_dir = str(tmp_path / "results")
    cfg.run.cache_dir = str(tmp_path / "cache")
    cfg.run.concurrency = 4
    out = await run_benchmark(cfg)
    results = (out / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert results
    rows = [json.loads(line) for line in results]
    accurate = [r for r in rows if r["model_id"] == "mock-accurate" and r["suite_id"] == "engineering_eval_v1"]
    assert accurate
    assert all(r["passed"] for r in accurate)
    report = write_report(out, example=True)
    text = report.read_text(encoding="utf-8")
    assert "Example data" in text
    assert (out / "charts" / "accuracy_vs_cost.png").exists()
    assert (out / "env_snapshot.json").exists()

    # Resume should not duplicate items.
    before = len(results)
    await run_benchmark(cfg, resume_dir=out)
    after = (out / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(after) == before


def test_cli_dry_run(capsys):
    code = main(["run", "--config", "configs/example.yaml", "--dry-run"])
    assert code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["dry_run"] is True
    assert payload["rows"]
