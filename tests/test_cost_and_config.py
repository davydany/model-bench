from pathlib import Path

from model_bench.config import LocalCostConfig, load_config
from model_bench.cost import api_cost_usd, local_cost_usd
from model_bench.pricing import load_pricing


def test_example_config_loads():
    cfg = load_config("configs/example.yaml")
    assert cfg.models[0].provider == "mock"
    assert Path(cfg.pricing_file).exists()
    assert Path(cfg.suites_dir).exists()


def test_api_and_local_cost():
    assert api_cost_usd(1_000_000, 1_000_000, 2.0, 10.0) == 12.0
    local = LocalCostConfig(watts=30, electricity_usd_per_kwh=0.16)
    # 30 W for 1 hour = 0.03 kWh * 0.16 = 0.0048
    cost = local_cost_usd(3_600_000, local)
    assert abs(cost - 0.0048) < 1e-9


def test_pricing_table_has_last_checked():
    table = load_pricing("pricing/pricing.yaml")
    assert table.last_checked
    price = table.lookup("anthropic", "claude-sonnet-5-6")
    assert price.input_per_million == 2.0
    missing = table.lookup("anthropic", "does-not-exist")
    assert missing.input_per_million is None
