"""API token cost and local electricity / amortization estimates."""

from __future__ import annotations

from model_bench.config import LocalCostConfig, ModelConfig
from model_bench.pricing import PricingTable


def api_cost_usd(
    input_tokens: int | None,
    output_tokens: int | None,
    input_per_million: float | None,
    output_per_million: float | None,
) -> float | None:
    if input_per_million is None or output_per_million is None:
        return None
    inn = input_tokens or 0
    out = output_tokens or 0
    return (inn / 1_000_000) * input_per_million + (out / 1_000_000) * output_per_million


def local_cost_usd(latency_ms: float | None, local: LocalCostConfig) -> float:
    """Estimate local inference cost from wall time.

    energy_kwh = watts * hours / 1000
    electricity = energy_kwh * usd_per_kwh
    amortization = hardware_usd / lifetime_hours * hours   (optional)
    """
    hours = (latency_ms or 0.0) / 1000.0 / 3600.0
    electricity = (local.watts / 1000.0) * hours * local.electricity_usd_per_kwh
    amort = 0.0
    if local.hardware_usd and local.hardware_lifetime_hours:
        amort = (local.hardware_usd / local.hardware_lifetime_hours) * hours
    return electricity + amort


def item_cost_usd(
    model: ModelConfig,
    pricing: PricingTable,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    latency_ms: float | None,
) -> tuple[float | None, str]:
    if model.cost_kind == "free" or model.provider == "mock":
        return 0.0, "free"
    if model.cost_kind == "local":
        local = model.local_cost or LocalCostConfig()
        return local_cost_usd(latency_ms, local), "local"
    price = pricing.lookup(model.provider, model.pricing_model or model.model)
    cost = api_cost_usd(
        input_tokens,
        output_tokens,
        price.input_per_million,
        price.output_per_million,
    )
    return cost, "api"
