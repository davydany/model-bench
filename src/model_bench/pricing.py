"""Load the versioned pricing table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class ModelPrice(BaseModel):
    input_per_million: float | None = None
    output_per_million: float | None = None
    notes: str | None = None


class PricingTable(BaseModel):
    version: str
    last_checked: str
    currency: str = "USD"
    notes: str | None = None
    providers: dict[str, Any]
    unknown_model: ModelPrice = ModelPrice()

    def lookup(self, provider: str, model: str) -> ModelPrice:
        provider_block = self.providers.get(provider) or {}
        models = provider_block.get("models") or {}
        raw = models.get(model)
        if raw is None:
            # Allow matching without provider-specific snapshot suffixes.
            for key, value in models.items():
                if model.startswith(key):
                    raw = value
                    break
        if raw is None:
            return self.unknown_model
        return ModelPrice.model_validate(raw)


def load_pricing(path: str | Path) -> PricingTable:
    pricing_path = Path(path)
    data = yaml.safe_load(pricing_path.read_text(encoding="utf-8"))
    return PricingTable.model_validate(data)
