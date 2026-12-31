"""YAML config loading for models, suites, and runs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from model_bench.types import GenerationParams, ReasoningConfig

ProviderName = Literal[
    "anthropic",
    "openai",
    "google",
    "xai",
    "openai_compatible",
    "http",
    "subprocess",
    "mock",
]


class LocalCostConfig(BaseModel):
    """Electricity and optional hardware amortization for local inference."""

    watts: float = 30.0
    electricity_usd_per_kwh: float = 0.16
    hardware_usd: float | None = None
    hardware_lifetime_hours: float | None = None
    notes: str | None = None


class HttpAdapterConfig(BaseModel):
    url: str
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    body_template: dict[str, Any] | None = None
    content_path: str = "content"
    reasoning_path: str | None = None
    input_tokens_path: str | None = None
    output_tokens_path: str | None = None
    finish_reason_path: str | None = None
    stream: bool = False


class SubprocessAdapterConfig(BaseModel):
    command: list[str]
    stdin_mode: Literal["prompt", "json", "none"] = "prompt"
    timeout_s: float = 300.0
    parse_json: bool = False
    content_path: str = "content"
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)


class MockAdapterConfig(BaseModel):
    mode: Literal["oracle", "echo", "fixed", "noisy"] = "oracle"
    fixed_content: str | None = None
    latency_ms: float = 12.0
    ttft_ms: float = 4.0
    fail_item_ids: list[str] = Field(default_factory=list)


class ModelConfig(BaseModel):
    id: str
    provider: ProviderName
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    params: GenerationParams = Field(default_factory=GenerationParams)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = 180.0
    stream: bool = True
    cost_kind: Literal["api", "local", "free"] = "api"
    local_cost: LocalCostConfig | None = None
    pricing_model: str | None = None
    http: HttpAdapterConfig | None = None
    subprocess: SubprocessAdapterConfig | None = None
    mock: MockAdapterConfig = Field(default_factory=MockAdapterConfig)
    max_concurrency: int | None = None
    requests_per_minute: float | None = None

    @model_validator(mode="after")
    def _defaults(self) -> ModelConfig:
        if (
            self.provider in {"openai_compatible", "http", "subprocess"}
            and self.cost_kind == "api"
        ):
            self.cost_kind = "local"
        if self.cost_kind == "local" and self.local_cost is None:
            self.local_cost = LocalCostConfig()
        if self.provider == "mock":
            self.cost_kind = "free"
        return self


class SuiteRef(BaseModel):
    id: str
    path: str | None = None
    item_ids: list[str] | None = None
    categories: list[str] | None = None
    stratified_subset: bool | None = None
    limit: int | None = None


class JudgeConfig(BaseModel):
    model_id: str
    rubric: str | None = None


class RunSettings(BaseModel):
    name: str = "run"
    output_dir: str = "results"
    concurrency: int = 4
    seed: int | None = 42
    cache: bool = True
    cache_dir: str = ".cache/model-bench"
    resume: bool = True
    retries: int = 4
    retry_backoff_s: float = 1.0
    stream: bool = True
    warmup: int = 0


class BenchConfig(BaseModel):
    run: RunSettings = Field(default_factory=RunSettings)
    models: list[ModelConfig]
    suites: list[SuiteRef | str]
    pricing_file: str = "pricing/pricing.yaml"
    suites_dir: str = "suites"
    judge: JudgeConfig | None = None

    @field_validator("suites", mode="before")
    @classmethod
    def _coerce_suites(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        coerced = []
        for item in value:
            if isinstance(item, str):
                coerced.append({"id": item})
            else:
                coerced.append(item)
        return coerced

    def suite_refs(self) -> list[SuiteRef]:
        refs: list[SuiteRef] = []
        for item in self.suites:
            if isinstance(item, str):
                refs.append(SuiteRef(id=item))
            else:
                refs.append(item)
        return refs


def find_repo_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "suites").exists():
            return candidate
    return here


def load_dotenv_files(root: Path | None = None) -> None:
    root = root or find_repo_root()
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    load_dotenv(override=False)


def load_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: str | Path) -> BenchConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    load_dotenv_files(config_path.parent)
    data = load_yaml(config_path)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    cfg = BenchConfig.model_validate(data)
    root = find_repo_root(config_path.parent)
    if not Path(cfg.pricing_file).is_absolute():
        candidate = (config_path.parent / cfg.pricing_file).resolve()
        if not candidate.exists():
            candidate = (root / cfg.pricing_file).resolve()
        cfg.pricing_file = str(candidate)
    if not Path(cfg.suites_dir).is_absolute():
        candidate = (config_path.parent / cfg.suites_dir).resolve()
        if not candidate.exists():
            candidate = (root / cfg.suites_dir).resolve()
        cfg.suites_dir = str(candidate)
    return cfg


def require_api_key(env_name: str | None, *, required: bool = True) -> str | None:
    if not env_name:
        if required:
            raise RuntimeError("This provider requires api_key_env in the model config.")
        return None
    value = os.environ.get(env_name)
    if required and not value:
        raise RuntimeError(
            f"Missing API key: set {env_name} in the environment or a gitignored .env file."
        )
    return value
