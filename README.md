# model-bench

Run the **same** eval suites against local LLMs and frontier API models, then compare quality, speed, and cost side by side.

`model-bench` is a small Python harness: declarative YAML config, pluggable providers and scorers, JSONL results, resume/cache, and Markdown reports with charts.

## Purpose

Local models and hosted APIs are usually measured with different scripts, prompts, and graders. This repo keeps the suite, scorer, and metrics fixed so a laptop runtime and a frontier API can be read on one table.

It ships with:

- `engineering_eval_v1` — 24 programming and troubleshooting items (JSON extraction, tool calling, constraint logic, bug diagnosis), answer-key version 1.2
- `practical_eval` — earlier 12-item practical set
- `speed_prompts` — shared throughput prompt
- `starter` — a short original suite that exercises the built-in scorers

Prompts and expected answers in the ported suites are unchanged from the published files.

## Quickstart

```bash
git clone https://github.com/davydany/model-bench.git
cd model-bench
uv sync --extra dev
uv run model-bench run --config configs/example.yaml --dry-run
uv run model-bench run --config configs/example.yaml
```

The example config uses the mock provider. It needs no API keys. Reports from that config are labeled **example data**.

### Frontier APIs

```bash
cp .env.example .env
# set ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY, XAI_API_KEY
uv run model-bench run --config configs/frontier.example.yaml
```

Keys are read only from the environment or a gitignored `.env` file.

### Local models (Ollama)

```bash
ollama serve
ollama pull llama3.2
```

Point an OpenAI-compatible model at `http://127.0.0.1:11434/v1`:

```yaml
- id: ollama-local
  provider: openai_compatible
  model: llama3.2
  base_url: http://127.0.0.1:11434/v1
  api_key_env: LOCAL_API_KEY
  cost_kind: local
  local_cost:
    watts: 30
    electricity_usd_per_kwh: 0.16
  params:
    temperature: 0.0
    max_tokens: 512
```

The same adapter works for llama.cpp server (`:8080/v1`), LM Studio, MLX servers, and vLLM. A full laptop example, including Dory-style `enable_thinking` and a Neutrino-style custom runtime, is in [`configs/local-mac.example.yaml`](configs/local-mac.example.yaml).

## CLI

```bash
model-bench run --config configs/example.yaml [--dry-run] [--resume results/<run-id>]
model-bench report results/<run-id>
model-bench compare results/<run-a> results/<run-b>
model-bench suites
model-bench scorers
```

Each run writes `results/<run-id>/`:

- `results.jsonl` — one record per model × item
- `summary.json` — aggregates
- `env_snapshot.json` — hardware, OS, Python, model ids, params, seed
- `report.md` and `charts/*.png`

## Config

Models, suites, and run settings live in YAML. See [`configs/example.yaml`](configs/example.yaml), [`configs/frontier.example.yaml`](configs/frontier.example.yaml), and [`configs/local-mac.example.yaml`](configs/local-mac.example.yaml).

```yaml
models:
  - id: claude-sonnet
    provider: anthropic          # anthropic | openai | google | xai | openai_compatible | http | subprocess | mock
    model: claude-sonnet-5-6
    api_key_env: ANTHROPIC_API_KEY
    params:
      temperature: 0.0
      max_tokens: 4096
    reasoning:
      enabled: true
      effort: medium
```

Supported reasoning fields: `enabled`, `effort`, `budget_tokens`, `mode`. Adapters map them onto each API. Local servers can also pass `extra_body`.

## Metrics and cost

Per item and aggregated: accuracy, score, latency, TTFT when streaming works, tokens in/out, tokens/sec, and cost.

API cost uses [`pricing/pricing.yaml`](pricing/pricing.yaml) (USD per 1M tokens, with `last_checked`). Local cost estimates electricity from configurable watts and price, plus optional hardware amortization. Assumptions are in [`docs/methodology.md`](docs/methodology.md).

Dry-run (`--dry-run`) estimates tokens and API cost and does not call providers.

## Adding a provider, suite, or scorer

See [`docs/extending.md`](docs/extending.md).

## Methodology and caveats

Read [`docs/methodology.md`](docs/methodology.md) before quoting a comparison. Short version:

- Small suites are noisy.
- Reasoning on/off often changes sampling and `max_tokens` together.
- Tokens/sec is not identical across tokenizers.
- Local speed depends on quantization, context, and machine load.
- Cost numbers are estimates from a dated price table or a power assumption.

## Sample report (example data)

The following table and notes are **example data** from the mock provider. They are not measurements of any real model.

Generated from `configs/example.yaml` with the mock provider. Full write-up and charts: [`examples/sample-report/report.md`](examples/sample-report/report.md).

| Model | Suite | N | Passed | Accuracy | Mean score | Median latency (ms) | Median TTFT (ms) | Median tok/s | Total cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mock-accurate | starter | 6 | 6 | 1.000 | 1.000 | 180.9 | 40.0 | 8.29 | 0.000000 |
| mock-noisy | starter | 6 | 4 | 0.667 | 0.667 | 241.3 | 55.0 | 20.70 | 0.000000 |
| mock-accurate | engineering_eval_v1 | 6 | 6 | 1.000 | 1.000 | 180.9 | 40.0 | 229.61 | 0.000000 |
| mock-noisy | engineering_eval_v1 | 6 | 2 | 0.333 | 0.333 | 241.3 | 55.0 | 20.74 | 0.000000 |
| mock-accurate | speed_prompts | 1 | 1 | 1.000 | 1.000 | 180.9 | 40.0 | 16.59 | 0.000000 |
| mock-noisy | speed_prompts | 1 | 1 | 1.000 | 1.000 | 240.3 | 55.0 | 12.48 | 0.000000 |

Latency and tokens/sec above are mock-provider timings, not hardware measurements. Cost is zero because the mock provider is free.

## Development

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest
```

Tests mock HTTP providers. They do not make real API calls.

## License

MIT. See [LICENSE](LICENSE). Model weights are not included. Use each model's own license and runtime.
