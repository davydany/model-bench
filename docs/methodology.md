# Methodology

`model-bench` runs the same suite items against every configured model and records quality, latency, token use, and cost. The goal is a comparable side-by-side view, not a single leaderboard number.

## What is measured

For each item the harness stores:

- pass/fail and a numeric score (partial credit when the scorer supports it)
- total latency, and time to first token when the adapter streams
- input tokens, output tokens, and reasoning tokens when the provider reports them
- output tokens per second (`output_tokens / total_latency`)
- estimated cost

Aggregates are per model and suite: accuracy, mean score, median latency, median TTFT, median tokens/sec, and total cost.

## Scoring for the ported engineering suites

`engineering_eval_v1` (answer-key version 1.2) and `practical_eval` use `json_match`:

1. Parse a JSON object from the completion. Markdown fences are stripped if present; `strict_json` is recorded separately.
2. Compare each expected field. Extra keys are ignored.
3. Numbers compare by value, so `211` and `211.0` match. This is the v1.1 grader fix.
4. Version 1.2 accepts the listed `accepted_alternatives` for two extraction items (`PostgreSQL 13.14`, `Service billing-worker`, and the matching owner/version prefixes).
5. Items with `expected_tool_only` pass when `tool` equals that value. The refusal reason is not graded.
6. Partial score is matched top-level fields divided by expected fields. Nested objects such as `arguments` count as one field.
7. Truncated or empty completions fail with score 0.

The prompts, schemas, and expected answers are unchanged from the published suite files.

## Reasoning and effort

Each model config can set `reasoning.enabled`, `reasoning.effort`, `reasoning.budget_tokens`, and `reasoning.mode`. Adapters map those fields onto the provider:

- Anthropic: adaptive thinking and `output_config.effort`, or legacy `budget_tokens` when set
- OpenAI / xAI / OpenAI-compatible: `reasoning_effort`
- Google: `thinkingConfig`
- Local Dory-style servers: `extra_body.chat_template_kwargs.enable_thinking`
- Neutrino-style custom runtimes: HTTP body or subprocess `{effort}`

Reasoning-on and reasoning-off runs are different configurations. Sampling, `max_tokens`, and context size often change together. Compare them as whole setups.

## Cost

API cost uses `pricing/pricing.yaml`: USD per 1 million input and output tokens, with a `last_checked` date. Update that file when list prices change. Cached-input, batch, and long-context tiers are documented in the table notes; the default calculation uses the listed standard rates.

Local cost is an estimate:

```
hours = latency_ms / 1000 / 3600
electricity = (watts / 1000) * hours * electricity_usd_per_kwh
amortization = hardware_usd / hardware_lifetime_hours * hours   # optional
```

Default `watts: 30` is a configurable assumption for laptop inference, not a measured M1 Pro package power. Set watts, electricity price, and optional hardware cost to match the machine.

Dry-run estimates tokens from character counts (~4 characters per token) and assumes `min(256, max_tokens)` output tokens per item. It does not call providers.

## Caveats

- A 12- or 24-item suite is a small sample. A difference of one or two items can be noise.
- Providers tokenize differently. Tokens/sec is useful within a runtime and only roughly comparable across vendors.
- TTFT depends on streaming support. The generic HTTP and subprocess adapters report total latency only.
- Time to first token includes network and queueing for API models.
- Local speed depends on quantization, context size, GPU offload, thermal state, and background load.
- LLM-as-judge scores depend on the judge model and rubric. Record both.
- Code execution runs in a subprocess with a timeout. It is not a security sandbox.
- Published list prices drift. Check `last_checked` before quoting a cost.
- Mock-provider reports are example data. They are not measurements of Claude, Dory, Neutrino-2, or any other model.

## Reproducibility

Each run writes `env_snapshot.json` (OS, CPU, memory, Python, model ids, params, seed), `config.json`, `results.jsonl`, and `summary.json`. Response caching keys on model id, messages, params, and reasoning settings. Resume skips items already present in `results.jsonl` without an error.
