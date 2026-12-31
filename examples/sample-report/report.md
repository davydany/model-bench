# model-bench report: 20261231T225830Z-fccff211

> **Example data.** These numbers come from the mock provider or a checked-in fixture.
> They are not measurements of any real model.

| Model | Suite | N | Passed | Accuracy | Mean score | Median latency (ms) | Median TTFT (ms) | Median tok/s | Total cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mock-accurate | starter | 6 | 6 | 1.000 | 1.000 | 180.9 | 40.0 | 8.29 | 0.000000 |
| mock-noisy | starter | 6 | 4 | 0.667 | 0.667 | 241.3 | 55.0 | 20.70 | 0.000000 |
| mock-accurate | engineering_eval_v1 | 6 | 6 | 1.000 | 1.000 | 180.9 | 40.0 | 229.61 | 0.000000 |
| mock-noisy | engineering_eval_v1 | 6 | 2 | 0.333 | 0.333 | 241.3 | 55.0 | 20.74 | 0.000000 |
| mock-accurate | speed_prompts | 1 | 1 | 1.000 | 1.000 | 180.9 | 40.0 | 16.59 | 0.000000 |
| mock-noisy | speed_prompts | 1 | 1 | 1.000 | 1.000 | 240.3 | 55.0 | 12.48 | 0.000000 |

## Charts

![accuracy_vs_cost](charts/accuracy_vs_cost.png)

![accuracy_vs_latency](charts/accuracy_vs_latency.png)

![tokens_per_sec](charts/tokens_per_sec.png)

## Environment snapshot

- OS: Linux 6.12.120+
- Machine: x86_64 / Intel(R) Xeon(R) Processor
- Python: 3.12.3
- Seed: 42
- Pricing table: 2026-12-31 (last checked 2026-12-31)

## Notes

- Accuracy is the fraction of items that fully passed the suite scorer.
- Mean score includes partial credit when a scorer reports it (for example JSON field match).
- API cost uses the versioned pricing table. Local cost is an electricity estimate from configured watts and wall time.
- Token counts come from the provider when available; otherwise they are estimated.
