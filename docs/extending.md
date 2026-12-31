# Adding a provider, suite, or scorer

## Provider

1. Subclass `model_bench.providers.base.Provider`.
2. Implement `async def complete(self, request: CompletionRequest) -> CompletionResponse`.
3. Register it in `model_bench.providers.registry.build_provider`.
4. Add the provider name to `ProviderName` in `config.py`.

If the backend already speaks OpenAI Chat Completions, use `provider: openai_compatible` and set `base_url`. That covers Ollama, llama.cpp server, LM Studio, MLX servers, and vLLM.

For a custom runtime, prefer `provider: http` with `content_path` pointing at the completion text. Use `provider: subprocess` when the only interface is a CLI.

## Suite

Add a YAML or JSON file under `suites/`:

```yaml
id: my_suite
version: "1.0"
description: What this suite measures
defaults:
  scorer: json_match
items:
  - id: item_01
    category: example
    messages:
      - role: user
        content: ...
    expected: ...
```

Reference it from a run config by id. Optional filters: `item_ids`, `categories`, `stratified_subset`, `limit`.

Keep prompts and answer keys stable once you publish scores.

## Scorer

1. Subclass `model_bench.scorers.base.Scorer` and set `name`.
2. Implement `async def score(self, item, output, context) -> ScoreResult`.
3. Call `register_scorer(...)` at import time, or add the instance to `_REGISTRY` in `scorers/registry.py`.

Built-in scorers: `exact`, `regex`, `numeric`, `json_match`, `code_exec`, `llm_judge`, `throughput`.
