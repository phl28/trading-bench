# Direct API Cache Playbook

This benchmark uses direct provider APIs. Routing layers are optional and not required.

## Objective

Reduce cost with batching and caching without changing benchmark outcomes.

Hard rule:
- Score is quality-only.
- Cost/latency/cache are telemetry-only.

## Shared strategy

1. Keep a stable prompt prefix.
- Put system instructions, output schema, and reusable rubric blocks first.
- Keep per-task data in the suffix.

2. Group requests by cache key inputs.
- Group by `provider`, `model`, `prompt_prefix_hash`, and generation params.
- Run grouped tasks consecutively to maximize cache hits.

3. Use a normalized telemetry contract in prediction JSONL.
- `cache_hit_tokens`
- `cache_miss_tokens`
- `cache_read_tokens`
- `cache_write_tokens`

4. Keep outputs deterministic for fair scoring.
- Fixed model and params per run.
- Same prompt template and parser across models.

## Provider differences

## OpenAI (`gpt-5.2`)

- Prompt caching is automatic for repeated prompt prefixes.
- Use stable large prefixes and optional `prompt_cache_key` for better reuse.
- Capture cached token fields from usage and map into normalized telemetry.

## Anthropic (`claude-sonnet-4.6`, `claude-opus-4.6`)

- Prompt caching is explicit with `cache_control` blocks and TTL choices.
- Typical usage fields include cache write/read token counts.
- Recommended pattern:
  - Warm pass writes cache.
  - Main pass reads cache for repeated prefixes.

## Gemini (`gemini-3.1-pro` or current pro preview equivalent)

- Supports context caching with explicit cache resources/TTL and implicit behavior.
- Use explicit cache for large repeated prefixes.
- Record cache read/write token usage and storage-driven policy separately.

## DeepSeek (`deepseek-v3.2`)

- Automatic context caching with strong benefit on repeated prefixes.
- Keep prefix bytes stable and run same-template tasks in contiguous batches.
- Map provider cache hit/miss usage to normalized telemetry.

## MiniMax (`m2.5`)

- Supports passive and explicit cache modes.
- Anthropic-compatible cache APIs are available for explicit read/write flows.
- Use explicit warm/read workflow for repeated benchmark templates.

## GLM (`glm-5`)

- Context caching is automatic and prefix-sensitive.
- Keep template prefix stable; avoid non-deterministic prompt noise.

## Kimi (`kimi-k2.5`)

- Context caching is automatic for repeated context patterns.
- Optimize by keeping prefix stable and grouped execution order.

## Execution pattern for benchmark runs

1. Build task queue by split (`train`, `dev`, `test`), no leakage.
2. Within split, sort by `(provider, model, prompt_prefix_hash)`.
3. For explicit-cache providers: optional warm stage, then scoring stage.
4. Emit predictions JSONL including normalized cache telemetry fields.
5. Run `src/eval.py` and `src/leaderboard.py`; use score for rank, telemetry for ops analysis.

