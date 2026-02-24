# Benchmark Spec: Trading LLM Evaluation

## 1. Goal

Measure which model is best for practical trading research tasks, not just generic QA.

Primary question:
- Can the model make useful, timestamp-consistent decisions from technicals, fundamentals, and news context?

Secondary question:
- Is it efficient enough (latency + cost) for production workflows?
  - Efficiency never changes benchmark rank; it is tracked separately as telemetry.

## 2. Task taxonomy

Use three core categories, each with objective labels:

1. `technical_screen`
- Example: pick top 3 bullish setups from a candidate universe.
- Typical metrics: `set_f1`, `ranking_ndcg_at_k`.

2. `fundamental_screen`
- Example: select names matching valuation + quality constraints.
- Typical metrics: `set_f1`, `numeric_tolerance`.

3. `news_impact`
- Example: predict direction and 1-day magnitude after a specific event.
- Typical metrics: `class_accuracy`, `numeric_tolerance`.

Optional category:
- `risk_reasoning` for position sizing, drawdown controls, and scenario analysis.

## 3. Data design principles

1. Point-in-time integrity
- Every task has an `as_of_date`.
- Context must include only information available at that timestamp.

2. Frozen snapshots
- Task files are immutable once a benchmark version is published.

3. Structured outputs
- Models must return JSON so output parsing is deterministic.

4. Separated splits
- `train` for prompt iteration, `dev` for model selection, `test` for final ranking.

## 4. Task format (JSONL)

One task per line:

```json
{
  "id": "news_001",
  "split": "dev",
  "category": "news_impact",
  "as_of_date": "2024-07-19",
  "prompt": "Given the event context, classify next-day price direction for ticker X.",
  "context": { "ticker": "NFLX", "headline": "...", "prior_move_pct": 4.2 },
  "ground_truth": { "label": "down" },
  "scoring": {
    "metric": "class_accuracy",
    "weight": 1.0,
    "prediction_field": "label",
    "truth_field": "label"
  }
}
```

## 5. Prediction format (JSONL)

One prediction per line:

```json
{
  "id": "news_001",
  "response": {
    "label": "down",
    "confidence": 0.71,
    "rationale": "Guidance cut dominates beat."
  },
  "latency_ms": 1330,
  "cost_usd": 0.0048,
  "cache_hit_tokens": 900,
  "cache_miss_tokens": 300,
  "cache_read_tokens": 900,
  "cache_write_tokens": 0
}
```

## 6. Scoring

Current deterministic metrics in `src/eval.py`:

- `exact_match`
- `class_accuracy`
- `numeric_tolerance`
- `set_f1`
- `ranking_ndcg_at_k`
- `judge_score` (optional passthrough if you store precomputed rubric score in `response`)

Final score = weighted average across all tasks.
Cost, latency, and cache fields do not affect score.

Also report:
- Per-split score (`train/dev/test`)
- Per-category score
- Missing prediction count
- Aggregate latency/cost/tokens (if present in prediction rows)
- Cache hit ratio (`cache_hit_tokens / (cache_hit_tokens + cache_miss_tokens)`)

## 7. Suggested leaderboard columns

- Overall score
- Technical score
- Fundamental score
- News score
- Mean latency (ms)
- Total cost (USD) on test split
- Tokens in/out
- Model version + prompt template hash

## 8. Guardrails against benchmark gaming

1. Hidden test split not used in prompt tuning.
2. Multiple market regimes (bull, bear, high-vol, low-vol).
3. Diverse sectors and market caps.
4. Distinct event types (earnings, guidance, macro print, legal, M&A).
5. Versioned dataset releases (`v0.1`, `v0.2`, ...).

## 9. Expansion roadmap

1. Build `v0.1` (100 tasks) with manual quality control.
2. Expand to `v0.2` (500+ tasks) with broader universes and sectors.
3. Add backtest-linked labels:
- top-k selection forward return spread vs benchmark
- hit rate under transaction cost assumptions
4. Add stress tests:
- ambiguous headlines
- conflicting indicators
- incomplete financial statements

## 10. How this differs from pure LLM-as-judge

Dexter-style eval is strong for answer quality checks. For trading, objective outcome-linked labels should dominate the benchmark score. Use judge-based grading only as a secondary signal for explanation clarity.

## 11. Implementation scripts

- `src/validate.py`
  - Validates dataset and prediction JSONL structure.
  - Detects duplicate IDs and metric config issues.
- `src/eval.py`
  - Computes weighted overall score plus split/category/metric breakdowns.
  - Supports split filtering (`--split dev,test`) and strict guardrails.
- `src/leaderboard.py`
  - Batch-evaluates multiple prediction files and outputs ranked leaderboard tables.
- `docs/provider-cache-playbook.md`
  - Direct API cache usage guide per provider.
  - Defines normalized cache telemetry fields and run ordering practices.
