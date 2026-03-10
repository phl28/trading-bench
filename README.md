# Trading LLM Benchmark

This repo benchmarks LLMs on trading-relevant tasks:

- Technical screening
- Fundamental screening
- News impact reasoning

It is inspired by projects like Dexter, but emphasizes deterministic, objective scoring first. LLM-as-judge can be layered in as a secondary signal.

## Why this structure

Trading evals are easy to distort when task framing or data timing is loose. This benchmark enforces:

- Point-in-time tasks (`as_of_date`)
- Structured outputs (JSON prediction payloads)
- Deterministic scoring
- Split-aware reporting (`train/dev/test`)
- Category-level breakdowns

## Scoring policy

- Benchmark rank is based only on task quality metrics (`overall_score`, split/category/metric breakdowns).
- Cost, latency, and cache metrics are telemetry only and do not change benchmark ranking.
- Cache optimization (batching, warm prefixes, explicit cache writes/reads) is allowed only when output quality is unchanged.

## Quick start

1. Validate inputs:

```bash
python3 src/validate.py \
  --dataset data/tasks.sample.jsonl \
  --predictions runs/sample_predictions.jsonl
```

2. Evaluate all splits:

```bash
python3 src/eval.py \
  --dataset data/tasks.sample.jsonl \
  --predictions runs/sample_predictions.jsonl \
  --report-out reports/sample_report.json
```

3. Evaluate only test split:

```bash
python3 src/eval.py \
  --dataset data/tasks.sample.jsonl \
  --predictions runs/sample_predictions.jsonl \
  --split test
```

4. Build leaderboard across multiple run files:

```bash
python3 src/leaderboard.py \
  --dataset data/tasks.sample.jsonl \
  --runs-glob "runs/*.jsonl" \
  --out-json reports/leaderboard.json \
  --out-csv reports/leaderboard.csv
```

## JSONL formats

Task row:

```json
{"id":"news_test_001","split":"test","category":"news_impact","as_of_date":"2024-08-07","prompt":"...","context":{},"ground_truth":{"value":-1.5},"scoring":{"metric":"numeric_tolerance","prediction_field":"predicted_move_pct","truth_field":"value","tolerance":1.0,"weight":1.0}}
```

Prediction row:

```json
{"id":"news_test_001","response":{"predicted_move_pct":-2.2},"latency_ms":1390,"cost_usd":0.0039,"cache_hit_tokens":500,"cache_miss_tokens":160,"cache_read_tokens":500,"cache_write_tokens":0}
```

## Files

- `docs/benchmark-spec.md`: benchmark design and roadmap
- `docs/provider-cache-playbook.md`: provider-specific direct API cache usage
- `data/tasks.sample.jsonl`: sample `train/dev/test` tasks
- `runs/sample_predictions.jsonl`: stronger sample model run
- `runs/sample_predictions_alt.jsonl`: weaker sample model run
- `src/validate.py`: dataset/prediction validator
- `src/eval.py`: split-aware evaluator with deterministic metrics
- `src/leaderboard.py`: multi-run leaderboard builder

## Suggested next steps

1. Expand to 100+ frozen tasks before model selection.
2. Keep hidden test items out of prompt-tuning loops.
3. Add backtest-linked labels for top-k screen outputs.
4. Track model version + prompt hash in run metadata.
