# Trading LLM Benchmark (Starter)

This repo is a starter benchmark for comparing LLMs on trading-relevant tasks:

- Technical screening
- Fundamental screening
- News impact reasoning

It is inspired by projects like Dexter, but adds objective scoring first (set overlap, ranking quality, numeric tolerance, class accuracy) and keeps LLM-as-judge optional.

## Why this structure

Trading benchmarks are easy to game if prompts are vague or data leakage exists. This starter enforces:

- Point-in-time tasks (`as_of_date` on each item)
- Structured model outputs (JSON)
- Deterministic scoring
- Category-level reporting (so one strong area does not hide weak areas)

## Quick start

1. Run the evaluator on the included sample:

```bash
python3 src/eval.py \
  --dataset data/tasks.sample.jsonl \
  --predictions runs/sample_predictions.jsonl
```

2. Add your own model run in JSONL format (one prediction per line with `id` + `response`).

3. Compare model reports over the same frozen dataset.

## Files

- `docs/benchmark-spec.md`: benchmark design and expansion plan
- `data/tasks.sample.jsonl`: sample tasks in benchmark format
- `runs/sample_predictions.jsonl`: sample model predictions
- `src/eval.py`: deterministic evaluator with weighted aggregate scoring

## Next build steps

1. Expand tasks to 300-1000+ examples with train/dev/test splits.
2. Use historical snapshots + timestamped news so labels are verifiable.
3. Add execution-based backtest metrics for screening outputs (e.g., top-k forward return spread).
4. Add optional rubric grading for explanation quality.

