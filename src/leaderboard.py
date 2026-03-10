#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import eval as benchmark_eval


def parse_split_filter(raw_split: Optional[str]) -> Optional[Set[str]]:
    return benchmark_eval.parse_split_filter(raw_split)


def collect_prediction_files(root: Path, pattern: str) -> List[Path]:
    files = sorted(path for path in root.glob(pattern) if path.is_file())
    return files


def flatten_row_for_csv(row: Dict[str, Any], category_keys: List[str]) -> Dict[str, Any]:
    out = {
        "rank": row.get("rank"),
        "model": row.get("model"),
        "predictions_file": row.get("predictions_file"),
        "overall_score": row.get("overall_score"),
        "coverage": row.get("coverage"),
        "missing_predictions": row.get("missing_predictions"),
        "cache_hit_ratio": row.get("cache_hit_ratio"),
        "mean_latency_ms": row.get("mean_latency_ms"),
        "p95_latency_ms": row.get("p95_latency_ms"),
        "total_cost_usd": row.get("total_cost_usd"),
        "tokens_in": row.get("tokens_in"),
        "tokens_out": row.get("tokens_out"),
    }
    for key in category_keys:
        out[f"category_{key}"] = row.get("category_scores", {}).get(key, 0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a leaderboard from multiple prediction files.")
    parser.add_argument("--dataset", required=True, help="Path to tasks JSONL")
    parser.add_argument(
        "--runs-glob",
        default="runs/*.jsonl",
        help="Glob pattern (relative to --root) for prediction files",
    )
    parser.add_argument("--root", default=".", help="Root directory for --runs-glob search")
    parser.add_argument("--split", required=False, help="Comma-separated splits to evaluate")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any run violates input guards")
    parser.add_argument("--fail-on-missing", action="store_true", help="Treat missing predictions as failures")
    parser.add_argument(
        "--fail-on-extra-predictions",
        action="store_true",
        help="Treat prediction IDs not present in dataset as failures",
    )
    parser.add_argument("--out-json", required=False, help="Optional output path for full leaderboard JSON")
    parser.add_argument("--out-csv", required=False, help="Optional output path for leaderboard CSV")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    root = Path(args.root)
    split_filter = parse_split_filter(args.split)
    run_files = collect_prediction_files(root, args.runs_glob)
    if not run_files:
        raise SystemExit(f"No prediction files found for glob '{args.runs_glob}' under '{root}'")

    full_dataset_rows = benchmark_eval.load_jsonl(dataset_path)
    dataset_rows = benchmark_eval.filter_dataset_by_split(full_dataset_rows, split_filter)
    valid_prediction_ids = {str(row.get("id")) for row in full_dataset_rows if row.get("id") is not None}

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for run_file in run_files:
        model_name = run_file.stem
        try:
            prediction_rows = benchmark_eval.load_jsonl(run_file)
            report = benchmark_eval.evaluate(
                dataset_rows,
                prediction_rows,
                valid_prediction_ids=valid_prediction_ids,
            )
            benchmark_eval.enforce_guards(
                report,
                strict=args.strict,
                fail_on_missing=(args.fail_on_missing or args.strict),
                fail_on_extra_predictions=(args.fail_on_extra_predictions or args.strict),
            )
        except Exception as exc:
            failures.append({"model": model_name, "predictions_file": str(run_file), "error": str(exc)})
            continue

        telemetry = report["telemetry"]
        rows.append(
            {
                "model": model_name,
                "predictions_file": str(run_file),
                "overall_score": report["overall_score"],
                "coverage": report["coverage"],
                "missing_predictions": report["missing_predictions"],
                "category_scores": report["category_scores"],
                "cache_hit_ratio": telemetry["cache_hit_ratio"],
                "mean_latency_ms": telemetry["mean_latency_ms"],
                "p95_latency_ms": telemetry["p95_latency_ms"],
                "total_cost_usd": telemetry["total_cost_usd"],
                "tokens_in": telemetry["tokens_in"],
                "tokens_out": telemetry["tokens_out"],
            }
        )

    rows.sort(key=lambda x: (x["overall_score"], x["coverage"]), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    category_keys: List[str] = sorted({k for row in rows for k in row.get("category_scores", {}).keys()})

    print(f"Dataset: {dataset_path}")
    if split_filter:
        print(f"Splits: {','.join(sorted(split_filter))}")
    print(f"Runs matched: {len(run_files)} | Scored: {len(rows)} | Failed: {len(failures)}")
    print("")
    print("Leaderboard:")
    for row in rows:
        print(
            f"{row['rank']:>2}. {row['model']:<24} score={row['overall_score']:.4f} "
            f"coverage={row['coverage']:.2%} missing={row['missing_predictions']} "
            f"cache_hit={row['cache_hit_ratio']:.2%}"
        )

    if failures:
        print("")
        print("Failures:")
        for failure in failures:
            print(f"  - {failure['model']} ({failure['predictions_file']}): {failure['error']}")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"rows": rows, "failures": failures, "category_keys": category_keys}
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON leaderboard to {out_json}")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        flat_rows = [flatten_row_for_csv(row, category_keys) for row in rows]
        fieldnames = list(flat_rows[0].keys()) if flat_rows else ["rank", "model", "predictions_file", "overall_score"]
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"Wrote CSV leaderboard to {out_csv}")

    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
