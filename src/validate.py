#!/usr/bin/env python3

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SUPPORTED_METRICS = {
    "exact_match",
    "class_accuracy",
    "numeric_tolerance",
    "set_f1",
    "ranking_ndcg_at_k",
    "judge_score",
}

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Each JSONL row must be an object: {path}:{line_no}")
            rows.append(row)
    return rows


def find_duplicate_ids(rows: List[Dict[str, Any]], key: str = "id") -> List[str]:
    seen: Set[str] = set()
    dups: Set[str] = set()
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        s_value = str(value)
        if s_value in seen:
            dups.add(s_value)
        seen.add(s_value)
    return sorted(dups)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_task_row(row: Dict[str, Any], index: int) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    prefix = f"task[{index}]"

    required_fields = ["id", "split", "category", "as_of_date", "prompt", "ground_truth", "scoring"]
    for field in required_fields:
        if field not in row:
            errors.append(f"{prefix}: missing required field '{field}'")

    task_id = row.get("id")
    if task_id is not None and not isinstance(task_id, str):
        errors.append(f"{prefix}: id must be a string")

    split = row.get("split")
    if split is not None and not isinstance(split, str):
        errors.append(f"{prefix}: split must be a string")

    as_of_date = row.get("as_of_date")
    if as_of_date is not None:
        if not isinstance(as_of_date, str):
            errors.append(f"{prefix}: as_of_date must be a string in YYYY-MM-DD format")
        elif not DATE_PATTERN.match(as_of_date):
            errors.append(f"{prefix}: as_of_date has invalid format '{as_of_date}'")

    scoring = row.get("scoring")
    if scoring is None:
        return errors, warnings
    if not isinstance(scoring, dict):
        errors.append(f"{prefix}: scoring must be an object")
        return errors, warnings

    metric = scoring.get("metric")
    if not isinstance(metric, str):
        errors.append(f"{prefix}: scoring.metric must be a string")
    elif metric not in SUPPORTED_METRICS:
        errors.append(f"{prefix}: unsupported scoring.metric '{metric}'")

    weight = scoring.get("weight", 1.0)
    if not _is_number(weight):
        errors.append(f"{prefix}: scoring.weight must be numeric")
    elif float(weight) <= 0:
        errors.append(f"{prefix}: scoring.weight must be > 0")

    if metric != "judge_score":
        if "prediction_field" not in scoring:
            errors.append(f"{prefix}: scoring.prediction_field is required for metric '{metric}'")
        if "truth_field" not in scoring:
            errors.append(f"{prefix}: scoring.truth_field is required for metric '{metric}'")

    if metric == "numeric_tolerance":
        tol = scoring.get("tolerance")
        if not _is_number(tol):
            errors.append(f"{prefix}: scoring.tolerance must be numeric for numeric_tolerance")
        elif float(tol) < 0:
            errors.append(f"{prefix}: scoring.tolerance must be >= 0")

    if metric == "ranking_ndcg_at_k":
        k_value = scoring.get("k")
        if not isinstance(k_value, int):
            errors.append(f"{prefix}: scoring.k must be an integer for ranking_ndcg_at_k")
        elif k_value <= 0:
            errors.append(f"{prefix}: scoring.k must be > 0")

    if not isinstance(row.get("ground_truth"), dict):
        errors.append(f"{prefix}: ground_truth must be an object")
    if "context" in row and not isinstance(row.get("context"), dict):
        errors.append(f"{prefix}: context must be an object")

    return errors, warnings


def validate_prediction_row(row: Dict[str, Any], index: int) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    prefix = f"prediction[{index}]"

    if "id" not in row:
        errors.append(f"{prefix}: missing required field 'id'")
    elif not isinstance(row.get("id"), str):
        errors.append(f"{prefix}: id must be a string")

    if "response" not in row and "prediction" not in row:
        errors.append(f"{prefix}: row must include 'response' (or legacy 'prediction')")

    response_obj = row.get("response", row.get("prediction"))
    if isinstance(response_obj, str):
        stripped = response_obj.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                warnings.append(f"{prefix}: response looks like JSON but cannot be parsed")
            else:
                if not isinstance(parsed, dict):
                    warnings.append(f"{prefix}: parsed response JSON is not an object")
    elif response_obj is not None and not isinstance(response_obj, dict):
        warnings.append(f"{prefix}: response is not an object (evaluator will wrap it as {{\"value\": ...}})")

    for numeric_field in [
        "latency_ms",
        "cost_usd",
        "cache_hit_tokens",
        "cache_miss_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
    ]:
        if numeric_field in row and not _is_number(row.get(numeric_field)):
            errors.append(f"{prefix}: {numeric_field} must be numeric when present")
    for int_field in ["tokens_in", "tokens_out"]:
        if int_field in row and not isinstance(row.get(int_field), int):
            errors.append(f"{prefix}: {int_field} must be an integer when present")

    return errors, warnings


def validate_dataset(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str], Set[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    for idx, row in enumerate(rows, start=1):
        row_errors, row_warnings = validate_task_row(row, index=idx)
        errors.extend(row_errors)
        warnings.extend(row_warnings)

    duplicate_ids = find_duplicate_ids(rows, key="id")
    if duplicate_ids:
        errors.append(f"dataset has duplicate ids: {', '.join(duplicate_ids)}")

    task_ids = {str(row.get("id")) for row in rows if row.get("id") is not None}
    return errors, warnings, task_ids


def validate_predictions(rows: List[Dict[str, Any]], dataset_ids: Optional[Set[str]]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    for idx, row in enumerate(rows, start=1):
        row_errors, row_warnings = validate_prediction_row(row, index=idx)
        errors.extend(row_errors)
        warnings.extend(row_warnings)

    duplicate_ids = find_duplicate_ids(rows, key="id")
    if duplicate_ids:
        errors.append(f"predictions have duplicate ids: {', '.join(duplicate_ids)}")

    if dataset_ids is not None:
        prediction_ids = {str(row.get("id")) for row in rows if row.get("id") is not None}
        missing = sorted(dataset_ids - prediction_ids)
        extra = sorted(prediction_ids - dataset_ids)
        if missing:
            warnings.append(f"missing predictions for dataset ids: {', '.join(missing)}")
        if extra:
            warnings.append(f"prediction ids not found in dataset: {', '.join(extra)}")

    return errors, warnings


def print_messages(errors: List[str], warnings: List[str], label: str) -> None:
    if errors:
        print(f"{label}: {len(errors)} error(s)")
        for msg in errors:
            print(f"  - {msg}")
    else:
        print(f"{label}: 0 errors")

    if warnings:
        print(f"{label}: {len(warnings)} warning(s)")
        for msg in warnings:
            print(f"  - {msg}")
    else:
        print(f"{label}: 0 warnings")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate trading benchmark dataset/prediction JSONL files.")
    parser.add_argument("--dataset", required=True, help="Path to tasks JSONL")
    parser.add_argument("--predictions", required=False, help="Path to predictions JSONL")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_rows = load_jsonl(dataset_path)
    ds_errors, ds_warnings, task_ids = validate_dataset(dataset_rows)
    print_messages(ds_errors, ds_warnings, label=f"Dataset ({dataset_path})")

    total_errors = list(ds_errors)
    total_warnings = list(ds_warnings)

    if args.predictions:
        pred_path = Path(args.predictions)
        prediction_rows = load_jsonl(pred_path)
        pred_errors, pred_warnings = validate_predictions(prediction_rows, dataset_ids=task_ids)
        print_messages(pred_errors, pred_warnings, label=f"Predictions ({pred_path})")
        total_errors.extend(pred_errors)
        total_warnings.extend(pred_warnings)

    if total_errors:
        sys.exit(1)
    if args.strict and total_warnings:
        sys.exit(1)


if __name__ == "__main__":
    main()
