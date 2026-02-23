#!/usr/bin/env python3

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def get_field(obj: Any, dotted_path: str, default: Any = None) -> Any:
    if dotted_path is None or dotted_path == "":
        return obj
    cur: Any = obj
    for part in dotted_path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
            continue
        if isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError:
                return default
            if idx < 0 or idx >= len(cur):
                return default
            cur = cur[idx]
            continue
        return default
    return cur


def to_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    return [value]


def to_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("bool is not a valid numeric value")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value.strip())
    raise ValueError(f"Cannot convert {type(value)} to float")


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_exact_match(pred: Any, truth: Any, _: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    return (1.0 if pred == truth else 0.0), {"pred": pred, "truth": truth}


def score_class_accuracy(pred: Any, truth: Any, _: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    if pred is None or truth is None:
        return 0.0, {"pred": pred, "truth": truth, "error": "missing_label"}
    return (1.0 if str(pred).strip().lower() == str(truth).strip().lower() else 0.0), {
        "pred": pred,
        "truth": truth,
    }


def score_numeric_tolerance(pred: Any, truth: Any, config: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    tolerance = float(config.get("tolerance", 0.0))
    try:
        pred_f = to_float(pred)
        truth_f = to_float(truth)
    except ValueError:
        return 0.0, {"pred": pred, "truth": truth, "tolerance": tolerance, "error": "non_numeric"}
    diff = abs(pred_f - truth_f)
    return (1.0 if diff <= tolerance else 0.0), {
        "pred": pred_f,
        "truth": truth_f,
        "tolerance": tolerance,
        "abs_diff": diff,
    }


def score_set_f1(pred: Any, truth: Any, _: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    pred_set = {str(x) for x in to_list(pred)}
    truth_set = {str(x) for x in to_list(truth)}

    if not pred_set and not truth_set:
        return 1.0, {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_set or not truth_set:
        return 0.0, {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_set.intersection(truth_set))
    precision = tp / len(pred_set)
    recall = tp / len(truth_set)
    if precision + recall == 0:
        return 0.0, {"precision": precision, "recall": recall, "f1": 0.0}
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, {"precision": precision, "recall": recall, "f1": f1}


def _dcg(pred_ranked: List[Any], relevance: Dict[str, float], k: int) -> float:
    total = 0.0
    for idx, item in enumerate(pred_ranked[:k], start=1):
        rel = float(relevance.get(str(item), 0.0))
        total += ((2 ** rel) - 1) / math.log2(idx + 1)
    return total


def score_ranking_ndcg_at_k(pred: Any, truth: Any, config: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    k = int(config.get("k", 5))
    pred_ranked = to_list(pred)
    relevance_raw = truth or {}
    if not isinstance(relevance_raw, dict):
        return 0.0, {"error": "truth_relevance_not_dict"}

    relevance = {str(k_): float(v_) for k_, v_ in relevance_raw.items()}
    if not relevance:
        return 0.0, {"error": "empty_truth_relevance"}

    dcg = _dcg(pred_ranked, relevance, k)
    ideal_ranked = [item for item, _ in sorted(relevance.items(), key=lambda kv: kv[1], reverse=True)]
    idcg = _dcg(ideal_ranked, relevance, k)
    if idcg == 0:
        return 0.0, {"dcg": dcg, "idcg": idcg, "k": k, "error": "zero_idcg"}

    ndcg = dcg / idcg
    return clamp01(ndcg), {"dcg": dcg, "idcg": idcg, "ndcg": ndcg, "k": k}


def score_judge_score(pred: Any, _: Any, __: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    try:
        return clamp01(to_float(pred)), {"judge_score": pred}
    except ValueError:
        return 0.0, {"judge_score": pred, "error": "non_numeric"}


SCORERS = {
    "exact_match": score_exact_match,
    "class_accuracy": score_class_accuracy,
    "numeric_tolerance": score_numeric_tolerance,
    "set_f1": score_set_f1,
    "ranking_ndcg_at_k": score_ranking_ndcg_at_k,
    "judge_score": score_judge_score,
}


def score_task(task: Dict[str, Any], prediction: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    scoring = task.get("scoring", {})
    metric = scoring.get("metric")
    if metric not in SCORERS:
        return 0.0, {"error": f"unsupported_metric:{metric}"}
    if prediction is None:
        return 0.0, {"error": "missing_prediction"}

    response = prediction.get("response", {})
    ground_truth = task.get("ground_truth", {})
    pred_field = scoring.get("prediction_field")
    truth_field = scoring.get("truth_field")
    pred_value = get_field(response, pred_field, None)
    truth_value = get_field(ground_truth, truth_field, None)

    score, details = SCORERS[metric](pred_value, truth_value, scoring)
    return clamp01(score), details


def safe_mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return vals[lower]
    frac = pos - lower
    return vals[lower] * (1 - frac) + vals[upper] * frac


def evaluate(dataset_rows: List[Dict[str, Any]], prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    prediction_by_id = {row.get("id"): row for row in prediction_rows if row.get("id") is not None}
    results: List[Dict[str, Any]] = []

    total_weighted = 0.0
    total_weight = 0.0
    missing_predictions = 0

    category_bucket: Dict[str, Dict[str, float]] = defaultdict(lambda: {"sum": 0.0, "weight": 0.0})
    metric_bucket: Dict[str, Dict[str, float]] = defaultdict(lambda: {"sum": 0.0, "weight": 0.0})

    latency_ms_values: List[float] = []
    total_cost_usd = 0.0
    tokens_in = 0
    tokens_out = 0

    for task in dataset_rows:
        task_id = task.get("id")
        category = task.get("category", "unknown")
        scoring = task.get("scoring", {})
        metric = scoring.get("metric", "unknown")
        weight = float(scoring.get("weight", 1.0))

        prediction = prediction_by_id.get(task_id)
        if prediction is None:
            missing_predictions += 1
        score, details = score_task(task, prediction)

        total_weighted += score * weight
        total_weight += weight
        category_bucket[category]["sum"] += score * weight
        category_bucket[category]["weight"] += weight
        metric_bucket[metric]["sum"] += score * weight
        metric_bucket[metric]["weight"] += weight

        if prediction is not None:
            lat_val = prediction.get("latency_ms")
            if isinstance(lat_val, (int, float)):
                latency_ms_values.append(float(lat_val))
            cost_val = prediction.get("cost_usd")
            if isinstance(cost_val, (int, float)):
                total_cost_usd += float(cost_val)
            in_val = prediction.get("tokens_in")
            if isinstance(in_val, int):
                tokens_in += in_val
            out_val = prediction.get("tokens_out")
            if isinstance(out_val, int):
                tokens_out += out_val

        results.append(
            {
                "id": task_id,
                "category": category,
                "metric": metric,
                "weight": weight,
                "score": score,
                "details": details,
            }
        )

    overall_score = (total_weighted / total_weight) if total_weight else 0.0
    category_scores = {
        cat: (vals["sum"] / vals["weight"] if vals["weight"] else 0.0)
        for cat, vals in sorted(category_bucket.items())
    }
    metric_scores = {
        name: (vals["sum"] / vals["weight"] if vals["weight"] else 0.0)
        for name, vals in sorted(metric_bucket.items())
    }

    report = {
        "tasks_total": len(dataset_rows),
        "tasks_scored": len(results),
        "missing_predictions": missing_predictions,
        "overall_score": overall_score,
        "category_scores": category_scores,
        "metric_scores": metric_scores,
        "telemetry": {
            "mean_latency_ms": safe_mean(latency_ms_values),
            "p95_latency_ms": percentile(latency_ms_values, 0.95),
            "total_cost_usd": total_cost_usd,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        },
        "per_task": results,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trading benchmark predictions.")
    parser.add_argument("--dataset", required=True, help="Path to tasks JSONL")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    parser.add_argument("--report-out", required=False, help="Optional output path for full JSON report")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    predictions_path = Path(args.predictions)

    dataset_rows = load_jsonl(dataset_path)
    prediction_rows = load_jsonl(predictions_path)
    report = evaluate(dataset_rows, prediction_rows)

    print(f"Dataset: {dataset_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Tasks: {report['tasks_total']} | Missing predictions: {report['missing_predictions']}")
    print(f"Overall score: {report['overall_score']:.4f}")
    print("Category scores:")
    for cat, score in report["category_scores"].items():
        print(f"  - {cat}: {score:.4f}")
    print("Metric scores:")
    for metric, score in report["metric_scores"].items():
        print(f"  - {metric}: {score:.4f}")
    telemetry = report["telemetry"]
    print(
        "Telemetry: "
        f"mean_latency_ms={telemetry['mean_latency_ms']:.1f}, "
        f"p95_latency_ms={telemetry['p95_latency_ms']:.1f}, "
        f"total_cost_usd={telemetry['total_cost_usd']:.4f}, "
        f"tokens_in={telemetry['tokens_in']}, "
        f"tokens_out={telemetry['tokens_out']}"
    )

    if args.report_out:
        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report JSON to {report_path}")


if __name__ == "__main__":
    main()

