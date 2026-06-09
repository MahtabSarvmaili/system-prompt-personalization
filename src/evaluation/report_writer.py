"""Write evaluation results and comparison reports to disk."""

import json
import os
from typing import Any

from core.schemas import EvaluatedResult
from evaluation.metric_config import DEFAULT_METRIC_CONFIG, MetricConfig


def write_report(
    evaluated: list[EvaluatedResult],
    output_path: str,
    metric_config: MetricConfig = DEFAULT_METRIC_CONFIG,
) -> None:
    """Write an evaluation report to JSON at output_path."""
    report = {
        "metric_config": metric_config.to_dict(),
        "results": [_to_dict(e) for e in evaluated],
        "aggregate": _aggregate(evaluated),
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def _to_dict(e: EvaluatedResult) -> dict[str, Any]:
    result = {
        **e.result.to_dict(),
        "recall": e.recall,
        "precision": e.precision,
        "mrr": e.mrr,
        "em": e.em,
        "f1": e.f1,
    }
    if e.answer_metrics is not None:
        result["answer_metrics"] = e.answer_metrics.to_dict()
    return result


def _aggregate(evaluated: list[EvaluatedResult]) -> dict[str, Any]:
    def mean_of(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return sum(present) / len(present) if present else None

    agg: dict[str, Any] = {
        "n": len(evaluated),
        "mean_recall": mean_of([e.recall for e in evaluated]),
        "mean_precision": mean_of([e.precision for e in evaluated]),
        "mean_mrr": mean_of([e.mrr for e in evaluated]),
        "mean_f1": mean_of([e.f1 for e in evaluated]),
    }

    em_values = [e.em for e in evaluated if e.em is not None]
    if em_values:
        agg["exact_match_count"] = sum(em_values)
        agg["exact_match_rate"] = sum(em_values) / len(em_values)

    answer_metrics = [e.answer_metrics for e in evaluated if e.answer_metrics is not None]
    if answer_metrics:
        agg["n_with_answer_metrics"] = len(answer_metrics)
        agg["mean_rouge_1"] = mean_of(
            [m.rouge.rouge_1 for m in answer_metrics if m.rouge is not None]
        )
        agg["mean_rouge_2"] = mean_of(
            [m.rouge.rouge_2 for m in answer_metrics if m.rouge is not None]
        )
        agg["mean_rouge_l"] = mean_of(
            [m.rouge.rouge_l for m in answer_metrics if m.rouge is not None]
        )
        agg["mean_bertscore_precision"] = mean_of(
            [m.bertscore.precision for m in answer_metrics if m.bertscore is not None]
        )
        agg["mean_bertscore_recall"] = mean_of(
            [m.bertscore.recall for m in answer_metrics if m.bertscore is not None]
        )
        agg["mean_bertscore_f1"] = mean_of(
            [m.bertscore.f1 for m in answer_metrics if m.bertscore is not None]
        )

    return agg
