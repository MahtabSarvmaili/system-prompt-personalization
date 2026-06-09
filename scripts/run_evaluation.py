"""Standalone evaluation script: reads result.json files and writes an evaluation report."""

import argparse
import json
import logging
import os
import sys
from datetime import datetime

from core.schemas import EvaluatedResult, GoldEvidence, RAGResult
from evaluation.evaluator import evaluate_from_result
from evaluation.report_writer import write_report

logger = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUNS_DIR = os.path.join(_REPO_ROOT, "results", "runs")
_EVALUATIONS_DIR = os.path.join(_REPO_ROOT, "results", "evaluations")


def _find_newest_result() -> str:
    """Walk results/runs/ and return the path to the most recent result.json."""
    candidates = []
    for dirpath, _, filenames in os.walk(_RUNS_DIR):
        if "result.json" in filenames:
            candidates.append(os.path.join(dirpath, "result.json"))
    if not candidates:
        raise FileNotFoundError(f"No result.json files found under {_RUNS_DIR!r}.")
    # Directory names are YYYY-MM-DD/HH-MM-SS, so lexicographic order is chronological.
    return sorted(candidates)[-1]


def _load_result(path: str) -> RAGResult:
    """Deserialize a result.json into a RAGResult."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    raw_evidence = data.get("gold_evidence")
    gold_evidence = (
        [
            GoldEvidence(title=e["title"], page_num=e.get("page_num"))
            for e in raw_evidence
        ]
        if raw_evidence is not None
        else None
    )

    return RAGResult(
        question_id=data["question_id"],
        question=data["question"],
        retrieved_chunks=data["retrieved_chunks"],
        generated_answer=data["generated_answer"],
        k=data["k"],
        gold_answer=data.get("gold_answer"),
        gold_titles=data.get("gold_titles"),
        gold_answer_aliases=data.get("gold_answer_aliases"),
        retrieved_chunks_metadata=data.get("retrieved_chunks_metadata"),
        gold_evidence=gold_evidence,
    )


def _build_output_path() -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    return os.path.join(_EVALUATIONS_DIR, timestamp, "evaluation_report.json")


def _print_summary(evaluated: list[EvaluatedResult]) -> None:
    print(f"\nEvaluated {len(evaluated)} result(s):")
    for e in evaluated:
        metrics = []
        if e.recall is not None:
            metrics.append(f"Recall={e.recall:.4f}")
        if e.precision is not None:
            metrics.append(f"Precision={e.precision:.4f}")
        if e.mrr is not None:
            metrics.append(f"MRR={e.mrr:.4f}")
        if e.f1 is not None:
            metrics.append(f"F1={e.f1:.4f}")
        if e.em is not None:
            metrics.append(f"EM={e.em}")
        if e.answer_metrics is not None and e.answer_metrics.rouge is not None:
            rouge_l = e.answer_metrics.rouge.rouge_l
            if rouge_l is not None:
                metrics.append(f"ROUGE-L={rouge_l:.4f}")
        if e.answer_metrics is not None and e.answer_metrics.bertscore is not None:
            bertscore_f1 = e.answer_metrics.bertscore.f1
            if bertscore_f1 is not None:
                metrics.append(f"BERTScore-F1={bertscore_f1:.4f}")
        metric_str = "  ".join(metrics) if metrics else "(no metrics computed)"
        print(f"  [{e.result.question_id}]  {metric_str}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Evaluate one or more RAG run outputs and write a report."
    )
    parser.add_argument(
        "results",
        nargs="*",
        metavar="result.json",
        help="Paths to result.json files. Defaults to the newest run.",
    )
    parser.add_argument(
        "--numeric-em",
        action="store_true",
        default=False,
        help=(
            "Enable numeric Exact Match: answers that parse as numbers are "
            "compared with a relative tolerance instead of exact string matching. "
            "Recommended for FinanceBench."
        ),
    )
    parser.add_argument(
        "--numeric-tolerance",
        type=float,
        default=0.01,
        metavar="TOL",
        help="Relative tolerance for numeric EM comparison (default: 0.01 = 1%%).",
    )
    args = parser.parse_args()

    if args.results:
        paths = args.results
    else:
        try:
            paths = [_find_newest_result()]
            logger.info("No input specified — using newest run: %s", paths[0])
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            sys.exit(1)

    raw_results = []
    for path in paths:
        try:
            raw_results.append(_load_result(path))
        except (FileNotFoundError, KeyError) as exc:
            logger.error("Failed to load %s: %s", path, exc)
            sys.exit(1)

    evaluated = [
        evaluate_from_result(
            r,
            numeric_em=args.numeric_em,
            numeric_tolerance=args.numeric_tolerance,
        )
        for r in raw_results
    ]

    output_path = _build_output_path()
    write_report(evaluated, output_path)
    logger.info("Report written to %s", output_path)

    _print_summary(evaluated)


if __name__ == "__main__":
    main()
