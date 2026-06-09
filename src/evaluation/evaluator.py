"""Convenience wrappers that compute all retrieval and answer metrics."""

from core.schemas import EvaluatedResult, RAGResult
from evaluation.metric_config import DEFAULT_METRIC_CONFIG, MetricConfig
from evaluation.metrics_generation import compute_answer_metrics
from evaluation.metrics_retrieval import (
    compute_retrieval_metrics_from_chunks,
    compute_retrieval_metrics_from_metadata,
)
from evaluation.metrics_semantic import compute_semantic_answer_metrics


def evaluate_from_result(
    result: RAGResult,
    metric_config: MetricConfig = DEFAULT_METRIC_CONFIG,
    *,
    numeric_em: bool = False,
    numeric_tolerance: float = 0.01,
) -> EvaluatedResult:
    """Compute evaluation metrics from a stored RAGResult.

    Retrieval metrics (recall, precision, mrr, f1) require gold_titles.
    EM and answer_metrics require gold_answer. Either may be absent independently.

    If chunk metadata contains a 'title' key (MetaRAG), retrieval is scored
    using that metadata. Otherwise, the title is matched against the chunk text
    (BaseRAG, where chunks embed "Title: ..." in the body).

    When ``gold_evidence`` is present on the result, retrieval scoring uses
    page-level matching (title + page number) where page numbers are available,
    falling back to title-only for evidence items without a page number.

    When ``numeric_em=True``, answers that parse as numbers are compared with
    a relative tolerance rather than exact string matching.
    """
    recall = precision = mrr = f1 = em = None
    answer_metrics = None

    if result.gold_titles is not None:
        has_title_metadata = (
            result.retrieved_chunks_metadata is not None
            and any("title" in m for m in result.retrieved_chunks_metadata)
        )
        if has_title_metadata:
            retrieval = compute_retrieval_metrics_from_metadata(
                result.retrieved_chunks_metadata,
                result.gold_titles,
                result.k,
                gold_evidence=result.gold_evidence,
            )
        else:
            retrieval = compute_retrieval_metrics_from_chunks(
                result.retrieved_chunks,
                result.gold_titles,
                result.k,
                gold_evidence=result.gold_evidence,
            )
        recall = retrieval["recall"]
        precision = retrieval["precision"]
        mrr = retrieval["mrr"]
        answer = compute_answer_metrics(
            result.generated_answer,
            result.gold_answer,
            precision,
            recall,
            result.gold_answer_aliases,
            numeric_em=numeric_em,
            numeric_tolerance=numeric_tolerance,
        )
        em = answer["em"]
        f1 = answer["f1"]
    elif result.gold_answer is not None:
        cleaned = compute_answer_metrics(
            result.generated_answer,
            result.gold_answer,
            0.0,
            0.0,
            result.gold_answer_aliases,
            numeric_em=numeric_em,
            numeric_tolerance=numeric_tolerance,
        )
        em = cleaned["em"]

    if result.gold_answer is not None:
        answer_metrics = compute_semantic_answer_metrics(
            result.generated_answer,
            result.gold_answer,
            result.gold_answer_aliases,
            metric_config,
        )

    return EvaluatedResult(
        result=result,
        recall=recall,
        precision=precision,
        mrr=mrr,
        em=em,
        f1=f1,
        answer_metrics=answer_metrics,
    )
