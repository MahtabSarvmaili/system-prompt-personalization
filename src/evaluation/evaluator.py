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
) -> EvaluatedResult:
    """Compute evaluation metrics from a stored RAGResult.

    Retrieval metrics (recall, precision, mrr, f1) require gold_titles.
    EM and answer_metrics require gold_answer. Either may be absent independently.

    If chunk metadata contains a 'title' key (MetaRAG), retrieval is scored
    using that metadata. Otherwise, the title is matched against the chunk text
    (BaseRAG, where chunks embed "Title: ..." in the body).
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
                result.retrieved_chunks_metadata, result.gold_titles, result.k
            )
        else:
            retrieval = compute_retrieval_metrics_from_chunks(
                result.retrieved_chunks, result.gold_titles, result.k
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
