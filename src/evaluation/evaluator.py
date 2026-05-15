"""Convenience wrappers that compute all retrieval and answer metrics."""

from core.schemas import EvaluatedResult, RAGResult
from evaluation.metrics_generation import compute_answer_metrics
from evaluation.metrics_retrieval import (
    compute_retrieval_metrics_from_chunks,
    compute_retrieval_metrics_from_metadata,
)


def evaluate_from_result(result: RAGResult) -> EvaluatedResult:
    """Compute evaluation metrics from a stored RAGResult.

    Retrieval metrics (recall, precision, mrr, f1) require gold_titles.
    EM requires gold_answer. Either may be absent independently.

    If chunk metadata contains a 'title' key (MetaRAG), retrieval is scored
    using that metadata. Otherwise, the title is matched against the chunk text
    (BaseRAG, where chunks embed "Title: ..." in the body).
    """
    recall = precision = mrr = f1 = em = None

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

    return EvaluatedResult(
        result=result,
        recall=recall,
        precision=precision,
        mrr=mrr,
        em=em,
        f1=f1,
    )
