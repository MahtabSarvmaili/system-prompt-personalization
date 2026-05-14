"""Convenience wrappers that compute all retrieval and answer metrics."""

from langchain_core.documents import Document

from evaluation.metrics_generation import compute_answer_metrics
from evaluation.metrics_retrieval import (
    compute_retrieval_metrics,
    compute_retrieval_metrics_without_metadata,
)


def compute_all_metrics(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    response: str,
    gold_answer: str,
    top_k: int,
) -> dict[str, float]:
    retrieval = compute_retrieval_metrics(retrieved_docs, gold_titles, top_k)
    answer = compute_answer_metrics(
        response, gold_answer, retrieval["precision"], retrieval["recall"]
    )
    return {**retrieval, **answer}


def compute_all_metrics_without_metadata(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    response: str,
    gold_answer: str,
    top_k: int,
) -> dict[str, float]:
    retrieval = compute_retrieval_metrics_without_metadata(
        retrieved_docs, gold_titles, top_k
    )
    answer = compute_answer_metrics(
        response, gold_answer, retrieval["precision"], retrieval["recall"]
    )
    return {**retrieval, **answer}
