"""
core/evaluation.py

All retrieval and answer-quality metrics live here.
These functions are dataset-agnostic: they operate on plain strings
and Document metadata, so any RAG implementation can call them
without modification.

Metrics implemented:
  - Recall@K        fraction of gold documents found in top-K results
  - Precision@K     fraction of top-K results that are relevant
  - MRR             reciprocal rank of the first relevant result
  - Exact Match     1 if the cleaned response matches the gold answer
  - F1              harmonic mean of precision and recall
"""

import logging
import strip_markdown
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Punctuation to strip before exact-match comparison.
_PUNCTUATION_MAP = str.maketrans("", "", "!?.,;\"'()")


def compute_retrieval_metrics(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    top_k: int,
) -> dict[str, float]:
    """
    Compute Recall@K, Precision@K, and MRR for a single query.

    A retrieved document is considered relevant if any of the gold
    supporting-fact titles appears in its "title" metadata field.

    Args:
        retrieved_docs: Ordered list of Documents returned by similarity search.
        gold_titles:    List of supporting-fact titles from the dataset item.
        top_k:          The K used for the similarity search (denominator for precision).

    Returns:
        Dict with keys: "recall", "precision", "mrr".
    """
    successful_retrievals = 0
    relevant_found = False
    mrr = 0.0

    for rank, doc in enumerate(retrieved_docs, start=1):
        doc_title = doc.metadata.get("title", "")
        is_relevant = any(gold_title in doc_title for gold_title in gold_titles)

        if is_relevant:
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful_retrievals / len(gold_titles) if gold_titles else 0.0
    precision = successful_retrievals / top_k if top_k > 0 else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr}

def compute_retrieval_metrics_without_metadata(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    top_k: int,
) -> dict[str, float]:
    """
    Compute Recall@K, Precision@K, and MRR for a single query.

    A retrieved document is considered relevant if any of the gold
    supporting-fact titles appears in its content. This is a fallback for
    implementations that don't have title metadata.

    Args:
        retrieved_docs: Ordered list of Documents returned by similarity search.
        gold_titles:    List of supporting-fact titles from the dataset item.
        top_k:          The K used for the similarity search (denominator for precision).

    Returns:
        Dict with keys: "recall", "precision", "mrr".
    """
    successful_retrievals = 0
    relevant_found = False
    mrr = 0.0

    for rank, doc in enumerate(retrieved_docs, start=1):
        is_relevant = any(f"Title: {gold_title}" in doc.page_content for gold_title in gold_titles)

        if is_relevant:
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful_retrievals / len(gold_titles) if gold_titles else 0.0
    precision = successful_retrievals / top_k if top_k > 0 else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr}

def compute_answer_metrics(
    response: str,
    gold_answer: str,
    precision: float,
    recall: float,
) -> dict[str, float]:
    """
    Compute Exact Match and F1 for a generated answer.

    Both strings are lowercased and stripped of punctuation and markdown
    before comparison, matching standard QA evaluation practice.

    Args:
        response:     Raw model response string.
        gold_answer:  Ground-truth answer from the dataset.
        precision:    Precision@K (used for F1 calculation).
        recall:       Recall@K   (used for F1 calculation).

    Returns:
        Dict with keys: "em", "f1".
    """
    cleaned_response = (
        strip_markdown.strip_markdown(response.translate(_PUNCTUATION_MAP))
        .strip()
        .lower()
    )
    cleaned_gold = gold_answer.strip().lower()

    em = 1 if cleaned_response == cleaned_gold else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"em": em, "f1": f1}


def compute_all_metrics(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    response: str,
    gold_answer: str,
    top_k: int,
) -> dict[str, float]:
    """
    Convenience wrapper: compute and merge all metrics in one call.

    Returns a flat dict with keys: recall, precision, mrr, em, f1.
    """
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
    """
    Convenience wrapper: compute and merge all metrics in one call.

    Returns a flat dict with keys: recall, precision, mrr, em, f1.
    """
    retrieval = compute_retrieval_metrics_without_metadata(retrieved_docs, gold_titles, top_k)
    answer = compute_answer_metrics(
        response, gold_answer, retrieval["precision"], retrieval["recall"]
    )
    return {**retrieval, **answer}