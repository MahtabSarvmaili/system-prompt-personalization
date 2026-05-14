"""Retrieval quality metrics: Recall@K, Precision@K, and MRR."""

from langchain_core.documents import Document


def compute_retrieval_metrics(
    retrieved_docs: list[Document],
    gold_titles: list[str],
    top_k: int,
) -> dict[str, float]:
    """Score retrieval using title metadata on each document."""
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
    """Score retrieval by matching gold titles in document page_content."""
    successful_retrievals = 0
    relevant_found = False
    mrr = 0.0

    for rank, doc in enumerate(retrieved_docs, start=1):
        is_relevant = any(
            f"Title: {gold_title}" in doc.page_content for gold_title in gold_titles
        )

        if is_relevant:
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful_retrievals / len(gold_titles) if gold_titles else 0.0
    precision = successful_retrievals / top_k if top_k > 0 else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr}
