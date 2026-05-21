"""Retrieval quality metrics: Recall@K, Precision@K, and MRR."""


def compute_retrieval_metrics_from_chunks(
    chunks: list[str],
    gold_titles: list[str],
    top_k: int,
) -> dict[str, float]:
    """Score retrieval by matching gold titles in stored chunk strings."""
    successful_retrievals = 0
    relevant_found = False
    mrr = 0.0

    for rank, chunk in enumerate(chunks, start=1):
        is_relevant = any(
            f"Title: {gold_title}" in chunk for gold_title in gold_titles
        )

        if is_relevant:
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful_retrievals / len(gold_titles) if gold_titles else 0.0
    precision = successful_retrievals / top_k if top_k > 0 else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr}


def compute_retrieval_metrics_from_metadata(
    chunks_metadata: list[dict],
    gold_titles: list[str],
    top_k: int,
) -> dict[str, float]:
    """Score retrieval using the 'title' key in stored chunk metadata dicts."""
    successful_retrievals = 0
    relevant_found = False
    mrr = 0.0

    for rank, meta in enumerate(chunks_metadata, start=1):
        doc_title = meta.get("title", "")
        is_relevant = any(gold_title in doc_title for gold_title in gold_titles)

        if is_relevant:
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful_retrievals / len(gold_titles) if gold_titles else 0.0
    precision = successful_retrievals / top_k if top_k > 0 else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr}
