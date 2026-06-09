"""Retrieval quality metrics: Recall@K, Precision@K, and MRR.

When ``gold_evidence`` (a list of :class:`~core.schemas.GoldEvidence`) is
supplied to the metadata variant, matching is tightened to require both title
*and* page number to agree (for evidence items that carry a page number).
Callers that do not supply ``gold_evidence`` get the same title-only behaviour
as before, keeping existing pipelines fully backward compatible.
"""

from __future__ import annotations

from core.schemas import GoldEvidence


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _title_matches_chunk(chunk_text: str, title: str) -> bool:
    return f"Title: {title}" in chunk_text


def _title_matches_meta(meta: dict, title: str) -> bool:
    doc_title = meta.get("title", "")
    return title in doc_title


def _evidence_matches_chunk(chunk_text: str, ev: GoldEvidence) -> bool:
    if not _title_matches_chunk(chunk_text, ev.title):
        return False
    if ev.page_num is None:
        return True
    return f"Page: {ev.page_num}" in chunk_text


def _evidence_matches_meta(meta: dict, ev: GoldEvidence) -> bool:
    if not _title_matches_meta(meta, ev.title):
        return False
    if ev.page_num is None:
        return True
    return meta.get("page_num") == ev.page_num


def _compute_metrics(
    n_targets: int,
    top_k: int,
    match_flags: list[bool],
) -> dict[str, float]:
    """Shared recall / precision / MRR calculation from a list of per-chunk match flags."""
    successful = 0
    relevant_found = False
    mrr = 0.0

    for rank, matched in enumerate(match_flags, start=1):
        if matched:
            successful += 1
            if not relevant_found:
                mrr = 1.0 / rank
                relevant_found = True

    recall = successful / n_targets if n_targets > 0 else 0.0
    precision = successful / top_k if top_k > 0 else 0.0
    return {"recall": recall, "precision": precision, "mrr": mrr}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_retrieval_metrics_from_chunks(
    chunks: list[str],
    gold_titles: list[str],
    top_k: int,
    gold_evidence: list[GoldEvidence] | None = None,
) -> dict[str, float]:
    """Score retrieval by matching gold evidence (or titles) in stored chunk strings.

    When ``gold_evidence`` is provided and any evidence item carries a
    ``page_num``, a chunk must contain both ``"Title: <title>"`` and
    ``"Page: <page_num>"`` to count as a hit for that evidence item.
    The denominator for recall is ``len(gold_evidence)`` in that case.

    Falls back to title-only matching when ``gold_evidence`` is ``None``.
    """
    if gold_evidence is not None:
        match_flags = [
            any(_evidence_matches_chunk(chunk, ev) for ev in gold_evidence)
            for chunk in chunks
        ]
        return _compute_metrics(len(gold_evidence), top_k, match_flags)

    # Legacy title-only path (HotpotQA, TriviaQA, KILT).
    match_flags = [
        any(_title_matches_chunk(chunk, t) for t in gold_titles)
        for chunk in chunks
    ]
    return _compute_metrics(len(gold_titles), top_k, match_flags)


def compute_retrieval_metrics_from_metadata(
    chunks_metadata: list[dict],
    gold_titles: list[str],
    top_k: int,
    gold_evidence: list[GoldEvidence] | None = None,
) -> dict[str, float]:
    """Score retrieval using the 'title' (and optionally 'page_num') chunk metadata.

    When ``gold_evidence`` is provided and any evidence item carries a
    ``page_num``, a chunk's metadata must match both title and page number.

    Falls back to title-only matching when ``gold_evidence`` is ``None``.
    """
    if gold_evidence is not None:
        match_flags = [
            any(_evidence_matches_meta(meta, ev) for ev in gold_evidence)
            for meta in chunks_metadata
        ]
        return _compute_metrics(len(gold_evidence), top_k, match_flags)

    # Legacy title-only path.
    match_flags = [
        any(_title_matches_meta(meta, t) for t in gold_titles)
        for meta in chunks_metadata
    ]
    return _compute_metrics(len(gold_titles), top_k, match_flags)
