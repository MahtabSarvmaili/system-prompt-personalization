"""Dataset loading, deduplication, and context conversion for biomedical PoC datasets.

Supports two source datasets:

BioASQ (Task B format)
    Files are stored in ``data/biomedical/BioASQ/`` with the shape::

        {"questions": [
            {
                "id": "...",
                "body": "...",
                "type": "factoid" | "list" | "yesno" | ...,
                "snippets": [{"text": "...", "document": "http://.../pubmed/..."}, ...],
                "ideal_answer": ["..."],
                ...
            },
            ...
        ]}

    Multiple JSON files in the directory are merged before sampling.

MASH-QA (WebMD SQuAD v2 format)
    Files are stored in ``data/biomedical/MASH-QA/`` with the shape::

        {"version": "2.0", "data": [
            {
                "title": "https://www.webmd.com/...",
                "paragraphs": [
                    {
                        "context": "<full article text>",
                        "qas": [
                            {
                                "id": "...",
                                "question": "...",
                                "is_impossible": false,
                                "answers": [{"text": "...", ...}],
                            },
                            ...
                        ]
                    }
                ]
            },
            ...
        ]}

    Each article has exactly one paragraph and may contain multiple QA items.
    Sampling picks one QA item per article (the first valid one) to maximise
    context diversity.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SOURCE_DATA = Path(__file__).resolve().parents[2] / "data" / "biomedical"
DEFAULT_BIOASQ_DIR = _SOURCE_DATA / "BioASQ"
DEFAULT_MASHQA_DIR = _SOURCE_DATA / "MASH-QA"
_DEFAULT_ALLOWED_TYPES = frozenset({"factoid", "list"})
_PMID_RE = re.compile(r"/pubmed/(\d+)")


@dataclass
class BioASQRecord:
    """A single BioASQ question with its snippets and reference answers."""

    bioasq_id: str
    body: str
    question_type: str
    snippets: list[dict[str, Any]] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    ideal_answers: list[str] = field(default_factory=list)
    exact_answer: Any = None

    @property
    def ideal_answer(self) -> str:
        """First ideal answer string, for use as a generation hint."""
        return self.ideal_answers[0] if self.ideal_answers else ""

    def to_contexts(self) -> list[dict[str, Any]]:
        """Convert BioASQ snippets to pipeline context dicts."""
        return snippets_to_contexts(self.snippets)


def _pmid_from_document(document: str) -> str:
    match = _PMID_RE.search(document)
    return match.group(1) if match else ""


def snippets_to_contexts(snippets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map BioASQ snippet dicts to the context format used by the pipeline.

    Each context dict matches the shape expected by ``contexts_to_documents``
    in ``step1_prepare_conversations_and_personas.py``:
    ``{"document_id": str, "text": str, "title": str}``.

    Duplicate snippet texts (same document + text prefix) are removed while
    preserving source order.
    """
    seen: set[str] = set()
    contexts: list[dict[str, Any]] = []
    for snippet in snippets:
        text = str(snippet.get("text", "")).strip()
        if not text:
            continue
        document = str(snippet.get("document", "") or "").strip()
        pmid = _pmid_from_document(document)
        document_id = f"pmid-{pmid}" if pmid else document or "unknown"
        dedup_key = f"{document_id}::{text[:120]}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        contexts.append({
            "document_id": document_id,
            "text": text,
            "title": document,
        })
    return contexts


def _extract_ideal_answers(raw: Any) -> list[str]:
    """Return all ideal answer strings from a BioASQ ``ideal_answer`` field."""
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return []


def _extract_exact_answer(raw: Any) -> Any:
    """Return the BioASQ ``exact_answer`` value, preserving its original shape."""
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    if isinstance(raw, list):
        return raw
    return raw


def load_bioasq_questions(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and merge all questions from BioASQ JSON files in ``data_dir``.

    Args:
        data_dir: Directory containing ``*.json`` BioASQ golden files.
                  Defaults to ``data/biomedical/BioASQ``.

    Returns:
        A flat list of raw question dicts from all files.

    Raises:
        FileNotFoundError: If the directory does not exist or contains no JSON files.
        ValueError: If a JSON file is missing a top-level ``questions`` list.
    """
    directory = Path(data_dir) if data_dir is not None else DEFAULT_BIOASQ_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"BioASQ data directory not found: {directory}")

    json_paths = sorted(directory.glob("*.json"))
    if not json_paths:
        raise FileNotFoundError(f"No JSON files found in BioASQ data directory: {directory}")

    questions: list[dict[str, Any]] = []
    for path in json_paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        batch = payload.get("questions")
        if not isinstance(batch, list):
            raise ValueError(f"Expected top-level 'questions' list in {path}")
        questions.extend(batch)

    return questions


def load_bioasq_sample(
    n: int | None = None,
    *,
    seed: int = 42,
    data_dir: Path | str | None = None,
    allowed_types: frozenset[str] | None = _DEFAULT_ALLOWED_TYPES,
    exclude_ids: frozenset[str] | None = None,
) -> list[BioASQRecord]:
    """Load a reproducible sample of BioASQ records from local JSON files.

    Applies the following transformations in order:
    1. Optionally filter to ``allowed_types`` (default: factoid and list).
    2. Deduplicate on the question body (case-insensitive).
    3. Optionally remove records whose ``id`` is in ``exclude_ids``.
    4. Shuffle with ``seed`` and take the first ``n`` records (or all when
       ``n`` is ``None``).

    Args:
        n: Number of records to return. Pass ``None`` to return the full
            shuffled pool after filtering.
        seed: Random seed for reproducible sampling.
        data_dir: Directory containing BioASQ golden JSON files.
        allowed_types: Question types to include. Pass ``None`` to include all types.
        exclude_ids: BioASQ record IDs to omit from the sampling pool. When every
            record is excluded, returns an empty list instead of raising.

    Returns:
        A list of at most ``n`` ``BioASQRecord`` instances (or the full pool
        when ``n`` is ``None``).

    Raises:
        FileNotFoundError: If ``data_dir`` is missing or contains no JSON files.
        ValueError: If no records remain after filtering (excluding the
            all-excluded case handled by returning an empty list).
    """
    raw_questions = load_bioasq_questions(data_dir)

    filtered = raw_questions
    if allowed_types is not None:
        filtered = [
            row for row in raw_questions
            if str(row.get("type", "")).lower() in allowed_types
        ]

    if not filtered:
        type_msg = f" with type in {sorted(allowed_types)}" if allowed_types else ""
        raise ValueError(f"No BioASQ records{type_msg} found in {data_dir or DEFAULT_BIOASQ_DIR}.")

    seen_bodies: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in filtered:
        body_key = str(row.get("body", "")).lower().strip()
        if body_key and body_key not in seen_bodies:
            seen_bodies.add(body_key)
            deduped.append(row)

    if not deduped:
        raise ValueError("No unique BioASQ questions remain after deduplication.")

    if exclude_ids:
        deduped = [
            row for row in deduped
            if str(row.get("id", "")).strip() not in exclude_ids
        ]
        if not deduped:
            return []

    rng = random.Random(seed)
    rng.shuffle(deduped)
    selected = deduped if n is None else deduped[:n]

    records: list[BioASQRecord] = []
    for row in selected:
        snippets = row.get("snippets", [])
        if not isinstance(snippets, list):
            snippets = []
        records.append(BioASQRecord(
            bioasq_id=str(row.get("id", "")).strip(),
            body=str(row.get("body", "")).strip(),
            question_type=str(row.get("type", "")).lower(),
            snippets=[s for s in snippets if isinstance(s, dict)],
            documents=[
                str(document).strip()
                for document in row.get("documents", [])
                if str(document).strip()
            ],
            ideal_answers=_extract_ideal_answers(row.get("ideal_answer")),
            exact_answer=_extract_exact_answer(row.get("exact_answer")),
        ))

    return records


def load_bioasq_record_by_id(
    bioasq_id: str,
    data_dir: Path | str | None = None,
) -> "BioASQRecord | None":
    """Return the BioASQ record whose ``id`` matches *bioasq_id*, or ``None``.

    Scans all JSON files in *data_dir* and returns the first record whose
    ``id`` field equals *bioasq_id* (exact string match). Returns ``None``
    without raising if the ID is not found.

    Args:
        bioasq_id: The BioASQ question ID to look up.
        data_dir: Directory containing BioASQ golden JSON files.

    Raises:
        FileNotFoundError: If *data_dir* is missing or contains no JSON files.
        ValueError: If a JSON file is missing a top-level ``questions`` list.
    """
    for row in load_bioasq_questions(data_dir):
        if str(row.get("id", "")).strip() == bioasq_id:
            snippets = row.get("snippets", [])
            if not isinstance(snippets, list):
                snippets = []
            return BioASQRecord(
                bioasq_id=str(row.get("id", "")).strip(),
                body=str(row.get("body", "")).strip(),
                question_type=str(row.get("type", "")).lower(),
                snippets=[s for s in snippets if isinstance(s, dict)],
                documents=[
                    str(document).strip()
                    for document in row.get("documents", [])
                    if str(document).strip()
                ],
                ideal_answers=_extract_ideal_answers(row.get("ideal_answer")),
                exact_answer=_extract_exact_answer(row.get("exact_answer")),
            )
    return None


# ---------------------------------------------------------------------------
# MASH-QA
# ---------------------------------------------------------------------------


@dataclass
class MashQARecord:
    """A single MASH-QA question with its full WebMD article as context.

    ``answer_text`` is the verbatim answer span extracted from the article.
    It is stored in metadata for reference but is NOT used as an ideal-answer
    hint during conversation generation — the LLM is grounded solely in the
    full article context.
    """

    mashqa_id: str
    question: str
    context: str
    answer_text: str
    article_url: str = ""

    def to_contexts(self) -> list[dict[str, Any]]:
        """Return the WebMD article as a single pipeline context dict."""
        document_id = self.article_url or f"mashqa-{self.mashqa_id}"
        return [
            {
                "document_id": document_id,
                "text": self.context,
                "title": self.article_url,
            }
        ]


def load_mashqa_questions(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load one QA record per article from MASH-QA JSON files in ``data_dir``.

    Each article contributes at most one QA item — the first item whose
    ``is_impossible`` field is False. Articles with no valid QA items are
    skipped.

    Args:
        data_dir: Directory containing MASH-QA JSON files.
                  Defaults to ``data/biomedical/MASH-QA``.

    Returns:
        A flat list of raw record dicts (one per article) with keys:
        ``id``, ``question``, ``context``, ``answer_text``, ``article_url``.

    Raises:
        FileNotFoundError: If the directory does not exist or contains no
            JSON files.
    """
    directory = Path(data_dir) if data_dir is not None else DEFAULT_MASHQA_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"MASH-QA data directory not found: {directory}")

    json_paths = sorted(directory.glob("*.json"))
    if not json_paths:
        raise FileNotFoundError(
            f"No JSON files found in MASH-QA data directory: {directory}"
        )

    records: list[dict[str, Any]] = []
    for path in json_paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        for article in payload.get("data", []):
            article_url = str(article.get("title", "")).strip()
            for paragraph in article.get("paragraphs", []):
                context = str(paragraph.get("context", "")).strip()
                for qa in paragraph.get("qas", []):
                    if not isinstance(qa, dict):
                        continue
                    if qa.get("is_impossible", False):
                        continue
                    answers = qa.get("answers") or []
                    answer_text = (
                        str(answers[0].get("text", "")).strip()
                        if answers and isinstance(answers[0], dict)
                        else ""
                    )
                    records.append(
                        {
                            "id": str(qa.get("id", "")).strip(),
                            "question": str(qa.get("question", "")).strip(),
                            "context": context,
                            "answer_text": answer_text,
                            "article_url": article_url,
                        }
                    )
                    # One QA item per article paragraph — take the first valid one.
                    break

    return records


def load_mashqa_sample(
    n: int | None = None,
    *,
    seed: int = 42,
    data_dir: Path | str | None = None,
    exclude_ids: frozenset[str] | None = None,
) -> list[MashQARecord]:
    """Load a reproducible sample of MASH-QA records, one per article.

    Applies the following transformations in order:
    1. Deduplicate on the question body (case-insensitive).
    2. Optionally remove records whose ``id`` is in ``exclude_ids``.
    3. Shuffle with ``seed`` and take the first ``n`` records (or all when
       ``n`` is ``None``).

    Args:
        n: Number of records to return. Pass ``None`` to return the full
            shuffled pool after filtering.
        seed: Random seed for reproducible sampling.
        data_dir: Directory containing MASH-QA JSON files.
        exclude_ids: MASH-QA QA item IDs to omit from the sampling pool.
            When every record is excluded, returns an empty list instead of
            raising.

    Returns:
        A list of at most ``n`` ``MashQARecord`` instances (or the full pool
        when ``n`` is ``None``).

    Raises:
        FileNotFoundError: If ``data_dir`` is missing or contains no JSON files.
        ValueError: If no records remain after filtering (excluding the
            all-excluded case handled by returning an empty list).
    """
    raw = load_mashqa_questions(data_dir)

    seen_bodies: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in raw:
        body_key = row["question"].lower().strip()
        if body_key and body_key not in seen_bodies:
            seen_bodies.add(body_key)
            deduped.append(row)

    if not deduped:
        raise ValueError(
            f"No unique MASH-QA questions found in {data_dir or DEFAULT_MASHQA_DIR}."
        )

    if exclude_ids:
        deduped = [row for row in deduped if row["id"] not in exclude_ids]
        if not deduped:
            return []

    rng = random.Random(seed)
    rng.shuffle(deduped)
    selected = deduped if n is None else deduped[:n]

    return [
        MashQARecord(
            mashqa_id=row["id"],
            question=row["question"],
            context=row["context"],
            answer_text=row["answer_text"],
            article_url=row["article_url"],
        )
        for row in selected
    ]


def load_mashqa_record_by_id(
    mashqa_id: str,
    data_dir: Path | str | None = None,
) -> "MashQARecord | None":
    """Return the MASH-QA record whose ``id`` matches *mashqa_id*, or ``None``.

    Scans all JSON files in *data_dir* and returns the first QA item whose
    ``id`` field equals *mashqa_id* (exact string match). Returns ``None``
    without raising if the ID is not found.

    Args:
        mashqa_id: The MASH-QA QA item ID to look up.
        data_dir: Directory containing MASH-QA JSON files.

    Raises:
        FileNotFoundError: If *data_dir* is missing or contains no JSON files.
    """
    for row in load_mashqa_questions(data_dir):
        if row["id"] == mashqa_id:
            return MashQARecord(
                mashqa_id=row["id"],
                question=row["question"],
                context=row["context"],
                answer_text=row["answer_text"],
                article_url=row["article_url"],
            )
    return None
