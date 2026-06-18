"""BioASQ-QA dataset loading, deduplication, and context conversion.

Loads from the ``lucadiliello/bioasqqa`` HuggingFace dataset.

Dataset columns (lucadiliello/bioasqqa):
    - ``key``     : hexadecimal record ID
    - ``question``: the medical question string
    - ``context`` : a single context passage string
    - ``answers`` : list of golden answer strings
    - ``labels``  : start/end indices (ignored)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


_HF_DATASET_NAME = "lucadiliello/bioasqqa"


@dataclass
class BioASQRecord:
    """A single BioASQ-QA record with its context passage and reference answer."""

    bioasq_id: str
    body: str          # the question text (mapped from the ``question`` column)
    question_type: str # always "bioasq" — type filtering is not supported
    context: str       # the single context passage (mapped from the ``context`` column)
    ideal_answer: str  # first element of the ``answers`` list

    def to_contexts(self) -> list[dict[str, Any]]:
        """Wrap the context string in a single pipeline context dict.

        The returned shape matches what ``contexts_to_documents`` in
        ``step1_prepare_conversations_and_personas.py`` expects:
        ``{"document_id": str, "text": str, "title": str}``.
        """
        text = self.context.strip()
        if not text:
            return []
        return [{"document_id": f"bioasq-{self.bioasq_id}", "text": text, "title": ""}]


def _extract_ideal_answer(raw: Any) -> str:
    """Return the first golden answer string from the ``answers`` column."""
    if isinstance(raw, list) and raw:
        return str(raw[0]).strip()
    if isinstance(raw, str):
        return raw.strip()
    return ""


def load_bioasq_sample(
    n: int,
    *,
    seed: int = 42,
    split: str = "train",
) -> list[BioASQRecord]:
    """Load a reproducible sample of ``n`` BioASQ-QA records.

    Applies the following transformations in order:
    1. Deduplicate on the question text (case-insensitive).
    2. Shuffle with ``seed`` and take the first ``n`` records.

    Args:
        n: Number of records to return.
        seed: Random seed for reproducible sampling.
        split: HuggingFace dataset split (typically ``"train"``).

    Returns:
        A list of at most ``n`` ``BioASQRecord`` instances.

    Raises:
        ImportError: If the ``datasets`` package is not installed.
        ValueError: If the dataset is empty after deduplication.
    """
    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required. Install it with: pip install datasets"
        ) from exc

    raw_dataset = load_dataset(_HF_DATASET_NAME, split=split)

    # Deduplicate on lowercased question text
    seen_questions: set[str] = set()
    deduped: list[Any] = []
    for row in raw_dataset:
        question_key = str(row.get("question", "")).lower().strip()
        if question_key and question_key not in seen_questions:
            seen_questions.add(question_key)
            deduped.append(row)

    if not deduped:
        raise ValueError(f"No records found in split '{split}' of {_HF_DATASET_NAME}.")

    rng = random.Random(seed)
    rng.shuffle(deduped)
    selected = deduped[:n]

    records: list[BioASQRecord] = []
    for row in selected:
        records.append(BioASQRecord(
            bioasq_id=str(row.get("key", "")).strip(),
            body=str(row.get("question", "")).strip(),
            question_type="bioasq",
            context=str(row.get("context", "")).strip(),
            ideal_answer=_extract_ideal_answer(row.get("answers")),
        ))

    return records
