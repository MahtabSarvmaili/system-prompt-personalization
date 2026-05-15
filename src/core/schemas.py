"""Shared data models used across all RAG implementations."""

from dataclasses import dataclass
from typing import Any


@dataclass
class KnowledgeArticle:
    """Canonical record for one knowledge-base article (e.g. a KILT Wikipedia page).

    Used exclusively by index-building chunkers for chunk metadata.  Keeps
    :class:`DatasetItem` reserved for QA evaluation semantics (question,
    answer, gold_titles).
    """

    id: str
    title: str
    raw: dict


@dataclass
class DatasetItem:
    id: str
    question: str
    answer: str
    gold_titles: list[str]
    raw: dict
    gold_answer_aliases: list[str] | None = None


@dataclass
class RAGResult:
    """Raw output from a single RAG pipeline run."""

    question_id: str
    question: str
    retrieved_chunks: list[str]
    generated_answer: str
    k: int
    gold_answer: str | None = None
    gold_titles: list[str] | None = None
    gold_answer_aliases: list[str] | None = None
    retrieved_chunks_metadata: list[dict] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "retrieved_chunks": self.retrieved_chunks,
            "generated_answer": self.generated_answer,
            "k": self.k,
            "gold_answer": self.gold_answer,
            "gold_titles": self.gold_titles,
            "gold_answer_aliases": self.gold_answer_aliases,
            "retrieved_chunks_metadata": self.retrieved_chunks_metadata,
        }


@dataclass
class EvaluatedResult:
    """Pairs a RAGResult with its computed evaluation metrics."""

    result: RAGResult
    recall: float | None = None
    precision: float | None = None
    mrr: float | None = None
    em: int | None = None
    f1: float | None = None
