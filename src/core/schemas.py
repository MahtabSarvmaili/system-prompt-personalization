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
class GoldEvidence:
    """A single gold evidence item linking a question to a source document page.

    ``page_num`` is zero-indexed (matching FinanceBench conventions) and is
    ``None`` for knowledge sources that do not expose page granularity.
    """

    title: str
    page_num: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "page_num": self.page_num}


@dataclass
class DatasetItem:
    id: str
    question: str
    answer: str
    gold_titles: list[str]
    raw: dict
    gold_answer_aliases: list[str] | None = None
    gold_evidence: list[GoldEvidence] | None = None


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
    gold_evidence: list[GoldEvidence] | None = None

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
            "gold_evidence": (
                [e.to_dict() for e in self.gold_evidence]
                if self.gold_evidence is not None
                else None
            ),
        }


@dataclass
class RougeScores:
    rouge_1: float | None = None
    rouge_2: float | None = None
    rouge_l: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "rouge_1": self.rouge_1,
            "rouge_2": self.rouge_2,
            "rouge_l": self.rouge_l,
        }


@dataclass
class BertScore:
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass
class AnswerMetrics:
    """Semantic answer-quality metrics. Requires gold_answer to compute."""

    rouge: RougeScores | None = None
    bertscore: BertScore | None = None
    best_gold_reference: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rouge": self.rouge.to_dict() if self.rouge is not None else None,
            "bertscore": self.bertscore.to_dict() if self.bertscore is not None else None,
            "best_gold_reference": self.best_gold_reference,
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
    answer_metrics: AnswerMetrics | None = None
