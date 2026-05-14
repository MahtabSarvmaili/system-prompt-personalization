"""Shared data models used across all RAG implementations."""

from dataclasses import dataclass
from typing import Any


@dataclass
class DatasetItem:
    id: str
    question: str
    answer: str
    gold_titles: list[str]
    raw: dict


@dataclass
class RAGResult:
    """Captures everything produced by a single RAG pipeline run."""

    question_id: str
    question: str
    retrieved_chunks: list[str]
    generated_answer: str
    gold_answer: str

    k: int

    recall: float
    precision: float
    mrr: float

    em: int
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "retrieved_chunks": self.retrieved_chunks,
            "generated_answer": self.generated_answer,
            "gold_answer": self.gold_answer,
            "k": self.k,
            "recall": self.recall,
            "precision": self.precision,
            "mrr": self.mrr,
            "em": self.em,
            "f1": self.f1,
        }
