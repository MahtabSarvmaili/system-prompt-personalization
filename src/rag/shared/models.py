"""
Shared data models used across all RAG implementations.

Keeping these in one place means every layer (core, implementations,
scripts) speaks the same language without importing from each other.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RAGResult:
    """Captures everything produced by a single RAG pipeline run."""

    question_id: str
    question: str
    retrieved_chunks: list[str]
    generated_answer: str
    gold_answer: str

    # Retrieval config
    k: int

    # Retrieval metrics
    recall: float
    precision: float
    mrr: float

    # Answer quality metrics
    em: int    # Exact Match — 0 or 1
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
