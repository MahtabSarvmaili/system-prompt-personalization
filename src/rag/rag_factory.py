"""Factory for selecting a RAG implementation by name."""

from rag.base_rag import BaseRAG
from rag.meta_rag import MetaRAG


def get_rag(name: str) -> BaseRAG | MetaRAG:
    """Return the RAG strategy matching ``name``."""
    strategies: dict[str, BaseRAG | MetaRAG] = {
        "base": BaseRAG(),
        "meta": MetaRAG(),
    }
    if name not in strategies:
        raise ValueError(f"Unknown RAG strategy: {name!r}. Choose from {list(strategies)}.")
    return strategies[name]
