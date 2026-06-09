"""Factory for selecting a RAG implementation by name."""

from omegaconf import DictConfig

from rag.base_rag import BaseRAG
from rag.meta_rag import MetaRAG
from rag.persona_rag import PersonaRAG


def get_rag(name: str, cfg: DictConfig) -> BaseRAG | MetaRAG | PersonaRAG:
    """Return the RAG strategy matching ``name``.

    ``PersonaRAG`` requires ``cfg`` at construction time and is now
    reachable via ``scripts/run_rag.py`` as well as the dedicated
    ``scripts/run_personalized.py`` interactive entry point.
    """
    if name == "persona":
        return PersonaRAG(cfg)
    strategies: dict[str, BaseRAG | MetaRAG] = {
        "base": BaseRAG(),
        "meta": MetaRAG(),
    }
    if name not in strategies:
        raise ValueError(f"Unknown RAG strategy: {name!r}. Choose from {list(strategies)}.")
    return strategies[name]
