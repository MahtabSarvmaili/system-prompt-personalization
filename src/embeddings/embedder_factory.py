"""Factory for selecting an embedding backend by type."""

from omegaconf import DictConfig

from embeddings.base_embedder import BaseEmbedder
from embeddings.ollama_embedder import OllamaEmbedder


def get_embedder(cfg_embedding: DictConfig) -> BaseEmbedder:
    embedders = {
        "ollama": lambda: OllamaEmbedder(
            cfg_embedding.model,
            batch_size=getattr(cfg_embedding, "batch_size", 128),
        ),
    }
    if cfg_embedding.type not in embedders:
        raise ValueError(
            f"Unknown embedding type: {cfg_embedding.type!r}. "
            f"Choose from {list(embedders)}."
        )
    return embedders[cfg_embedding.type]()
