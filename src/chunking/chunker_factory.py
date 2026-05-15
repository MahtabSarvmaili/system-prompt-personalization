"""Factory for selecting a chunking strategy by type."""

from omegaconf import DictConfig

from chunking.base_chunker import BaseChunker
from chunking.fixed_chunker import FixedChunker
from chunking.metadata_chunker import MetadataChunker


def get_chunker(cfg: DictConfig) -> BaseChunker:
    chunkers = {
        "fixed": lambda: FixedChunker(),
        "metadata": lambda: MetadataChunker(),
    }
    chunk_type = cfg.chunking.type
    if chunk_type not in chunkers:
        raise ValueError(
            f"Unknown chunking type: {chunk_type!r}. "
            f"Choose from {list(chunkers)}."
        )
    return chunkers[chunk_type]()
