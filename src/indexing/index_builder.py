"""Orchestrates knowledge-corpus indexing from a Hydra configuration."""

import logging

from omegaconf import DictConfig

from chunking.chunker_factory import get_chunker
from data.knowledge_loader_factory import get_knowledge_loader
from embeddings.embedder_factory import get_embedder
from vectorstores.vectorstore_factory import build_vector_store

logger = logging.getLogger(__name__)


def build_index_from_config(cfg: DictConfig) -> None:
    """Load the knowledge corpus in batches, chunk each batch, and persist a vector index.

    All choices (knowledge source, chunker, vector store backend, embedder)
    are resolved from ``cfg`` so this function stays free of concrete imports.
    The corpus is streamed in batches of ``cfg.knowledge_source.batch_size``
    entries so that only one batch occupies memory at a time.
    """
    embedder = get_embedder(cfg.models.embedding)
    loader = get_knowledge_loader(cfg.knowledge_source)
    chunker = get_chunker(cfg)
    batch_size: int = cfg.knowledge_source.batch_size

    logger.info(
        "Building index: knowledge_source=%s  chunking=%s  rag=%s  batch_size=%d",
        cfg.knowledge_source.type,
        cfg.chunking.type,
        cfg.rag.name,
        batch_size,
    )

    chunk_offset = 0
    batch_num = 0

    def documents_batches_fn():
        nonlocal chunk_offset, batch_num
        for batch in loader.iter_batches(cfg.knowledge_source.path, batch_size):
            batch_num += 1
            docs = chunker.build_documents(
                batch, cfg, loader, chunk_start_index=chunk_offset
            )
            chunk_offset += len(docs)
            logger.info(
                "Batch %d: %d entries -> %d chunks (cumulative: %d).",
                batch_num,
                len(batch),
                len(docs),
                chunk_offset,
            )
            if docs:
                yield docs

    store = build_vector_store(cfg.vector_store, embedder, documents_batches_fn)
    logger.info(
        "Index saved to '%s' (%d vectors).",
        cfg.vector_store.directory,
        store.store.index.ntotal,
    )
