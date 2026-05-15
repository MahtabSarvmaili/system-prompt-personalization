"""Orchestrates knowledge-corpus indexing from a Hydra configuration."""

import logging

from omegaconf import DictConfig

from chunking.chunker_factory import get_chunker
from data.knowledge_loader_factory import get_knowledge_loader
from embeddings.embedder_factory import get_embedder
from vectorstores.vectorstore_factory import build_vector_store

logger = logging.getLogger(__name__)


def build_index_from_config(cfg: DictConfig) -> None:
    """Load the knowledge corpus, chunk it, and persist a vector index.

    All choices (knowledge source, chunker, vector store backend, embedder)
    are resolved from ``cfg`` so this function stays free of concrete imports.
    """
    embedder = get_embedder(cfg.models.embedding)
    loader = get_knowledge_loader(cfg.knowledge_source)
    corpus = loader.load(cfg.knowledge_source.path)
    chunker = get_chunker(cfg)

    logger.info(
        "Building index: knowledge_source=%s  chunking=%s  rag=%s",
        cfg.knowledge_source.type,
        cfg.chunking.type,
        cfg.rag.name,
    )

    def documents_fn():
        return chunker.build_documents(corpus, cfg, loader)

    store = build_vector_store(cfg.vector_store, embedder, documents_fn)
    logger.info(
        "Index saved to '%s' (%d vectors).",
        cfg.vector_store.directory,
        store.store.index.ntotal,
    )
