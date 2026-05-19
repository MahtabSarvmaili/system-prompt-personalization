"""Factory for selecting a vector store backend by type."""

import logging
from collections.abc import Callable, Iterable

from langchain_core.documents import Document
from omegaconf import DictConfig

from embeddings.base_embedder import BaseEmbedder
from vectorstores.base_vectorstore import BaseVectorStore
from vectorstores.faiss_store import FaissStore

logger = logging.getLogger(__name__)


def get_vector_store(
    cfg_vector_store: DictConfig,
    embedder: BaseEmbedder,
) -> BaseVectorStore:
    """Load a pre-built vector store from disk.

    Raises :class:`FileNotFoundError` with a hint to run ``build_index.py``
    if the index is not found at ``cfg_vector_store.directory``.
    """
    if cfg_vector_store.type == "faiss":
        store = FaissStore.load(cfg_vector_store.directory, embedder.client)
        if store is None:
            raise FileNotFoundError(
                f"No FAISS index found at '{cfg_vector_store.directory}'. "
                "Build it first with: python scripts/build_index.py"
            )
        return store

    raise ValueError(
        f"Unknown vector store type: {cfg_vector_store.type!r}. "
        f"Supported types: ['faiss']."
    )


def build_vector_store(
    cfg_vector_store: DictConfig,
    embedder: BaseEmbedder,
    documents_batches_fn: Callable[[], Iterable[list[Document]]],
    *,
    on_batch_complete: Callable[[int, int], None] | None = None,
) -> BaseVectorStore:
    """Create or resume a vector store, populating it one batch at a time.

    Decision logic for FAISS:

    - ``rebuild=true``: A fresh empty store is created.  The caller is
      responsible for wiping the directory beforehand.  All batches are
      processed and the store is saved after each one.
    - ``rebuild=false`` and an index already exists on disk: The store is
      loaded and any remaining batches yielded by ``documents_batches_fn``
      are appended (the generator in the caller skips already-completed
      batches via its own resume state).
    - ``rebuild=false`` and no index exists: Cold start; same as rebuild.

    ``on_batch_complete`` is called with ``(batch_doc_count, total_vectors)``
    immediately after each batch is saved so the caller can atomically write
    a checkpoint.
    """
    if cfg_vector_store.type == "faiss":
        directory = cfg_vector_store.directory
        rebuild = getattr(cfg_vector_store, "rebuild", False)

        if rebuild:
            store = FaissStore.create(embedder.client)
            FaissStore._populate_in_batches(
                directory=directory,
                store=store,
                documents_batches_fn=documents_batches_fn,
                on_batch_complete=on_batch_complete,
                truncate_sidecar=True,
            )
            return store

        existing = FaissStore.load(directory, embedder.client)
        if existing is not None:
            logger.info("Resuming build into existing vector store.")
            FaissStore._populate_in_batches(
                directory=directory,
                store=existing,
                documents_batches_fn=documents_batches_fn,
                on_batch_complete=on_batch_complete,
                truncate_sidecar=False,
            )
            return existing

        store = FaissStore.create(embedder.client)
        FaissStore._populate_in_batches(
            directory=directory,
            store=store,
            documents_batches_fn=documents_batches_fn,
            on_batch_complete=on_batch_complete,
            truncate_sidecar=True,
        )
        return store

    raise ValueError(
        f"Unknown vector store type: {cfg_vector_store.type!r}. "
        f"Supported types: ['faiss']."
    )
