"""Factory for selecting a vector store backend by type."""

import os
from collections.abc import Callable, Iterable

from langchain_core.documents import Document
from omegaconf import DictConfig

from embeddings.base_embedder import BaseEmbedder
from vectorstores.base_vectorstore import BaseVectorStore
from vectorstores.faiss_store import FaissStore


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
) -> BaseVectorStore:
    """Create (and optionally rebuild), populate, and persist a vector store.

    When ``cfg_vector_store.rebuild`` is ``True`` the index is always
    recreated from scratch, overwriting any existing files at
    ``cfg_vector_store.directory``.  When ``rebuild`` is absent or ``False``
    the call delegates to ``load_or_create``, skipping build if the index
    already exists.

    ``documents_batches_fn`` must return an iterable of document batches so
    the store can be populated incrementally without holding all chunks in RAM.
    """
    rebuild = getattr(cfg_vector_store, "rebuild", False)

    if cfg_vector_store.type == "faiss":
        if rebuild:
            directory = cfg_vector_store.directory
            store = FaissStore.create(embedder.client)
            os.makedirs(directory, exist_ok=True)
            sidecar_path = os.path.join(directory, "chunks.json")
            open(sidecar_path, "w", encoding="utf-8").close()
            for batch_docs in documents_batches_fn():
                if batch_docs:
                    store.add_documents(batch_docs)
                    FaissStore.append_chunks_sidecar(directory, batch_docs)
            store.save(directory)
            return store
        return FaissStore.load_or_create(
            directory=cfg_vector_store.directory,
            embeddings=embedder.client,
            documents_batches_fn=documents_batches_fn,
        )

    raise ValueError(
        f"Unknown vector store type: {cfg_vector_store.type!r}. "
        f"Supported types: ['faiss']."
    )
