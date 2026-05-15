"""Factory for selecting a vector store backend by type."""

from collections.abc import Callable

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
    documents_fn: Callable[[], list[Document]],
) -> BaseVectorStore:
    """Create (and optionally rebuild), populate, and persist a vector store.

    When ``cfg_vector_store.rebuild`` is ``True`` the index is always
    recreated from scratch, overwriting any existing files at
    ``cfg_vector_store.directory``.  When ``rebuild`` is absent or ``False``
    the call delegates to ``load_or_create``, skipping build if the index
    already exists.
    """
    rebuild = getattr(cfg_vector_store, "rebuild", False)

    if cfg_vector_store.type == "faiss":
        if rebuild:
            store = FaissStore.create(embedder.client)
            documents = documents_fn()
            store.add_documents(documents)
            store.save(cfg_vector_store.directory, documents=documents)
            return store
        return FaissStore.load_or_create(
            directory=cfg_vector_store.directory,
            embeddings=embedder.client,
            documents_fn=documents_fn,
        )

    raise ValueError(
        f"Unknown vector store type: {cfg_vector_store.type!r}. "
        f"Supported types: ['faiss']."
    )
