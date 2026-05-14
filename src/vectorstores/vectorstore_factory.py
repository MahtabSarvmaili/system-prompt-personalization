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
    documents_fn: Callable[[], list[Document]],
) -> BaseVectorStore:
    stores = {
        "faiss": lambda: FaissStore.load_or_create(
            directory=cfg_vector_store.directory,
            embeddings=embedder.client,
            documents_fn=documents_fn,
        ),
    }
    if cfg_vector_store.type not in stores:
        raise ValueError(
            f"Unknown vector store type: {cfg_vector_store.type!r}. "
            f"Choose from {list(stores)}."
        )
    return stores[cfg_vector_store.type]()
