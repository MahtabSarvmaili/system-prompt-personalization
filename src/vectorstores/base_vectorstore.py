"""Abstract base class for vector stores."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class BaseVectorStore(ABC):
    """Defines the interface for vector store operations."""

    @abstractmethod
    def similarity_search(self, query: str, top_k: int) -> list[Document]:
        """Return the top-k most similar documents for a query."""

    @abstractmethod
    def add_documents(self, documents: list[Document]) -> None:
        """Add documents to the store."""

    @abstractmethod
    def save(self, directory: str) -> None:
        """Persist the store to disk."""

    @classmethod
    @abstractmethod
    def load(cls, directory: str, embeddings: Embeddings) -> "BaseVectorStore | None":
        """Load a persisted store from disk, or return None if missing."""

    @classmethod
    @abstractmethod
    def load_or_create(
        cls,
        directory: str,
        embeddings: Embeddings,
        documents_batches_fn: Callable[[], Iterable[list[Document]]],
        *,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> "BaseVectorStore":
        """Return an existing store or build and persist a new one.

        ``documents_batches_fn`` is called only when the store does not yet
        exist on disk.  It must return an iterable of document batches so the
        store can be populated incrementally without holding all chunks in RAM.
        ``on_batch_complete`` is invoked with ``(batch_doc_count, total_vectors)``
        after each batch is saved.
        """
