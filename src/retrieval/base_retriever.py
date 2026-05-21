"""Abstract base class for document retrieval."""

from abc import ABC, abstractmethod

from langchain_core.documents import Document


class BaseRetriever(ABC):
    """Defines the interface for retrieving documents for a query."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[Document]:
        """Return the top-k documents most relevant to the query."""
