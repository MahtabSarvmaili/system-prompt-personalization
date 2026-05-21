"""Abstract base class for embedding models."""

from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings


class BaseEmbedder(ABC):
    """Defines the interface for text embedding."""

    @property
    @abstractmethod
    def client(self) -> Embeddings:
        """Return the LangChain Embeddings client for vector stores."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document strings."""
