"""Ollama embedding client."""

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from embeddings.base_embedder import BaseEmbedder

# Ollama 0.30.x fails on large /api/embed payloads (internal /tokenize subprocess).
_DEFAULT_EMBED_BATCH_SIZE = 128


class _BatchedOllamaEmbeddings(Embeddings):
    """Splits large embed requests into Ollama-safe sub-batches."""

    def __init__(self, inner: OllamaEmbeddings, batch_size: int) -> None:
        self._inner = inner
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            all_embeddings.extend(self._inner.embed_documents(batch))
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


class OllamaEmbedder(BaseEmbedder):
    """Wraps OllamaEmbeddings for use in vector stores and retrievers."""

    def __init__(self, model_name: str, batch_size: int = _DEFAULT_EMBED_BATCH_SIZE) -> None:
        self._embeddings = OllamaEmbeddings(model=model_name)
        self._batch_size = batch_size

    @property
    def client(self) -> Embeddings:
        return _BatchedOllamaEmbeddings(self._embeddings, self._batch_size)

    def embed_query(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed_documents(texts)
