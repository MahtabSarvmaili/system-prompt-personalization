"""Ollama embedding client."""

from langchain_ollama import OllamaEmbeddings

from embeddings.base_embedder import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """Wraps OllamaEmbeddings for use in vector stores and retrievers."""

    def __init__(self, model_name: str) -> None:
        self._embeddings = OllamaEmbeddings(model=model_name)

    @property
    def client(self) -> OllamaEmbeddings:
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)
