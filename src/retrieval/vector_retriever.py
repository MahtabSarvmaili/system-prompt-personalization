"""Vector similarity retrieval via a FAISS store."""

from langchain_core.documents import Document

from retrieval.base_retriever import BaseRetriever
from vectorstores.faiss_store import FaissStore


class VectorRetriever(BaseRetriever):
    """Thin wrapper over FaissStore.similarity_search."""

    def __init__(self, store: FaissStore) -> None:
        self._store = store

    def retrieve(self, query: str, top_k: int) -> list[Document]:
        return self._store.similarity_search(query, top_k)
