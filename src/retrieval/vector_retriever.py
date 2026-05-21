"""Vector similarity retrieval via a vector store."""

from langchain_core.documents import Document

from retrieval.base_retriever import BaseRetriever
from vectorstores.base_vectorstore import BaseVectorStore


class VectorRetriever(BaseRetriever):
    """Thin wrapper over BaseVectorStore.similarity_search."""

    def __init__(self, store: BaseVectorStore) -> None:
        self._store = store

    def retrieve(self, query: str, top_k: int) -> list[Document]:
        return self._store.similarity_search(query, top_k)
