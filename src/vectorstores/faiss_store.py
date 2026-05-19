"""FAISS-backed vector store."""

import json
import logging
import os
from collections.abc import Callable, Iterable

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from vectorstores.base_vectorstore import BaseVectorStore

logger = logging.getLogger(__name__)


class FaissStore(BaseVectorStore):
    """Manages a local FAISS vector store with optional cold-start population."""

    def __init__(self, store: FAISS) -> None:
        self._store = store

    @property
    def store(self) -> FAISS:
        return self._store

    @classmethod
    def load(cls, directory: str, embeddings: Embeddings) -> "FaissStore | None":
        try:
            store = FAISS.load_local(
                directory, embeddings, allow_dangerous_deserialization=True
            )
            logger.info("Vector store loaded with %d vectors.", store.index.ntotal)
            return FaissStore(store)
        except Exception:
            logger.info("No existing vector store found at '%s'.", directory)
            return None

    @staticmethod
    def create(embeddings: Embeddings) -> "FaissStore":
        dimension = len(embeddings.embed_query("hello world"))
        index = faiss.IndexFlatL2(dimension)
        store = FAISS(
            embedding_function=embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
        )
        return FaissStore(store)

    def add_documents(self, documents: list[Document]) -> None:
        self._store.add_documents(documents)

    def save(self, directory: str) -> None:
        self._store.save_local(directory)
        logger.info(
            "Saved vector store with %d vectors to '%s'.",
            self._store.index.ntotal,
            directory,
        )

    @staticmethod
    def append_chunks_sidecar(directory: str, documents: list[Document]) -> None:
        """Append a batch of documents to the ``chunks.json`` sidecar in ``directory``."""
        sidecar_path = os.path.join(directory, "chunks.json")
        with open(sidecar_path, "a", encoding="utf-8") as f:
            for doc in documents:
                json.dump(
                    {"page_content": doc.page_content, "metadata": doc.metadata}, f
                )
                f.write("\n")

    def similarity_search(self, query: str, top_k: int) -> list[Document]:
        return self._store.similarity_search(query, k=top_k)

    @classmethod
    def load_or_create(
        cls,
        directory: str,
        embeddings: Embeddings,
        documents_batches_fn: Callable[[], Iterable[list[Document]]],
        *,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> "FaissStore":
        """Load an existing store or create a new one, populating it in batches.

        After each batch is added and saved, ``on_batch_complete`` is called
        with ``(batch_doc_count, total_vectors)`` so the caller can write a
        checkpoint.
        """
        existing = cls.load(directory, embeddings)
        if existing is not None:
            return existing

        logger.info("Creating a new vector store...")
        return cls._populate_in_batches(
            directory=directory,
            store=cls.create(embeddings),
            documents_batches_fn=documents_batches_fn,
            on_batch_complete=on_batch_complete,
            truncate_sidecar=True,
        )

    @classmethod
    def _populate_in_batches(
        cls,
        directory: str,
        store: "FaissStore",
        documents_batches_fn: Callable[[], Iterable[list[Document]]],
        *,
        on_batch_complete: Callable[[int, int], None] | None = None,
        truncate_sidecar: bool = False,
    ) -> "FaissStore":
        """Add batches of documents to ``store``, saving after each one.

        If ``truncate_sidecar`` is ``True`` the ``chunks.json`` file is
        created/truncated before iteration begins (used on cold start and
        rebuild so stale content from a previous run is not appended to).
        """
        os.makedirs(directory, exist_ok=True)
        if truncate_sidecar:
            open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8").close()

        for batch_docs in documents_batches_fn():
            if not batch_docs:
                continue
            store.add_documents(batch_docs)
            cls.append_chunks_sidecar(directory, batch_docs)
            store.save(directory)
            if on_batch_complete is not None:
                on_batch_complete(len(batch_docs), store.store.index.ntotal)

        return store
