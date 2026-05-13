"""
core/vector_store.py

All interactions with the local FAISS vector store live here.
No chunking logic, no LLM calls — only store-level operations.

Each RAG implementation calls these functions with its own
pre-built list of Documents; the store itself is implementation-agnostic.
"""

import json
import logging
import os

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def load_store(directory: str, embeddings: Embeddings) -> FAISS | None:
    """
    Attempt to load a persisted FAISS store from disk.

    Returns the store on success, or None if no store is found.
    A missing store is treated as a normal "first run" condition,
    not an error, so callers should branch on the return value.
    """
    try:
        store = FAISS.load_local(
            directory, embeddings, allow_dangerous_deserialization=True
        )
        logger.info("Vector store loaded with %d vectors.", store.index.ntotal)
        return store
    except Exception:
        logger.info("No existing vector store found at '%s'.", directory)
        return None


def create_store(embeddings: Embeddings) -> FAISS:
    """
    Create a new, empty FAISS store backed by an in-memory docstore.

    The embedding dimension is determined by a single probe call so
    that the index is sized correctly before any documents are added.
    """
    dimension = len(embeddings.embed_query("hello world"))
    index = faiss.IndexFlatL2(dimension)
    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )


def populate_store(
    store: FAISS,
    documents: list[Document],
    directory: str,
) -> None:
    """
    Add documents to an existing store, persist it to disk, and write a
    human-readable JSONL sidecar file (chunks.json) alongside the index.

    The sidecar is useful for inspecting what ended up in the store
    without loading FAISS.

    Args:
        store:      A FAISS store created by create_store().
        documents:  Chunked, metadata-enriched Documents from a chunker.
        directory:  Directory to persist both the FAISS index and chunks.json.
    """
    store.add_documents(documents)
    store.save_local(directory)
    logger.info("Saved vector store with %d vectors to '%s'.", store.index.ntotal, directory)

    sidecar_path = os.path.join(directory, "chunks.json")
    with open(sidecar_path, "w", encoding="utf-8") as f:
        for doc in documents:
            json.dump({"page_content": doc.page_content, "metadata": doc.metadata}, f)
            f.write("\n")
    logger.info("Wrote chunk sidecar to '%s'.", sidecar_path)


def load_or_create(
    directory: str,
    embeddings: Embeddings,
    documents_fn,  # Callable[[], list[Document]]
) -> FAISS:
    """
    High-level helper: return an existing store if one exists on disk,
    otherwise call `documents_fn` to build the document list, populate
    a new store, and persist it.

    `documents_fn` is a zero-argument callable so that dataset iteration
    and chunking only happen when actually needed — i.e. on a cold start.

    Example usage in a pipeline:

        store = load_or_create(
            directory=cfg.vector_store.directory,
            embeddings=embeddings,
            documents_fn=lambda: chunker.build_documents(dataset, cfg),
        )
    """
    store = load_store(directory, embeddings)
    if store is not None:
        return store

    logger.info("Creating a new vector store...")
    store = create_store(embeddings)
    documents = documents_fn()
    populate_store(store, documents, directory)
    return store


def similarity_search(store: FAISS, query: str, top_k: int) -> list[Document]:
    """Thin wrapper around FAISS similarity_search for consistent call sites."""
    return store.similarity_search(query, k=top_k)
