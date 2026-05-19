"""Orchestrates knowledge-corpus indexing from a Hydra configuration."""

import logging

from omegaconf import DictConfig

from chunking.chunker_factory import get_chunker
from data.knowledge_loader_factory import get_knowledge_loader
from embeddings.embedder_factory import get_embedder
from indexing.index_checkpoint import (
    BatchResumeState,
    IndexCheckpoint,
    _count_sidecar_lines,
    load_checkpoint,
    make_initial_checkpoint,
    reconcile_checkpoint_with_store,
    save_checkpoint,
    validate_checkpoint,
    wipe_index_directory,
)
from vectorstores.faiss_store import FaissStore
from vectorstores.vectorstore_factory import build_vector_store, get_vector_store

logger = logging.getLogger(__name__)


def build_index_from_config(cfg: DictConfig) -> None:
    """Load the knowledge corpus in batches, chunk each batch, and persist a vector index.

    All choices (knowledge source, chunker, vector store backend, embedder)
    are resolved from ``cfg`` so this function stays free of concrete imports.
    The corpus is streamed in batches of ``cfg.knowledge_source.batch_size``
    entries; the FAISS index is saved to disk after every batch.

    On resume (``rebuild=false``, default), any existing checkpoint is
    validated and used to skip already-completed corpus batches so the build
    continues exactly where it left off.  Use ``vector_store.rebuild=true``
    to wipe the index directory and start from scratch.
    """
    embedder = get_embedder(cfg.models.embedding)
    loader = get_knowledge_loader(cfg.knowledge_source)
    chunker = get_chunker(cfg)
    batch_size: int = cfg.knowledge_source.batch_size
    directory: str = cfg.vector_store.directory
    rebuild: bool = getattr(cfg.vector_store, "rebuild", False)

    checkpoint = _resolve_checkpoint(cfg, directory, rebuild)

    if checkpoint.status == "complete":
        logger.info(
            "Index at '%s' is already complete (%d vectors). "
            "Use vector_store.rebuild=true to force a rebuild.",
            directory,
            checkpoint.total_vectors,
        )
        store = get_vector_store(cfg.vector_store, embedder)
        logger.info("Loaded index from '%s' (%d vectors).", directory, store.store.index.ntotal)
        return

    # Reconcile checkpoint against on-disk FAISS in case of a crash between
    # save and checkpoint write.
    if not rebuild:
        existing_store = FaissStore.load(directory, embedder.client)
        if existing_store is not None:
            sidecar_count = _count_sidecar_lines(directory)
            checkpoint = reconcile_checkpoint_with_store(
                checkpoint,
                directory,
                existing_store.store.index.ntotal,
                sidecar_count,
            )
            save_checkpoint(directory, checkpoint)

    resume_state = BatchResumeState(
        start_batch_index=checkpoint.completed_batches,
        chunk_start_index=checkpoint.chunk_offset,
    )

    logger.info(
        "Building index: knowledge_source=%s  chunking=%s  rag=%s  "
        "batch_size=%d  resume_from_batch=%d",
        cfg.knowledge_source.type,
        cfg.chunking.type,
        cfg.rag.name,
        batch_size,
        resume_state.start_batch_index,
    )

    def documents_batches_fn():
        for batch_idx, batch in enumerate(
            loader.iter_batches(cfg.knowledge_source.path, batch_size)
        ):
            if batch_idx < resume_state.start_batch_index:
                logger.debug("Skipping already-completed batch %d.", batch_idx)
                continue

            docs = chunker.build_documents(
                batch,
                cfg,
                loader,
                chunk_start_index=resume_state.chunk_start_index,
            )
            resume_state.chunk_start_index += len(docs)

            logger.info(
                "Batch %d: %d entries -> %d chunks (cumulative chunk offset: %d).",
                batch_idx,
                len(batch),
                len(docs),
                resume_state.chunk_start_index,
            )
            yield docs  # always yield (even empty) so on_batch_complete stays aligned

    def on_batch_complete(_batch_doc_count: int, total_vectors: int) -> None:
        checkpoint.completed_batches += 1
        checkpoint.total_vectors = total_vectors
        checkpoint.chunk_offset = resume_state.chunk_start_index
        save_checkpoint(directory, checkpoint)
        logger.debug(
            "Checkpoint saved: completed_batches=%d  total_vectors=%d.",
            checkpoint.completed_batches,
            total_vectors,
        )

    store = build_vector_store(
        cfg.vector_store,
        embedder,
        documents_batches_fn,
        on_batch_complete=on_batch_complete,
    )

    checkpoint.status = "complete"
    checkpoint.total_vectors = store.store.index.ntotal
    save_checkpoint(directory, checkpoint)

    logger.info(
        "Index build complete: '%s' (%d vectors, %d batches).",
        directory,
        store.store.index.ntotal,
        checkpoint.completed_batches,
    )


def _resolve_checkpoint(
    cfg: DictConfig,
    directory: str,
    rebuild: bool,
) -> IndexCheckpoint:
    """Determine the starting checkpoint for this build run.

    - ``rebuild=true``: wipe the directory and return a fresh checkpoint.
    - No existing checkpoint: return a fresh checkpoint.
    - Existing checkpoint (any status): validate fingerprint and return it.
    """
    if rebuild:
        logger.info("rebuild=true: wiping index directory '%s'.", directory)
        wipe_index_directory(directory)
        checkpoint = make_initial_checkpoint(cfg)
        save_checkpoint(directory, checkpoint)
        return checkpoint

    existing = load_checkpoint(directory)

    if existing is None:
        logger.info("No checkpoint found at '%s'; starting fresh.", directory)
        checkpoint = make_initial_checkpoint(cfg)
        save_checkpoint(directory, checkpoint)
        return checkpoint

    validate_checkpoint(existing, cfg)

    if existing.status == "complete":
        logger.info(
            "Found complete checkpoint at '%s' (%d batches).",
            directory,
            existing.completed_batches,
        )
    else:
        logger.info(
            "Resuming from checkpoint: %d batches already complete, "
            "chunk_offset=%d, total_vectors=%d.",
            existing.completed_batches,
            existing.chunk_offset,
            existing.total_vectors,
        )

    return existing
