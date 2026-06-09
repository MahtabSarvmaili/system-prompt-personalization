"""Checkpoint management for resumable batch index builds."""

import json
import logging
import os
import shutil
from dataclasses import dataclass, field

from omegaconf import DictConfig

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "index_checkpoint.json"
_CHECKPOINT_VERSION = 1


@dataclass
class IndexCheckpoint:
    """Tracks progress of an in-progress or completed index build."""

    version: int = _CHECKPOINT_VERSION
    status: str = "in_progress"
    completed_batches: int = 0
    total_vectors: int = 0
    chunk_offset: int = 0
    batch_size: int = 0
    knowledge_source: dict = field(default_factory=dict)
    build_fingerprint: dict = field(default_factory=dict)


@dataclass
class BatchResumeState:
    """Carries per-batch offset state from a loaded checkpoint into the build loop."""

    start_batch_index: int = 0
    chunk_start_index: int = 0


def _checkpoint_path(directory: str) -> str:
    return os.path.join(directory, CHECKPOINT_FILENAME)


def load_checkpoint(directory: str) -> IndexCheckpoint | None:
    """Return the persisted checkpoint from ``directory``, or ``None`` if absent."""
    path = _checkpoint_path(directory)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return IndexCheckpoint(**data)
    except Exception as exc:
        logger.warning(
            "Could not read checkpoint at '%s' (%s); treating as absent.", path, exc
        )
        return None


def save_checkpoint(directory: str, checkpoint: IndexCheckpoint) -> None:
    """Atomically write ``checkpoint`` to ``directory/index_checkpoint.json``."""
    os.makedirs(directory, exist_ok=True)
    path = _checkpoint_path(directory)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint.__dict__, f, indent=2)
    os.replace(tmp_path, path)


def validate_checkpoint(checkpoint: IndexCheckpoint, cfg: DictConfig) -> None:
    """Raise ``ValueError`` if the saved checkpoint is incompatible with ``cfg``.

    Incompatibility means the knowledge source identity, batch size, chunking
    type, embedding type, or embedding model has changed since the interrupted
    build.  The user must rerun with ``vector_store.rebuild=true`` to start fresh.
    """
    expected = _build_fingerprint(cfg)
    saved = checkpoint.build_fingerprint
    mismatches: list[str] = []

    for key, expected_val in expected.items():
        saved_val = saved.get(key)
        if saved_val != expected_val:
            mismatches.append(f"  {key}: saved={saved_val!r}, current={expected_val!r}")

    if checkpoint.batch_size != cfg.knowledge_source.batch_size:
        mismatches.append(
            f"  batch_size: saved={checkpoint.batch_size!r}, "
            f"current={cfg.knowledge_source.batch_size!r}"
        )

    saved_identity = checkpoint.knowledge_source
    current_identity = _knowledge_source_identity(cfg)
    for key, current_val in current_identity.items():
        saved_val = saved_identity.get(key)
        if saved_val != current_val:
            mismatches.append(
                f"  knowledge_source.{key}: saved={saved_val!r}, current={current_val!r}"
            )

    if mismatches:
        details = "\n".join(mismatches)
        raise ValueError(
            "Existing checkpoint is incompatible with the current configuration:\n"
            f"{details}\n"
            "Re-run with vector_store.rebuild=true to start a fresh build."
        )


def make_initial_checkpoint(cfg: DictConfig) -> IndexCheckpoint:
    """Return a fresh ``in_progress`` checkpoint seeded from ``cfg``."""
    return IndexCheckpoint(
        version=_CHECKPOINT_VERSION,
        status="in_progress",
        completed_batches=0,
        total_vectors=0,
        chunk_offset=0,
        batch_size=cfg.knowledge_source.batch_size,
        knowledge_source=_knowledge_source_identity(cfg),
        build_fingerprint=_build_fingerprint(cfg),
    )


def _count_sidecar_lines(directory: str) -> int:
    """Return the number of non-empty lines in ``chunks.json`` inside ``directory``.

    Returns 0 if the file does not exist.  Used by crash recovery to reconcile
    ``chunk_offset`` when FAISS was saved but the checkpoint write did not finish.
    """
    sidecar_path = os.path.join(directory, "chunks.json")
    if not os.path.exists(sidecar_path):
        return 0
    count = 0
    with open(sidecar_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def reconcile_checkpoint_with_store(
    checkpoint: IndexCheckpoint,
    directory: str,
    index_vector_count: int,
    sidecar_chunk_count: int,
) -> IndexCheckpoint:
    """Align ``checkpoint`` with the actual on-disk FAISS index after a crash.

    The narrow crash window is: FAISS saved successfully but the subsequent
    atomic checkpoint write did not complete.  In that case the index has more
    vectors than the checkpoint records.

    Rules:

    - Equal counts: no change, return checkpoint as-is.
    - Index ahead: log a warning, advance ``completed_batches`` by 1, update
      ``total_vectors``, and set ``chunk_offset`` to ``sidecar_chunk_count``
      (which reflects the sidecar written before the crash).
    - Index behind checkpoint: the index is in an inconsistent state; raise
      ``ValueError`` so the user can decide whether to ``rebuild=true``.
    """
    if index_vector_count == checkpoint.total_vectors:
        return checkpoint

    if index_vector_count < checkpoint.total_vectors:
        raise ValueError(
            f"The on-disk FAISS index has {index_vector_count} vectors but the "
            f"checkpoint records {checkpoint.total_vectors}.  The index appears "
            "to be behind the checkpoint, which should not happen in normal "
            "operation.  Re-run with vector_store.rebuild=true to start fresh."
        )

    gap = index_vector_count - checkpoint.total_vectors
    if gap > checkpoint.batch_size * 2:
        logger.warning(
            "On-disk FAISS has %d more vectors than the checkpoint records "
            "(%d vs %d) — this is larger than expected for a single missed "
            "checkpoint write.  Proceeding with recovery; verify the index "
            "is correct or use vector_store.rebuild=true.",
            gap,
            index_vector_count,
            checkpoint.total_vectors,
        )
    else:
        logger.warning(
            "On-disk FAISS has %d vectors but checkpoint records %d.  "
            "Likely caused by a crash after save but before checkpoint write.  "
            "Advancing completed_batches by 1 and resuming.",
            index_vector_count,
            checkpoint.total_vectors,
        )

    checkpoint.completed_batches += 1
    checkpoint.total_vectors = index_vector_count
    checkpoint.chunk_offset = max(checkpoint.chunk_offset, sidecar_chunk_count)
    return checkpoint


def wipe_index_directory(directory: str) -> None:
    """Remove all files in ``directory`` to prepare for a clean rebuild.

    The directory itself is preserved (or re-created) so downstream code can
    write into it without checking for existence.
    """
    if os.path.exists(directory):
        shutil.rmtree(directory)
        logger.info("Wiped index directory '%s' for rebuild.", directory)
    os.makedirs(directory, exist_ok=True)


def _knowledge_source_identity(cfg: DictConfig) -> dict:
    """Return the fields that uniquely identify a knowledge source for checkpoint comparison.

    File-based sources (KILT, FinanceBench) are identified by their ``path``;
    Hugging Face sources are identified by ``name``, ``config``, ``split``, and
    ``dedupe_by_title``.  ``type`` is always included.

    For FinanceBench, ``filtered`` and ``hf_split`` are also included so that
    switching between full and filtered corpus correctly invalidates checkpoints.
    """
    source_type = cfg.knowledge_source.type
    identity: dict = {"type": source_type}

    if source_type == "kilt":
        identity["path"] = cfg.knowledge_source.path
    elif source_type == "financebench":
        identity["path"] = cfg.knowledge_source.path
        identity["filtered"] = cfg.knowledge_source.get("filtered", False)
        identity["hf_split"] = cfg.knowledge_source.get("hf_split", "train")
    else:
        identity["name"] = cfg.knowledge_source.name
        identity["config"] = cfg.knowledge_source.config
        identity["split"] = cfg.knowledge_source.split
        identity["dedupe_by_title"] = cfg.knowledge_source.get("dedupe_by_title", True)

    return identity


def _build_fingerprint(cfg: DictConfig) -> dict:
    return {
        "chunking_type": cfg.chunking.type,
        "rag_name": cfg.rag.name,
        "embedding_type": cfg.models.embedding.type,
        "embedding_model": cfg.models.embedding.model,
    }
