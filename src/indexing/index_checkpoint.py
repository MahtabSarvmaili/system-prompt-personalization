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

    Incompatibility means the corpus path, batch size, chunking type, embedding
    type, or embedding model has changed since the interrupted build.  The user
    must rerun with ``vector_store.rebuild=true`` to start fresh.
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

    saved_path = checkpoint.knowledge_source.get("path")
    current_path = cfg.knowledge_source.path
    if saved_path != current_path:
        mismatches.append(
            f"  knowledge_source.path: saved={saved_path!r}, current={current_path!r}"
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
        knowledge_source={
            "type": cfg.knowledge_source.type,
            "path": cfg.knowledge_source.path,
        },
        build_fingerprint=_build_fingerprint(cfg),
    )


def wipe_index_directory(directory: str) -> None:
    """Remove all files in ``directory`` to prepare for a clean rebuild.

    The directory itself is preserved (or re-created) so downstream code can
    write into it without checking for existence.
    """
    if os.path.exists(directory):
        shutil.rmtree(directory)
        logger.info("Wiped index directory '%s' for rebuild.", directory)
    os.makedirs(directory, exist_ok=True)


def _build_fingerprint(cfg: DictConfig) -> dict:
    return {
        "chunking_type": cfg.chunking.type,
        "rag_name": cfg.rag.name,
        "embedding_type": cfg.models.embedding.type,
        "embedding_model": cfg.models.embedding.model,
    }
