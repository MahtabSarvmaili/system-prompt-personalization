"""BioASQ medical PoC dataset — public interface for the evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_biomedical_conversations(path: Path | str) -> list[dict[str, Any]]:
    """Load pre-assembled biomedical conversations from a JSONL file.

    Each line must be a conversation dict produced by
    ``spikes.biomedical.generate.build_conversation``, which has the shape
    consumed by ``to_extractor_history`` in
    ``step1_prepare_conversations_and_personas.py``:

        {
            "conversation_id": str,
            "turns": [{"speaker": "user"|"agent", "text": str}, ...],
            "contexts": [...],
            "metadata": {...},   # ignored by the evaluation pipeline
        }

    Legacy records with per-turn ``turn_contexts`` are still supported by
    ``to_extractor_history`` in step1.

    Args:
        path: Path to the biomedical JSONL file.

    Returns:
        A list of conversation dicts.

    Raises:
        FileNotFoundError: If the JSONL file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Biomedical dataset file not found: {path}")

    conversations: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            conversations.append(json.loads(line))

    return conversations
