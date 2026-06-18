"""BioASQ medical PoC dataset — public interface for the evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_biomedical_conversations(path: Path | str) -> list[dict[str, Any]]:
    """Load pre-assembled biomedical conversations from a JSONL file.

    Each line must be a conversation dict produced by
    ``spikes.biomedical.generate.build_conversation``, which already has the
    shape consumed by ``to_extractor_history`` in
    ``step1_prepare_conversations_and_personas.py``:

        {
            "conversation_id": str,
            "turns": [{"speaker": "user"|"agent", "text": str}, ...],
            "turn_contexts": {"1": [...], "2": [...], ...},
            "metadata": {...},   # ignored by the evaluation pipeline
        }

    Args:
        path: Path to the biomedical JSONL file.

    Returns:
        A list of conversation dicts with integer-keyed ``turn_contexts``
        (the pipeline expects integer keys, not string keys).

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
            record = json.loads(line)
            # Normalise turn_contexts keys to integers so the pipeline's
            # ``turn_contexts.get(turn_id, [])`` lookups work correctly.
            raw_contexts = record.get("turn_contexts", {})
            record["turn_contexts"] = {int(k): v for k, v in raw_contexts.items()}
            conversations.append(record)

    return conversations
