"""Append-only JSONL conversation history store."""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


def append(path: str, query: str, response: str) -> None:
    """Append a single query/response turn to the history file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    turn = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "response": response,
    }
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(turn, ensure_ascii=False) + "\n")
        logger.debug("Appended turn to history at %s.", path)
    except Exception:
        logger.exception("Failed to append turn to history at %s.", path)


def clear(path: str) -> None:
    """Truncate the conversation history file to zero turns.

    Creates parent directories if they don't exist. Safe to call when the
    file does not yet exist.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8"):
            pass
        logger.debug("Conversation history cleared at %s.", path)
    except Exception:
        logger.exception("Failed to clear conversation history at %s.", path)


def recent(path: str, n: int) -> list[dict[str, Any]]:
    """Return the last ``n`` turns from the history file.

    Returns an empty list if the file does not exist or cannot be read.
    """
    if n <= 0 or not os.path.exists(path):
        return []
    turns: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        turns.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed history line.")
    except Exception:
        logger.exception("Failed to read history from %s.", path)
        return []
    return turns[-n:]
