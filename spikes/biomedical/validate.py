"""Intent drift validation for persona-rewritten medical questions.

After an LLM rewrites a BioASQ question to match a user persona, this module
checks whether the rewritten question still targets the same medical intent and
remains answerable by the original context passages.

The check is a *soft flag*: callers store the result in the conversation
metadata but do not discard or regenerate the item automatically.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


_SYSTEM_PROMPT = """\
You are a medical question equivalence checker. \
Your job is to determine whether a rewritten question preserves the medical intent \
of an original question and can be answered using the same context passages.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of what intent was lost>"}
"""

_USER_TEMPLATE = """\
## Original question
{original}

## Rewritten question
{rewritten}

## Available context passages
{context_summary}

## Task
Does the rewritten question:
1. Ask about the same underlying medical concept or fact as the original?
2. Remain answerable using only the context passages provided?

Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""

_MAX_CONTEXT_CHARS = 1500


def _summarise_contexts(contexts: list[dict[str, Any]]) -> str:
    """Return a truncated plaintext summary of the context passages."""
    parts: list[str] = []
    total = 0
    for i, ctx in enumerate(contexts, start=1):
        text = str(ctx.get("text", "")).strip()
        if not text:
            continue
        snippet = text[:300]
        entry = f"[{i}] {snippet}{'...' if len(text) > 300 else ''}"
        total += len(entry)
        if total > _MAX_CONTEXT_CHARS and parts:
            break
        parts.append(entry)
    return "\n\n".join(parts) if parts else "(no context passages)"


def _parse_response(raw: str) -> tuple[bool, str]:
    """Extract (passes, reason) from the LLM response.

    Attempts JSON parsing first, then falls back to keyword detection.
    """
    # Try direct JSON parse
    raw_stripped = raw.strip()
    try:
        data = json.loads(raw_stripped)
        passes = bool(data.get("passes", True))
        reason = str(data.get("reason", "")).strip()
        return passes, reason
    except (json.JSONDecodeError, AttributeError):
        pass

    # Try to find a JSON object anywhere in the response
    match = re.search(r"\{[^{}]+\}", raw_stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            passes = bool(data.get("passes", True))
            reason = str(data.get("reason", "")).strip()
            return passes, reason
        except (json.JSONDecodeError, AttributeError):
            pass

    # Keyword fallback
    lower = raw_stripped.lower()
    if '"passes": false' in lower or "'passes': false" in lower or "passes: false" in lower:
        return False, raw_stripped[:200]
    return True, raw_stripped[:200]


def validate_intent_drift(
    original: str,
    rewritten: str,
    contexts: list[dict[str, Any]],
    generator: Generator,
) -> tuple[bool, str]:
    """Check whether the rewritten question preserves the medical intent of the original.

    This is a *soft* validation: the result is stored as a flag in the
    conversation metadata but does not cause the item to be discarded.

    Args:
        original: The source BioASQ question body.
        rewritten: The persona-rewritten version of the question.
        contexts: Context passages (dicts with at least a ``"text"`` key).
        generator: LLM generator conforming to the ``Generator`` protocol.

    Returns:
        A tuple ``(passed, reason)`` where ``passed`` is ``True`` if no
        significant intent drift was detected and ``reason`` is a short
        explanation from the LLM.
    """
    context_summary = _summarise_contexts(contexts)
    prompt = _USER_TEMPLATE.format(
        original=original.strip(),
        rewritten=rewritten.strip(),
        context_summary=context_summary,
    )
    try:
        raw = generator.generate(prompt, system_prompt=_SYSTEM_PROMPT)
        passed, reason = _parse_response(raw)
    except Exception:
        logger.warning(
            "Intent drift validation failed (LLM error); assuming no drift.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error"

    if not passed:
        logger.info(
            "Intent drift flagged.\n  Original:  %s\n  Rewritten: %s\n  Reason:    %s",
            original[:120],
            rewritten[:120],
            reason,
        )
    return passed, reason
