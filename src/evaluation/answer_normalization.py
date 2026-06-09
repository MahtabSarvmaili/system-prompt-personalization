"""Answer normalization utilities for Exact Match scoring.

Provides two normalization paths:

- **Text EM** (default for all datasets): strips markdown, punctuation,
  excess whitespace, and lower-cases.  Identical to the existing behaviour
  in :mod:`evaluation.metrics_generation`.

- **Numeric EM** (opt-in, enabled for FinanceBench): if the gold answer
  can be parsed as a number, the model's response is scanned for a numeric
  value and compared with a configurable relative tolerance.  This handles
  equivalent representations like ``"$1,577.00"``, ``"1577"``, and
  ``"$1577.00 million"`` without brittle string matching.

The numeric path falls back to text EM when neither the gold answer nor any
candidate value in the response parses as a finite number.
"""

from __future__ import annotations

import math
import re
import strip_markdown

_PUNCTUATION_MAP = str.maketrans("", "", "!?.,;\"'()")

# Matches an optional sign, digits, optional thousands-separating commas,
# optional decimal point, and an optional trailing % or common suffixes.
# Anchored broadly so it finds embedded numbers in sentence answers.
_NUMBER_RE = re.compile(
    r"[-+]?"
    r"(?:\d{1,3}(?:,\d{3})*|\d+)"  # integer part (with or without commas)
    r"(?:\.\d+)?"                   # optional decimal
    r"(?:\s*(?:billion|million|thousand|%))?",
    re.IGNORECASE,
)

_SCALE = {
    "billion": 1e9,
    "million": 1e6,
    "thousand": 1e3,
    "%": 1.0,  # percentages kept as-is; comparison handles units
}


def _strip_currency_symbols(s: str) -> str:
    return s.replace("$", "").replace("€", "").replace("£", "").replace("¥", "")


def try_parse_number(text: str) -> float | None:
    """Return the first parseable numeric value from *text*, or ``None``.

    Handles:
    - Currency symbols (``$``, ``€``, ``£``, ``¥``)
    - Thousands separators (commas)
    - Trailing scale suffixes (million, billion, thousand)
    - Trailing ``%`` (returned as the raw float value, e.g. ``6.25`` for ``"6.25%"``)
    """
    cleaned = _strip_currency_symbols(text.strip())
    match = _NUMBER_RE.search(cleaned)
    if not match:
        return None
    raw = match.group(0).strip()
    # Separate the numeric part from an optional scale suffix.
    suffix_match = re.search(r"(billion|million|thousand|%)$", raw, re.IGNORECASE)
    suffix = suffix_match.group(1).lower() if suffix_match else ""
    numeric_str = raw[: -len(suffix)].strip() if suffix else raw
    numeric_str = numeric_str.replace(",", "")
    try:
        value = float(numeric_str)
    except ValueError:
        return None
    if suffix and suffix in _SCALE:
        value *= _SCALE[suffix]
    return value


def normalize_text(answer: str) -> str:
    """Normalize a text answer for exact-match comparison."""
    return (
        strip_markdown.strip_markdown(answer.translate(_PUNCTUATION_MAP))
        .strip()
        .lower()
    )


def answers_match(
    response: str,
    gold: str,
    aliases: list[str] | None = None,
    *,
    numeric_em: bool = False,
    numeric_tolerance: float = 0.01,
) -> bool:
    """Return ``True`` if *response* matches *gold* (or any alias).

    Steps:
    1. Text EM: normalized exact string match.
    2. If ``numeric_em=True`` and gold parses as a number, scan *response* for
       a numeric candidate and compare with relative tolerance
       ``numeric_tolerance``.  Falls back to text EM when parsing fails.
    """
    candidates = [gold] + (aliases or [])

    # --- Text EM (always attempted) ---
    norm_response = normalize_text(response)
    norm_candidates = {normalize_text(c) for c in candidates if c}
    if norm_response in norm_candidates:
        return True

    if not numeric_em:
        return False

    # --- Numeric EM ---
    response_value = try_parse_number(response)
    if response_value is None or not math.isfinite(response_value):
        return False

    for candidate in candidates:
        gold_value = try_parse_number(candidate)
        if gold_value is None or not math.isfinite(gold_value):
            continue
        if gold_value == 0.0:
            if response_value == 0.0:
                return True
            continue
        if abs(response_value - gold_value) / abs(gold_value) <= numeric_tolerance:
            return True

    return False
