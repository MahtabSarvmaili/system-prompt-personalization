"""Persistent storage for the user persona JSON file."""

import json
import logging
import os
import tempfile
from datetime import datetime, timezone

from persona.persona_schema import ALLOWED_FIELDS, PersonaField, PersonaProfile

logger = logging.getLogger(__name__)


def load(path: str) -> PersonaProfile:
    """Load the persona from disk. Returns an empty profile on cold start."""
    if not os.path.exists(path):
        logger.info("No persona file found at %s; starting with empty profile.", path)
        return PersonaProfile()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return PersonaProfile.from_dict(data)
    except Exception:
        logger.exception("Failed to load persona from %s; using empty profile.", path)
        return PersonaProfile()


def save(profile: PersonaProfile, path: str) -> None:
    """Atomically write the persona to disk."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    parent = os.path.dirname(os.path.abspath(path))
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=parent, delete=False, suffix=".tmp", encoding="utf-8"
        ) as tmp:
            json.dump(profile.to_dict(), tmp, indent=2, ensure_ascii=False)
            tmp_path = tmp.name
        os.replace(tmp_path, path)
        logger.debug("Persona saved to %s.", path)
    except Exception:
        logger.exception("Failed to save persona to %s.", path)


def apply_update(profile: PersonaProfile, llm_output: dict) -> PersonaProfile:
    """Merge LLM-extracted attributes into the profile.

    Only keys present in ALLOWED_FIELDS are accepted. Any key the LLM
    returns that is not in the allowlist is silently discarded, providing
    a programmatic guard against demographic or irrelevant data regardless
    of what the extraction prompt produces.
    """
    now = datetime.now(timezone.utc).isoformat()
    updated = False

    for key, raw_value in llm_output.items():
        if key not in ALLOWED_FIELDS:
            logger.debug("Discarding disallowed persona key: %r", key)
            continue

        value = str(raw_value).strip() if raw_value is not None else None
        if not value:
            continue

        current: PersonaField = getattr(profile, key)
        new_field = PersonaField(
            value=value,
            evidence_count=current.evidence_count + 1,
            last_updated=now,
        )
        setattr(profile, key, new_field)
        updated = True
        logger.debug("Updated persona field %r -> %r (evidence=%d)", key, value, new_field.evidence_count)

    if not updated:
        logger.debug("No persona fields were updated from LLM output.")

    return profile
