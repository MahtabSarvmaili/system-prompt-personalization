# in this file I want to first create the persona template
# use the llm to create the persona from the given conversation history
# create a json file from the output of model and save it to the output directory
# create a system prompt based on the generated persona stored on the disk 
# 

import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import Any
"""Schema for the structured user persona (Di)."""

from dataclasses import asdict, dataclass, field
from typing import Any


ALLOWED_FIELDS: frozenset[str] = frozenset({
    "role",
    "seniority",
    "technical_domains",
    "preferred_depth",
    "preferred_tone",
    "goals",
})

DEPTH_VALUES: frozenset[str] = frozenset({"shallow", "medium", "deep"})
TONE_VALUES: frozenset[str] = frozenset({"formal", "conversational"})


@dataclass
class PersonaField:
    """A single inferred persona attribute with provenance metadata."""

    value: str | None = None
    evidence_count: int = 0
    last_updated: str | None = None

    def is_empty(self) -> bool:
        return self.value is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonaField":
        return cls(
            value=data.get("value"),
            evidence_count=data.get("evidence_count", 0),
            last_updated=data.get("last_updated"),
        )


@dataclass
class PersonaProfile:
    """Structured user persona containing only professionally relevant attributes.

    Explicitly excludes demographic information (gender, race, ethnicity,
    economic class, sexual orientation, disability, etc.) and personal
    facts unrelated to RAG usage. Only fields present in ALLOWED_FIELDS
    are ever persisted.
    """

    role: PersonaField = field(default_factory=PersonaField)
    seniority: PersonaField = field(default_factory=PersonaField)
    technical_domains: PersonaField = field(default_factory=PersonaField)
    preferred_depth: PersonaField = field(default_factory=PersonaField)
    preferred_tone: PersonaField = field(default_factory=PersonaField)
    goals: PersonaField = field(default_factory=PersonaField)
    

    def is_empty(self) -> bool:
        """Return True if every field has no inferred value yet."""
        return all(
            getattr(self, f).is_empty() for f in ALLOWED_FIELDS
        )

    def to_dict(self) -> dict[str, Any]:
        return {f: getattr(self, f).to_dict() for f in ALLOWED_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonaProfile":
        kwargs = {}
        for f in ALLOWED_FIELDS:
            raw = data.get(f)
            kwargs[f] = PersonaField.from_dict(raw) if isinstance(raw, dict) else PersonaField()
        return cls(**kwargs)

    def to_prompt_summary(self) -> str:
        """Render the profile as a human-readable summary for LLM prompts."""
        lines = []
        for f in ALLOWED_FIELDS:
            pf: PersonaField = getattr(self, f)
            if not pf.is_empty():
                label = f.replace("_", " ").title()
                lines.append(f"- {label}: {pf.value} (evidence: {pf.evidence_count})")
        return "\n".join(lines) if lines else "(no persona data collected yet)"
    
@dataclass
class PersonaProfile:
    """Structured user persona containing only professionally relevant attributes.

    Explicitly excludes demographic information (gender, race, ethnicity,
    economic class, sexual orientation, disability, etc.) and personal
    facts unrelated to RAG usage. Only fields present in ALLOWED_FIELDS
    are ever persisted.
    """

    role: PersonaField = field(default_factory=PersonaField)
    seniority: PersonaField = field(default_factory=PersonaField)
    technical_domains: PersonaField = field(default_factory=PersonaField)
    preferred_depth: PersonaField = field(default_factory=PersonaField)
    preferred_tone: PersonaField = field(default_factory=PersonaField)
    goals: PersonaField = field(default_factory=PersonaField)

    def is_empty(self) -> bool:
        """Return True if every field has no inferred value yet."""
        return all(
            getattr(self, f).is_empty() for f in ALLOWED_FIELDS
        )

    def to_dict(self) -> dict[str, Any]:
        return {f: getattr(self, f).to_dict() for f in ALLOWED_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonaProfile":
        kwargs = {}
        for f in ALLOWED_FIELDS:
            raw = data.get(f)
            kwargs[f] = PersonaField.from_dict(raw) if isinstance(raw, dict) else PersonaField()
        return cls(**kwargs)

    def to_prompt_summary(self) -> str:
        """Render the profile as a human-readable summary for LLM prompts."""
        lines = []
        for f in ALLOWED_FIELDS:
            pf: PersonaField = getattr(self, f)
            if not pf.is_empty():
                label = f.replace("_", " ").title()
                lines.append(f"- {label}: {pf.value} (evidence: {pf.evidence_count})")
        return "\n".join(lines) if lines else "(no persona data collected yet)"