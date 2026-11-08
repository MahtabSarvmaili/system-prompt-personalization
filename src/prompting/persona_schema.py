"""Versioned schema for a comprehensive, professionally relevant user persona."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


SCHEMA_VERSION = 3
CONFIDENCE_MIN = 0.0
CONFIDENCE_MAX = 1.0
SOURCE_VALUES: frozenset[str] = frozenset({"explicit", "inferred", "mixed"})

# This template is both the persisted schema contract and the extraction guide
# given to the persona LLM. Keep fields durable, actionable, and safe to inject.
PERSONA_TEMPLATE: dict[str, dict[str, Any]] = {
    "role": {
        "section": "professional_context",
        "value_type": "scalar",
        "description": "The user's current professional role or function.",
    },
    "seniority": {
        "section": "professional_context",
        "value_type": "scalar",
        "description": "The user's demonstrated professional or technical seniority.",
    },
    "skill_level": {
        "section": "professional_context",
        "value_type": "scalar",
        "description": "The user's demonstrated practical skill level, independent of title.",
    },
    "responsibilities": {
        "section": "professional_context",
        "value_type": "list",
        "description": "Stable responsibilities the user regularly owns.",
    },
    "technical_domains": {
        "section": "professional_context",
        "value_type": "list",
        "description": "Technical or subject-matter domains relevant to the user's work.",
    },
    "domain_expertise": {
        "section": "professional_context",
        "value_type": "list",
        "description": "Specific areas where the user demonstrates meaningful expertise.",
    },
    "tools_and_technologies": {
        "section": "professional_context",
        "value_type": "list",
        "description": "Tools, languages, frameworks, and platforms the user works with.",
    },
    "active_projects": {
        "section": "working_context",
        "value_type": "list",
        "description": "Ongoing projects likely to remain relevant across sessions.",
    },
    "goals": {
        "section": "working_context",
        "value_type": "list",
        "description": "Durable outcomes the user is trying to achieve.",
    },
    "success_criteria": {
        "section": "working_context",
        "value_type": "list",
        "description": "How the user evaluates whether an answer or project is successful.",
    },
    "priorities": {
        "section": "working_context",
        "value_type": "list",
        "description": "Stable trade-offs or qualities the user consistently prioritizes.",
    },
    "preferences": {
        "section": "working_context",
        "value_type": "list",
        "description": "Stable preferences that materially affect useful assistance.",
    },
    "constraints": {
        "section": "working_context",
        "value_type": "list",
        "description": "Durable technical, organizational, or process constraints.",
    },
    "recurring_tasks": {
        "section": "working_context",
        "value_type": "list",
        "description": "Classes of tasks the user repeatedly asks the assistant to support.",
    },
    "workflow_preferences": {
        "section": "working_style",
        "value_type": "list",
        "description": "Stable preferences about process, sequencing, tools, and verification.",
    },
    "workflow_habits": {
        "section": "working_style",
        "value_type": "list",
        "description": "Repeated workflow habits observed across tasks or conversations.",
    },
    "behavioral_patterns": {
        "section": "working_style",
        "value_type": "list",
        "description": "Repeated behavioral patterns that affect how the user works.",
    },
    "problem_solving_style": {
        "section": "working_style",
        "value_type": "list",
        "description": "How the user approaches investigation, reasoning, and problem solving.",
    },
    "learning_style": {
        "section": "working_style",
        "value_type": "list",
        "description": "How the user prefers to learn or understand new material.",
    },
    "decision_style": {
        "section": "working_style",
        "value_type": "scalar",
        "description": "How the user prefers options, trade-offs, and recommendations presented.",
    },
    "collaboration_style": {
        "section": "working_style",
        "value_type": "scalar",
        "description": "How proactive, autonomous, or consultative the assistant should be.",
    },
    "significant_characteristics": {
        "section": "working_style",
        "value_type": "list",
        "description": "Stable, non-sensitive characteristics that materially affect collaboration.",
    },
    "preferred_depth": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "allowed_values": ["shallow", "medium", "deep"],
        "description": "The user's preferred level of explanation detail.",
    },
    "preferred_tone": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "allowed_values": ["formal", "conversational", "direct", "warm", "neutral"],
        "description": "The user's preferred communication tone.",
    },
    "preferred_format": {
        "section": "communication_preferences",
        "value_type": "list",
        "description": "Preferred answer structures such as bullets, tables, prose, or code-first.",
    },
    "explanation_style": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "description": "How explanations should be framed for the user.",
    },
    "example_preferences": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "description": "Whether and what kind of examples the user finds useful.",
    },
    "citation_preferences": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "description": "The user's expectations for sources, citations, and evidence.",
    },
    "uncertainty_preferences": {
        "section": "communication_preferences",
        "value_type": "scalar",
        "description": "How the user wants uncertainty, assumptions, and caveats communicated.",
    },
    "assistant_expectations": {
        "section": "assistant_alignment",
        "value_type": "list",
        "description": "Durable expectations about how the assistant should behave.",
    },
    "corrections_and_avoidances": {
        "section": "assistant_alignment",
        "value_type": "list",
        "description": "Recurring corrections, pet peeves, and response patterns to avoid.",
    },
    "pet_peeves": {
        "section": "assistant_alignment",
        "value_type": "list",
        "description": "Specific recurring behaviors or response patterns the user dislikes.",
    },
}

PERSONA_FIELD_ORDER: tuple[str, ...] = tuple(PERSONA_TEMPLATE)
ALLOWED_FIELDS: frozenset[str] = frozenset(PERSONA_FIELD_ORDER)
DEPTH_VALUES: frozenset[str] = frozenset(
    PERSONA_TEMPLATE["preferred_depth"]["allowed_values"]
)
TONE_VALUES: frozenset[str] = frozenset(
    PERSONA_TEMPLATE["preferred_tone"]["allowed_values"]
)


@dataclass
class PersonaField:
    """One inferred persona attribute with compact provenance metadata."""

    value: str | list[str] | None = None
    confidence: float = 0.0
    evidence_count: int = 0
    evidence: list[str] = field(default_factory=list)
    source_turns: list[str] = field(default_factory=list)
    source: str | None = None
    last_updated: str | None = None

    def is_empty(self) -> bool:
        return self.value is None or self.value == [] or self.value == ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonaField":
        value = data.get("value")
        if isinstance(value, list):
            value = [str(item).strip() for item in value if str(item).strip()]
        elif value is not None:
            value = str(value).strip() or None

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        source = data.get("source")
        if source not in SOURCE_VALUES:
            source = None

        return cls(
            value=value,
            confidence=max(CONFIDENCE_MIN, min(CONFIDENCE_MAX, confidence)),
            evidence_count=max(0, _as_int(data.get("evidence_count", 0))),
            evidence=_string_list(data.get("evidence")),
            source_turns=_string_list(data.get("source_turns")),
            source=source,
            last_updated=data.get("last_updated"),
        )


@dataclass
class PersonaProfile:
    """Structured user persona containing professionally relevant attributes.

    Demographics, sensitive traits, secrets, names, timezones, and unrelated
    personal facts are intentionally excluded. Persona data is advisory context,
    not ground truth.
    """

    role: PersonaField = field(default_factory=PersonaField)
    seniority: PersonaField = field(default_factory=PersonaField)
    skill_level: PersonaField = field(default_factory=PersonaField)
    responsibilities: PersonaField = field(default_factory=PersonaField)
    technical_domains: PersonaField = field(default_factory=PersonaField)
    domain_expertise: PersonaField = field(default_factory=PersonaField)
    tools_and_technologies: PersonaField = field(default_factory=PersonaField)
    active_projects: PersonaField = field(default_factory=PersonaField)
    goals: PersonaField = field(default_factory=PersonaField)
    success_criteria: PersonaField = field(default_factory=PersonaField)
    priorities: PersonaField = field(default_factory=PersonaField)
    preferences: PersonaField = field(default_factory=PersonaField)
    constraints: PersonaField = field(default_factory=PersonaField)
    recurring_tasks: PersonaField = field(default_factory=PersonaField)
    workflow_preferences: PersonaField = field(default_factory=PersonaField)
    workflow_habits: PersonaField = field(default_factory=PersonaField)
    behavioral_patterns: PersonaField = field(default_factory=PersonaField)
    problem_solving_style: PersonaField = field(default_factory=PersonaField)
    learning_style: PersonaField = field(default_factory=PersonaField)
    decision_style: PersonaField = field(default_factory=PersonaField)
    collaboration_style: PersonaField = field(default_factory=PersonaField)
    significant_characteristics: PersonaField = field(default_factory=PersonaField)
    preferred_depth: PersonaField = field(default_factory=PersonaField)
    preferred_tone: PersonaField = field(default_factory=PersonaField)
    preferred_format: PersonaField = field(default_factory=PersonaField)
    explanation_style: PersonaField = field(default_factory=PersonaField)
    example_preferences: PersonaField = field(default_factory=PersonaField)
    citation_preferences: PersonaField = field(default_factory=PersonaField)
    uncertainty_preferences: PersonaField = field(default_factory=PersonaField)
    assistant_expectations: PersonaField = field(default_factory=PersonaField)
    corrections_and_avoidances: PersonaField = field(default_factory=PersonaField)
    pet_peeves: PersonaField = field(default_factory=PersonaField)
    schema_version: int = SCHEMA_VERSION
    generated_at: str | None = None

    def is_empty(self) -> bool:
        """Return True if every persona field has no inferred value."""
        return all(getattr(self, name).is_empty() for name in PERSONA_FIELD_ORDER)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "_meta": {
                "schema_version": self.schema_version,
                "generated_at": self.generated_at,
            }
        }
        result.update(
            {name: getattr(self, name).to_dict() for name in PERSONA_FIELD_ORDER}
        )
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonaProfile":
        meta = data.get("_meta") if isinstance(data.get("_meta"), dict) else {}
        kwargs: dict[str, Any] = {
            "schema_version": _as_int(meta.get("schema_version", SCHEMA_VERSION)),
            "generated_at": meta.get("generated_at"),
        }
        for name in PERSONA_FIELD_ORDER:
            raw = data.get(name)
            kwargs[name] = (
                PersonaField.from_dict(raw) if isinstance(raw, dict) else PersonaField()
            )
        return cls(**kwargs)

    def to_prompt_summary(self) -> str:
        """Render a compact, grouped profile snapshot for LLM prompts."""
        if self.is_empty():
            return "(no persona data collected yet)"

        lines: list[str] = []
        current_section: str | None = None
        for name in PERSONA_FIELD_ORDER:
            persona_field: PersonaField = getattr(self, name)
            if persona_field.is_empty():
                continue

            section = PERSONA_TEMPLATE[name]["section"]
            if section != current_section:
                if lines:
                    lines.append("")
                lines.append(f"## {section.replace('_', ' ').title()}")
                current_section = section

            value = _format_value(persona_field.value)
            provenance = (
                f"confidence={persona_field.confidence:.2f}, "
                f"evidence={persona_field.evidence_count}"
            )
            lines.append(f"- {name.replace('_', ' ').title()}: {value} ({provenance})")
        return "\n".join(lines)


def persona_template_dict() -> dict[str, Any]:
    """Return a JSON-serializable blank persona template for extraction."""
    fields: dict[str, Any] = {}
    for name, spec in PERSONA_TEMPLATE.items():
        fields[name] = {
            "description": spec["description"],
            "section": spec["section"],
            "value_type": spec["value_type"],
            "allowed_values": spec.get("allowed_values"),
            "value": None,
            "confidence": 0.0,
            "evidence": [],
            "source_turns": [],
            "source": None,
        }
    return {
        "_meta": {
            "schema_version": SCHEMA_VERSION,
            "purpose": "professionally relevant user persona for response adaptation",
        },
        "fields": fields,
    }


def apply_update(profile: PersonaProfile, update: dict[str, Any]) -> PersonaProfile:
    """Apply complete replacement values for fields returned by the extractor."""
    raw_fields = update.get("fields") if isinstance(update.get("fields"), dict) else update
    now = datetime.now(timezone.utc).isoformat()
    changed = False

    for name, raw in raw_fields.items():
        if name not in ALLOWED_FIELDS:
            continue

        data = raw if isinstance(raw, dict) else {"value": raw}
        candidate = PersonaField.from_dict(data)
        if candidate.is_empty():
            continue

        current: PersonaField = getattr(profile, name)
        candidate.evidence = _merge_strings(current.evidence, candidate.evidence)
        candidate.source_turns = _merge_strings(
            current.source_turns, candidate.source_turns
        )
        candidate.evidence_count = max(
            current.evidence_count + 1,
            candidate.evidence_count,
            len(candidate.evidence),
        )
        candidate.last_updated = now
        setattr(profile, name, candidate)
        changed = True

    if changed:
        profile.generated_at = now
    return profile


def _string_list(value: Any, max_items: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    result = [str(item).strip() for item in value if str(item).strip()]
    return result[-max_items:]


def _merge_strings(first: list[str], second: list[str], max_items: int = 8) -> list[str]:
    return list(dict.fromkeys(item for item in [*first, *second] if item))[-max_items:]


def _format_value(value: str | list[str] | None) -> str:
    if isinstance(value, list):
        return "; ".join(value)
    return str(value or "")


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
