"""LLM extraction for the structured behavior-oriented persona."""

import json
import logging
import re
from typing import Any, Protocol

try:
    from prompting.persona_schema import (
        PERSONA_FIELD_ORDER,
        PERSONA_TEMPLATE,
        PersonaProfile,
        apply_update,
    )
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from persona_schema import (  # type: ignore
        PERSONA_FIELD_ORDER,
        PERSONA_TEMPLATE,
        PersonaProfile,
        apply_update,
    )

logger = logging.getLogger(__name__)


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


_FIELD_EXTRACTION_PROMPT = """\
You are reviewing a conversation to maintain a durable user persona.

## Target Field
Name: {field_name}
Description: {description}
Value type: {value_type}
Allowed values: {allowed_values}
Current value: {current_value}

## Conversation Evidence
{history_block}

## Task
{task_instruction}

Rules:
- Analyze only the target field.
- User messages are primary evidence. Assistant messages only provide context.
- Infer patterns only from repeated or strong evidence.
- Prefer explicit facts and confirmed corrections over weak inference.
- Do not include names, timezones, demographics, sensitive traits, secrets,
  unrelated personal facts, temporary tasks, or one-off requests.
- Return the complete best value for the target field, not an incremental fragment.
- Use a string for scalar fields and a list of strings for list fields.
- If the conversation does not support this field, return a null value.
- Do not use smart quotes or any formatting in your response.

Return ONLY JSON:
{{
  "value": "string, list of strings, or null",
  "confidence": 0.0,
  "evidence": ["short paraphrased evidence"],
  "source_turns": ["turn-1"],
  "source": "explicit, inferred, or mixed"
}}
"""

_FULL_PROFILE_TASK = "Extract the target field from the full conversation."
_UPDATE_TASK = "Revise the target field only if the conversation supports a change."


def extract_update(
    profile: PersonaProfile,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: Generator,
) -> dict[str, Any]:
    """Extract field updates after the latest conversation turn."""
    turns = [
        *recent_turns,
        {"turn_id": "latest-turn", "query": query, "response": response},
    ]
    return extract_fields(profile, turns, generator, _UPDATE_TASK)


def build_profile_from_history(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
    existing_profile: PersonaProfile | None = None,
) -> PersonaProfile:
    """Build a persona by extracting every schema field independently."""
    profile = existing_profile or PersonaProfile()
    update = extract_fields(profile, conversation_history, generator, _FULL_PROFILE_TASK)
    return apply_update(profile, update)


def extract_fields(
    profile: PersonaProfile,
    turns: list[dict[str, Any]],
    generator: Generator,
    task_instruction: str,
) -> dict[str, Any]:
    """Ask the LLM about each schema field and combine supported results."""
    fields: dict[str, Any] = {}
    history_block = _format_history_block(turns)

    for field_name in PERSONA_FIELD_ORDER:
        value = _extract_field(
            profile,
            field_name,
            history_block,
            generator,
            task_instruction,
        )
        if value is not None:
            fields[field_name] = value
    return {"fields": fields}


def _extract_field(
    profile: PersonaProfile,
    field_name: str,
    history_block: str,
    generator: Generator,
    task_instruction: str,
) -> dict[str, Any] | None:
    spec = PERSONA_TEMPLATE[field_name]
    prompt = _FIELD_EXTRACTION_PROMPT.format(
        field_name=field_name,
        description=spec["description"],
        value_type=spec["value_type"],
        allowed_values=spec.get("allowed_values") or "not restricted",
        current_value=json.dumps(getattr(profile, field_name).value),
        history_block=history_block,
        task_instruction=task_instruction,
    )

    try:
        result = _parse_json(generator.generate(prompt))
        return _normalize_field_result(field_name, result)
    except Exception:
        logger.warning("Persona extraction failed for field %s.", field_name, exc_info=True)
        return None


def _normalize_field_result(
    field_name: str,
    result: dict[str, Any],
) -> dict[str, Any] | None:
    """Normalize common LLM response variations for one schema field."""
    value = result.get("value")
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in {"", "null", "none", "unknown", "not supported"}:
            return None

    spec = PERSONA_TEMPLATE[field_name]
    if spec["value_type"] == "list":
        value = value if isinstance(value, list) else [value]
        value = [
            str(item).strip()
            for item in value
            if item is not None
            and str(item).strip().lower()
            not in {"", "null", "none", "unknown", "not supported"}
        ]
    elif not isinstance(value, str):
        return None

    allowed_values = spec.get("allowed_values")
    if allowed_values and value not in allowed_values:
        return None
    if value in (None, "", []):
        return None

    result["value"] = value
    return result


def _format_history_block(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(no conversation history)"

    blocks = []
    for index, turn in enumerate(turns, start=1):
        label = str(turn.get("turn_id") or turn.get("timestamp") or f"turn-{index}")
        user = str(turn.get("query") or turn.get("user") or "").strip()
        assistant = str(turn.get("response") or turn.get("assistant") or "").strip()
        blocks.append(f"[{label}]\nUser: {user}\nAssistant: {assistant}")
    return "\n\n".join(blocks)


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    parsed = json.loads(match.group(0) if match else text)
    if not isinstance(parsed, dict):
        raise ValueError("Persona response must be a JSON object.")
    return parsed
