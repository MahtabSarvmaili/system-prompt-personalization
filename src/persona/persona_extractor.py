"""LLM-based extraction and update of the user persona from conversation turns."""

import json
import logging
import re
from typing import Any

from generation.base_generator import BaseGenerator
from persona.persona_schema import ALLOWED_FIELDS, PersonaProfile

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT_TEMPLATE = """\
You are a persona analysis assistant. Your task is to update a structured user profile based on a conversation between a user and a RAG (Retrieval-Augmented Generation) system.

## Current User Persona
{persona_summary}

## Recent Conversation History
{history_block}

## Latest Turn
User: {query}
Assistant: {response}

## Instructions
Analyse the latest turn and any supporting context from recent history. Based solely on what can be directly inferred from the conversation about the user's professional context, update the persona fields below.

IMPORTANT RULES:
- Only update fields where the conversation provides clear evidence.
- Do NOT infer or include any demographic information (gender, race, ethnicity, age, sexual orientation, disability, economic class, etc.).
- Do NOT include personal facts unrelated to professional RAG usage (hobbies, family, food preferences, etc.).
- If a field cannot be meaningfully updated from this conversation, omit it from your response.
- For preferred_depth, use only: shallow, medium, or deep.
- For preferred_tone, use only: formal or conversational.
- Do NOT use smart quotes or any formatting in your response.

Return ONLY a JSON object containing the fields to update. Use exactly these field names:
role, seniority, technical_domains, preferred_depth, preferred_tone, goals

Example output:
{{"role": "software engineer", "preferred_depth": "deep"}}

If nothing can be inferred, return an empty object: {{}}
"""


def _format_history_block(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(no prior conversation history)"
    lines = []
    for turn in turns:
        lines.append(f"User: {turn.get('query', '')}")
        lines.append(f"Assistant: {turn.get('response', '')}")
        lines.append("")
    return "\n".join(lines).strip()


def _parse_json_from_response(text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response, tolerating markdown code fences."""
    text = text.strip()

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()

    # Find the first {...} block
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        text = brace_match.group(0)

    return json.loads(text)


def extract_update(
    profile: PersonaProfile,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: BaseGenerator,
) -> dict[str, Any]:
    """Call the persona-update LLM and return a raw dict of fields to apply.

    On any failure (LLM error, JSON parse error), logs a warning and returns
    an empty dict so the caller can skip the update without crashing.
    """
    prompt = _EXTRACTION_PROMPT_TEMPLATE.format(
        persona_summary=profile.to_prompt_summary(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )

    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("Persona update LLM call failed; skipping update.", exc_info=True)
        return {}

    try:
        result = _parse_json_from_response(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse persona update JSON from LLM response; skipping update.\n"
            "Raw response: %s",
            raw[:500],
        )
        return {}

    # Filter to only allowed fields before returning so apply_update has less to discard
    return {k: v for k, v in result.items() if k in ALLOWED_FIELDS}
