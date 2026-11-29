"""LLM extraction for a free-form Markdown user persona."""

import logging
import re
from typing import Any, Protocol

try:
    from prompting.freeform_persona_schema import FreeFormPersona, save
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from freeform_persona_schema import FreeFormPersona, save  # type: ignore

logger = logging.getLogger(__name__)


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


_FREEFORM_PROMPT_TEMPLATE = """\
You are maintaining a compact, durable user persona in Markdown.

## Current Persona
{current_persona}

## Conversation Evidence
{history_block}

Review the conversation and produce the complete revised persona.

Focus on:
1. The user's role, skill level, goals, priorities, preferences, behavioral
   patterns, problem-solving style, and workflow habits.
2. The user's expectations about how the assistant should behave, communicate,
   collaborate, and operate.
3. Repeated corrections, pet peeves, and significant characteristics that would
   help an assistant be more useful in future sessions.

Rules:
- Prioritize information that prevents the user from repeating or correcting
  themselves in the future.
- Infer behavioral patterns only from repeated or strong evidence.
- Prefer explicit facts and confirmed corrections over weak inference.
- Do not include names, timezones, demographics, sensitive traits, secrets,
  or unrelated personal facts.
- Do not include task progress, session outcomes, temporary TODOs, one-off
  requests, or facts likely to become stale soon.
- Write compact declarative observations, not commands.
- Preserve useful existing information unless new evidence corrects it.
- Remove or revise contradicted information.

Return ONLY the complete Markdown persona. Use any headings or bullets that make
the profile clear. If no useful persona information exists, return an empty string.
"""


def build_persona_from_history(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
    existing_persona: FreeFormPersona | None = None,
) -> FreeFormPersona:
    """Build or revise a free-form persona from conversation history."""
    persona = existing_persona or FreeFormPersona()
    prompt = _FREEFORM_PROMPT_TEMPLATE.format(
        current_persona=persona.to_prompt_summary(),
        history_block=_format_history_block(conversation_history),
    )
    try:
        return FreeFormPersona(_strip_code_fence(generator.generate(prompt)))
    except Exception:
        logger.warning("Free-form persona extraction failed.", exc_info=True)
        return persona


def build_and_save(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
    output_path: str,
    existing_persona: FreeFormPersona | None = None,
) -> FreeFormPersona:
    """Build a free-form persona and save it to a Markdown file."""
    persona = build_persona_from_history(
        conversation_history, generator, existing_persona
    )
    save(persona, output_path)
    return persona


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


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    fence = re.fullmatch(r"```(?:markdown|md)?\s*([\s\S]*?)```", text)
    return fence.group(1).strip() if fence else text
