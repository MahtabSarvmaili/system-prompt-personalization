"""LLM-based generation of a personalized system prompt from the user persona."""

import logging

from generation.base_generator import BaseGenerator
from persona.persona_schema import PersonaProfile

logger = logging.getLogger(__name__)

_GENERIC_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions accurately and concisely "
    "based on the provided context. If the context does not contain enough information "
    "to answer the question, say so clearly."
)

_BUILDER_PROMPT_TEMPLATE = """\
You are a system prompt engineer. Your task is to write a concise system prompt for a \
RAG (Retrieval-Augmented Generation) assistant that will be tailored to the specific user \
described below.

## User Persona
{persona_summary}

## Instructions
Write a system prompt (2-4 sentences) that instructs the RAG assistant to:
1. Match the user's apparent expertise level and professional background.
2. Use the user's preferred tone and depth of explanation.
3. Focus on the user's stated goals where relevant.
4. Answer accurately from the provided context.

Return ONLY the system prompt text, with no preamble, explanation, or surrounding quotes.
"""


def build_system_prompt(profile: PersonaProfile, generator: BaseGenerator) -> str:
    """Generate a personalized system prompt from the current user persona.

    Returns a generic fallback prompt without calling the LLM if the persona
    is empty (cold start), avoiding an unnecessary LLM call.
    """
    if profile.is_empty():
        logger.debug("Persona is empty; using generic system prompt.")
        return _GENERIC_SYSTEM_PROMPT

    prompt = _BUILDER_PROMPT_TEMPLATE.format(
        persona_summary=profile.to_prompt_summary(),
    )

    try:
        system_prompt = generator.generate(prompt).strip()
        if not system_prompt:
            logger.warning("System prompt generator returned empty string; using generic.")
            return _GENERIC_SYSTEM_PROMPT
        logger.debug("Generated personalized system prompt:\n%s", system_prompt)
        return system_prompt
    except Exception:
        logger.warning(
            "System prompt generation failed; falling back to generic.", exc_info=True
        )
        return _GENERIC_SYSTEM_PROMPT
