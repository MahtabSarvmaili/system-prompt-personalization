"""Conversation generation pipeline for the BioASQ medical PoC dataset.

Generates a 4-turn (8-message) multi-turn conversation for each
(BioASQRecord, MedicalPersona) pair:

    Turn 1: persona-rewritten initial question + assistant answer (with ideal_answer hint)
    Turn 2: first follow-up question  + assistant answer (context-constrained, Option A)
    Turn 3: second follow-up question + assistant answer
    Turn 4: third follow-up question  + assistant answer

All four turns share the same context passages (Option A).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

try:
    from spikes.biomedical.dataset import BioASQRecord
    from spikes.biomedical.persona import MedicalPersona
    from spikes.biomedical.pubmed_efetch import extract_pmids, fetch_abstract_contexts
    from spikes.biomedical.validate import (
        validate_exact_answer_coverage,
        validate_followup_answer,
        validate_intent_drift,
    )
except ModuleNotFoundError:
    from dataset import BioASQRecord
    from persona import MedicalPersona
    from pubmed_efetch import extract_pmids, fetch_abstract_contexts
    from validate import (
        validate_exact_answer_coverage,
        validate_followup_answer,
        validate_intent_drift,
    )


logger = logging.getLogger(__name__)

NUM_FOLLOWUPS = 3

# ---------------------------------------------------------------------------
# Generator protocol (mirrors spikes/persona_extractor.py)
# ---------------------------------------------------------------------------

class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


# ---------------------------------------------------------------------------
# Context formatting helpers
# ---------------------------------------------------------------------------

_MAX_CONTEXT_CHARS = 3000


_MAX_FOLLOWUP_CONTEXT_CHARS = 24000


def _format_contexts(
    contexts: list[dict[str, Any]],
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
    label: str = "Passage",
) -> str:
    parts: list[str] = []
    total = 0
    for i, ctx in enumerate(contexts, start=1):
        text = str(ctx.get("text", "")).strip()
        if not text:
            continue
        entry = f"[{label} {i}]\n{text}"
        total += len(entry)
        if total > max_chars and parts:
            break
        parts.append(entry)
    return "\n\n".join(parts) if parts else "(no context available)"


# ---------------------------------------------------------------------------
# Step 1: rewrite_question
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM = """\
You are simulating a medical user with a specific background and needs. \
Rewrite the given medical question exactly as this user would naturally phrase it. \
The rewritten question must preserve the original medical intent completely — \
ask about the same condition, treatment, mechanism, or fact. \
Do NOT add new medical topics or remove key medical specifics. \
Output only the rewritten question, with no preamble or explanation.\
"""

_REWRITE_USER = """\
## User profile
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- Information goal: {information_goal}
- Communication style: {communication_style}

## Original medical question
{original_question}

## Context scope (the passages available to answer this question)
{context_summary}

## Expert reference answer (for scope — do not quote directly)
{ideal_answer}

Rewrite the question in the voice of this user. \
Reflect their literacy level and communication style naturally. \
Preserve every medically specific detail. \
Output only the rewritten question.\
"""

_CONTEXT_SUMMARY_CHARS = 800


def rewrite_question(
    original: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    ideal_answer: str,
    generator: Generator,
) -> str:
    """Rewrite a BioASQ question to match the user persona.

    Args:
        original: The original BioASQ question body.
        persona: The target user persona.
        contexts: Context passages (used to anchor the scope of the question).
        ideal_answer: Expert reference answer (used as scope, not quoted).
        generator: LLM generator.

    Returns:
        The rewritten question string.
    """
    context_summary = _format_contexts(contexts, max_chars=_CONTEXT_SUMMARY_CHARS)
    prompt = _REWRITE_USER.format(
        role=persona.role,
        medical_literacy=persona.medical_literacy,
        emotional_context=persona.emotional_context,
        information_goal=persona.information_goal,
        communication_style=persona.communication_style,
        original_question=original.strip(),
        context_summary=context_summary,
        ideal_answer=ideal_answer.strip()[:500],
    )
    result = generator.generate(prompt, system_prompt=_REWRITE_SYSTEM)
    return result.strip() or original


# ---------------------------------------------------------------------------
# Step 2: generate_answer (turn 1)
# ---------------------------------------------------------------------------

_ANSWER_USER_TEMPLATE = """\
## Retrieved context passages
{context}

## Question
{question}

## Expert reference answer (factual anchor — do not quote verbatim)
{ideal_answer}

Answer the question using the context passages above. \
Use the expert reference only to ensure factual accuracy. \
Do not reproduce the reference verbatim.\
"""


def generate_answer(
    question: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    ideal_answer: str,
    generator: Generator,
) -> str:
    """Generate the assistant's answer to the personalized turn-1 question.

    Args:
        question: The persona-rewritten question.
        persona: Used to derive the system prompt.
        contexts: Retrieved context passages.
        ideal_answer: BioASQ expert reference answer (used as a generation hint).
        generator: LLM generator.

    Returns:
        The generated assistant answer.
    """
    system_prompt = persona.system_prompt()
    prompt = _ANSWER_USER_TEMPLATE.format(
        context=_format_contexts(contexts),
        question=question.strip(),
        ideal_answer=ideal_answer.strip()[:500],
    )
    return generator.generate(prompt, system_prompt=system_prompt).strip()


# ---------------------------------------------------------------------------
# Step 3: generate_followup_questions
# ---------------------------------------------------------------------------

_FOLLOWUP_SYSTEM = """\
You are simulating a medical user asking follow-up questions after receiving \
an answer from an assistant. Generate realistic, natural follow-up questions \
that this specific user would ask next.

CRITICAL CONSTRAINTS:
1. Each question must be answerable using ONLY the provided PubMed abstracts.
2. Each question must flow naturally from the conversation so far.
3. Each question must reflect the user's role, literacy, and goals.
4. Do NOT introduce topics not supported by the abstracts.

Output exactly a JSON array of {n} strings and nothing else.
Example: ["Question one?", "Question two?", "Question three?"]\
"""

_FOLLOWUP_USER_TEMPLATE = """\
## User profile
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- User goals: {goals}

## PubMed abstracts (follow-up questions must be answerable from these)
{context}

## Conversation so far
User: {question}
Assistant: {answer}

Generate exactly {n} follow-up questions this user would naturally ask next. \
Ground each question in the provided PubMed abstracts. \
Seed the questions around the user's goals above. \
Output only a JSON array of {n} question strings.\
"""


def generate_followup_questions(
    question: str,
    answer: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    n: int = NUM_FOLLOWUPS,
) -> list[str]:
    """Generate follow-up questions seeded by persona goals and constrained to the context.

    Args:
        question: The turn-1 user question.
        answer: The turn-1 assistant answer.
        persona: The user persona (used to seed goals and literacy).
        contexts: Context passages (follow-ups must be answerable from these).
        generator: LLM generator.
        n: Number of follow-up questions to generate (default 3).

    Returns:
        A list of exactly ``n`` follow-up question strings. If fewer can be
        parsed, the list is padded with generic continuations.
    """
    goals_text = "; ".join(persona.goals) if persona.goals else "get a clear and accurate answer"
    system_prompt = _FOLLOWUP_SYSTEM.format(n=n)
    prompt = _FOLLOWUP_USER_TEMPLATE.format(
        role=persona.role,
        medical_literacy=persona.medical_literacy,
        emotional_context=persona.emotional_context,
        goals=goals_text,
        context=_format_contexts(
            contexts,
            max_chars=_MAX_FOLLOWUP_CONTEXT_CHARS,
            label="Abstract",
        ),
        question=question.strip(),
        answer=answer.strip()[:600],
        n=n,
    )
    raw = generator.generate(prompt, system_prompt=system_prompt).strip()
    questions = _parse_followup_list(raw, n=n)
    return questions


def _parse_followup_list(raw: str, *, n: int) -> list[str]:
    """Parse a JSON array of follow-up questions from LLM output."""
    # Try extracting a JSON array anywhere in the response
    match = re.search(r"\[.*?\]", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                questions = [str(q).strip() for q in parsed if str(q).strip()]
                if questions:
                    return _pad_or_trim(questions, n)
        except json.JSONDecodeError:
            pass

    # Fallback: extract numbered or bulleted lines
    lines = [
        re.sub(r"^[\d\.\-\*\)]+\s*", "", line).strip()
        for line in raw.splitlines()
        if line.strip() and re.match(r"^[\d\.\-\*\)]", line.strip())
    ]
    if lines:
        return _pad_or_trim(lines, n)

    # Last resort: split by question marks
    segments = [s.strip() + "?" for s in raw.split("?") if s.strip()]
    if segments:
        return _pad_or_trim(segments, n)

    logger.warning("Could not parse follow-up questions from LLM output; using placeholders.")
    return [f"Can you tell me more about this? (follow-up {i + 1})" for i in range(n)]


def _pad_or_trim(questions: list[str], n: int) -> list[str]:
    if len(questions) >= n:
        return questions[:n]
    while len(questions) < n:
        questions.append(f"Could you elaborate further? (follow-up {len(questions) + 1})")
    return questions


# ---------------------------------------------------------------------------
# Step 4: generate_followup_answer (Option A — no ideal_answer hint)
# ---------------------------------------------------------------------------

_FOLLOWUP_ANSWER_TEMPLATE = """\
## Retrieved context passages
{context}

## Previous conversation
{history}

## Follow-up question
{question}

Answer the follow-up question using only the context passages above. \
If the context does not contain enough information, say so clearly.\
"""


def generate_followup_answer(
    question: str,
    contexts: list[dict[str, Any]],
    prior_turns: list[dict[str, str]],
    persona: MedicalPersona,
    generator: Generator,
) -> str:
    """Generate the assistant's answer to a follow-up question (Option A).

    No ideal_answer hint is used — the answer is grounded solely in the
    original context passages, consistent with how a real RAG system operates.

    Args:
        question: The follow-up question.
        contexts: Original context passages (shared across all turns, Option A).
        prior_turns: List of prior ``{"user": ..., "assistant": ...}`` dicts.
        persona: Used to derive the system prompt.
        generator: LLM generator.

    Returns:
        The generated assistant answer.
    """
    history_lines: list[str] = []
    for turn in prior_turns[-3:]:  # Keep last 3 turns for context
        history_lines.append(f"User: {turn['user']}")
        history_lines.append(f"Assistant: {turn['assistant']}")
    history_text = "\n".join(history_lines) if history_lines else "(start of conversation)"

    prompt = _FOLLOWUP_ANSWER_TEMPLATE.format(
        context=_format_contexts(contexts),
        history=history_text,
        question=question.strip(),
    )
    return generator.generate(prompt, system_prompt=persona.system_prompt()).strip()


def _format_turn_history(prior_turns: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for turn in prior_turns:
        lines.append(f"User: {turn['user']}")
        lines.append(f"Assistant: {turn['assistant']}")
    return "\n".join(lines) if lines else "(start of conversation)"


# ---------------------------------------------------------------------------
# Orchestrator: build_conversation
# ---------------------------------------------------------------------------

def _followup_contexts_for_record(
    record: BioASQRecord,
    snippet_contexts: list[dict[str, Any]],
    *,
    abstract_cache: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch full PubMed abstracts for follow-up question generation."""
    pmids = extract_pmids(
        record.snippets,
        documents=record.documents,
        contexts=snippet_contexts,
    )
    if not pmids:
        logger.warning(
            "No PubMed IDs found for bioasq_id=%s; using snippet contexts for follow-ups.",
            record.bioasq_id,
        )
        return snippet_contexts, "snippets"

    abstract_contexts = fetch_abstract_contexts(pmids, cache=abstract_cache)
    if abstract_contexts:
        return abstract_contexts, "pubmed_abstracts"

    logger.warning(
        "PubMed efetch returned no abstracts for bioasq_id=%s; using snippet contexts.",
        record.bioasq_id,
    )
    return snippet_contexts, "snippets"


def build_conversation(
    record: BioASQRecord,
    persona: MedicalPersona,
    generator: Generator,
    *,
    abstract_cache: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate a complete 4-turn conversation from a BioASQ record and persona.

    The returned dict is in the format expected by ``to_extractor_history`` in
    ``step1_prepare_conversations_and_personas.py``:

        {
            "conversation_id": str,
            "turns": [{"speaker": "user"|"agent", "text": str}, ...],
            "contexts": [...],
            "metadata": {...},
        }

    Args:
        record: A BioASQ-QA record with question body, snippets, and ideal answer.
        persona: The medical user persona to simulate.
        generator: LLM generator.

    Returns:
        A conversation dict ready to be serialised to the output JSONL.
    """
    contexts = record.to_contexts()
    conversation_id = f"bioasq-{record.bioasq_id}"

    # Turn 1: rewrite and validate
    rewritten = rewrite_question(record.body, persona, contexts, record.ideal_answer, generator)
    drift_passed, drift_reason = validate_intent_drift(record.body, rewritten, contexts, generator)

    answer_1 = generate_answer(rewritten, persona, contexts, record.ideal_answer, generator)
    coverage_passed, coverage_reason, missing_groups, coverage_details = (
        validate_exact_answer_coverage(
            answer_1,
            record.exact_answer,
            ideal_answers=record.ideal_answers,
            question=record.body,
            generator=generator,
        )
    )

    # Turns 2-4: follow-up questions and answers
    followup_contexts, followup_context_source = _followup_contexts_for_record(
        record,
        contexts,
        abstract_cache=abstract_cache,
    )
    followup_questions = generate_followup_questions(
        rewritten,
        answer_1,
        persona,
        followup_contexts,
        generator,
    )

    prior_turns = [{"user": rewritten, "assistant": answer_1}]
    followup_answers: list[str] = []
    followup_answer_flags: list[dict[str, Any]] = []
    for turn_id, fq in enumerate(followup_questions, start=2):
        fa = generate_followup_answer(fq, contexts, prior_turns, persona, generator)
        answered, answer_reason = validate_followup_answer(
            fq,
            fa,
            generator,
            conversation_history=_format_turn_history(prior_turns),
        )
        followup_answers.append(fa)
        followup_answer_flags.append({
            "turn_id": turn_id,
            "query": fq,
            "response": fa,
            "flagged": not answered,
            "reason": answer_reason,
        })
        prior_turns.append({"user": fq, "assistant": fa})

    # Assemble turns list (alternating user/agent)
    turns: list[dict[str, str]] = [{"speaker": "user", "text": rewritten}, {"speaker": "agent", "text": answer_1}]
    for fq, fa in zip(followup_questions, followup_answers):
        turns.append({"speaker": "user", "text": fq})
        turns.append({"speaker": "agent", "text": fa})

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "contexts": contexts,
        "metadata": {
            "source": {
                "bioasq_id": record.bioasq_id,
                "question_type": record.question_type,
                "original_question": record.body,
                "ideal_answers": record.ideal_answers,
                "exact_answer": record.exact_answer,
            },
            "persona": persona.to_dict(),
            "intent_drift_flag": {
                "flagged": not drift_passed,
                "reason": drift_reason,
            },
            "exact_answer_coverage_flag": {
                "flagged": not coverage_passed,
                "reason": coverage_reason,
                "missing": missing_groups,
                **coverage_details,
            },
            "followup_context_source": followup_context_source,
            "followup_pmids": extract_pmids(
                record.snippets,
                documents=record.documents,
                contexts=contexts,
            ),
            "followup_unanswered_flag": {
                "flagged": any(flag["flagged"] for flag in followup_answer_flags),
                "flagged_count": sum(1 for flag in followup_answer_flags if flag["flagged"]),
                "turns": followup_answer_flags,
            },
        },
    }
