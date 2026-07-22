"""Conversation generation pipeline for the BioASQ medical PoC dataset.

Generates a multi-turn conversation for each (BioASQRecord, MedicalPersona) pair:

    Turn 1: persona-rewritten initial question (with relevant self-background) + assistant answer (with ideal_answer hint)
    Turns 2+: follow-up questions and assistant answers (one pair per follow-up turn)

The target number of follow-up turns is ``clamp(len(contexts) + 2, 3, 9)``, where
``contexts`` is the set of PubMed abstracts (or snippet fallbacks) used for
follow-up generation. The effective count may be reduced further when context is
too thin to support the target.

Turn 1 answers are grounded in the BioASQ snippet contexts.
Follow-up questions are generated from — and follow-up answers are grounded in —
the full PubMed abstracts for the same PMIDs, falling back to snippets when
abstracts are unavailable. The JSONL ``contexts`` field stores those abstracts
(one per PMID) rather than BioASQ snippets.

Follow-up questions are filtered by a hallucinated-premise pattern check and
a predictive LLM grounding check before being committed to the conversation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

try:
    from spikes.biomedical.dataset import BioASQRecord, MashQARecord
    from spikes.biomedical.persona import MedicalPersona
    from spikes.biomedical.pubmed_efetch import extract_pmids, fetch_abstract_contexts
    from spikes.biomedical.validate import (
        validate_duplicate_user_queries,
        validate_exact_answer_coverage,
        validate_followup_answer,
        validate_followup_grounding,
        validate_intent_drift,
        extract_article_followup_seeds,
        validate_turn1_answer_grounding,
    )
except ModuleNotFoundError:
    from dataset import BioASQRecord, MashQARecord
    from persona import MedicalPersona
    from pubmed_efetch import extract_pmids, fetch_abstract_contexts
    from validate import (
        validate_duplicate_user_queries,
        validate_exact_answer_coverage,
        validate_followup_answer,
        validate_followup_grounding,
        validate_intent_drift,
        extract_article_followup_seeds,
        validate_turn1_answer_grounding,
    )


logger = logging.getLogger(__name__)

# Extra follow-up turns added on top of the per-document count.
FOLLOWUP_EXTRA_TURNS = 2
FOLLOWUP_MIN_TURNS = 3
FOLLOWUP_MAX_TURNS = 9

# Minimum total context characters required to generate follow-up questions.
# Below this threshold the follow-up count is reduced to avoid unanswerable turns.
_MIN_CONTEXT_CHARS_FOR_FOLLOWUPS = 300

# Regex that detects questions referencing passages/abstracts by number — a reliable
# signal that the model is grounding a question in the labelled context view it was
# shown during generation, which won't be available when the answer is produced.
_HALLUCINATED_PREMISE_RE = re.compile(
    r"\b(?:abstract|passage)\s+\d+\b",
    re.IGNORECASE,
)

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
_FOLLOWUP_ANSWER_CONTEXT_CHARS = 1200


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


def _format_contexts_for_generation(
    contexts: list[dict[str, Any]],
    *,
    max_chars: int = _MAX_FOLLOWUP_CONTEXT_CHARS,
) -> str:
    """Format contexts for follow-up question generation without numbered labels.

    Labels are deliberately omitted so the model cannot reference passages by number
    in the questions it generates (e.g. "as stated in Abstract 2").
    Passages are separated by a horizontal rule instead.
    """
    parts: list[str] = []
    total = 0
    for ctx in contexts:
        text = str(ctx.get("text", "")).strip()
        if not text:
            continue
        total += len(text)
        if total > max_chars and parts:
            break
        parts.append(text)
    return "\n\n---\n\n".join(parts) if parts else "(no context available)"


def _total_context_chars(contexts: list[dict[str, Any]]) -> int:
    return sum(len(str(c.get("text", ""))) for c in contexts)


def _target_followup_count(contexts: list[dict[str, Any]]) -> int:
    """Return the desired number of follow-up turns for a context set."""
    raw = len(contexts) + FOLLOWUP_EXTRA_TURNS
    return max(FOLLOWUP_MIN_TURNS, min(FOLLOWUP_MAX_TURNS, raw))


def _target_followup_count_for_article(article_len: int, *, section_count: int = 0) -> int:
    """Return the desired number of follow-up turns for a WebMD article.

    Uses section density rather than length alone so long repetitive articles
    do not request more follow-ups than there are distinct topics.

    Thresholds (length-based cap, further limited by section count):

        < 2 000 chars  → 3 follow-ups  (FOLLOWUP_MIN_TURNS)
        2 000–3 999    → 4 follow-ups
        ...
        ≥ 12 000 chars → up to 9 follow-ups  (FOLLOWUP_MAX_TURNS)

    When ``section_count`` is provided, the result is capped at
    ``min(5, max(3, section_count - 1))``.
    """
    raw = article_len // 2000 + 3
    length_based = max(FOLLOWUP_MIN_TURNS, min(FOLLOWUP_MAX_TURNS, raw))
    if section_count <= 0:
        return length_based
    section_based = max(FOLLOWUP_MIN_TURNS, min(5, section_count - 1))
    return min(length_based, section_based)


def _count_article_sections(article_text: str) -> int:
    """Estimate distinct topical sections in a WebMD article."""
    paragraphs = [p.strip() for p in article_text.split("\n\n") if p.strip()]
    substantive = 0
    for paragraph in paragraphs:
        if len(paragraph) < 60:
            continue
        # Short title-like lines often precede sections in WebMD exports.
        if len(paragraph) < 100 and paragraph.endswith(":"):
            substantive += 1
            continue
        substantive += 1
    return max(1, substantive)


def _extract_context_around_answer(
    article_text: str,
    answer_span: str,
    *,
    window_chars: int = 1200,
) -> str:
    """Return article text surrounding the reference answer span."""
    article = article_text.strip()
    span = answer_span.strip()
    if not article:
        return ""
    if not span:
        return article[:window_chars]
    index = article.lower().find(span[:80].lower())
    if index < 0:
        return article[:window_chars]
    start = max(0, index - window_chars // 2)
    end = min(len(article), index + len(span) + window_chars // 2)
    return article[start:end]


def compute_answer_length_vs_context_ratio(
    answer: str,
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return answer length, context length, and their ratio for quality metrics."""
    answer_chars = len(answer.strip())
    context_chars = _total_context_chars(contexts)
    ratio = round(answer_chars / context_chars, 4) if context_chars else None
    return {
        "ratio": ratio,
        "answer_chars": answer_chars,
        "context_chars": context_chars,
    }


def _mean_numeric(values: list[int | float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


# ---------------------------------------------------------------------------
# Step 1: rewrite_question
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM = """\
You are simulating a medical user with a specific background and needs. \
Rewrite the given medical question as this user would naturally open a conversation \
with a medical assistant.

The rewritten message must:
1. Preserve the original medical intent completely — ask about the same condition, \
treatment, mechanism, or fact.
2. Begin with one or two sentences of relevant background: who the user is, who the \
question concerns (if not themselves), and any situational details that would help \
an assistant tailor the answer. Include only background that matters for answering \
this question; do not recite the full profile.
3. Reflect the user's literacy level and communication style.

Do NOT add new medical topics or remove key medical specifics. \
Output only the rewritten user message, with no preamble or explanation.\
"""

_REWRITE_USER = """\
## User profile
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- Information goal: {information_goal}
- Communication style: {communication_style}
- Goals:
{goals}

## Original medical question
{original_question}

## Context scope (the passages available to answer this question)
{context_summary}
{ideal_answer_section}
Rewrite this as the user's opening message. \
Open with brief background that makes the persona evident and gives context an \
assistant would need (for example: a patient describing their diagnosis, a caregiver \
explaining who they support, a clinician describing the clinical scenario they face). \
Omit profile details that would not change how this question should be answered. \
Then ask the medical question, preserving every medically specific detail. \
Reflect their literacy level, emotional context, and communication style naturally. \
Output only the rewritten user message.\
"""

# MASH-QA follow-up oversampling (higher than BioASQ to reduce fallback rate).
_MASHQA_FOLLOWUP_OVERSAMPLE_FACTOR = 3

# Maximum share of follow-up slots that may be fallbacks before resampling.
_MASHQA_MAX_FALLBACK_RATIO = 0.5

# Intent-drift rewrite attempts for MASH-QA before falling back to light framing.
_MASHQA_INTENT_DRIFT_MAX_ATTEMPTS = 3

_CONTEXT_SUMMARY_CHARS = 800
_MASHQA_CONTEXT_SUMMARY_CHARS = 2000
_MASHQA_ANSWER_ANCHOR_CHARS = 400


def rewrite_question(
    original: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    ideal_answer: str,
    generator: Generator,
) -> str:
    """Rewrite a BioASQ question to match the user persona.

    The rewritten turn-1 message opens with brief self-background (role, situation,
    and any details relevant to tailoring the answer) before the medical question.

    Args:
        original: The original BioASQ question body.
        persona: The target user persona.
        contexts: Context passages (used to anchor the scope of the question).
        ideal_answer: Expert reference answer (used as scope, not quoted).
        generator: LLM generator.

    Returns:
        The rewritten user message (background + question).
    """
    context_summary = _format_contexts(contexts, max_chars=_CONTEXT_SUMMARY_CHARS)
    goals = "\n".join(f"  - {goal}" for goal in persona.goals) or "  - (none specified)"
    ideal_answer_stripped = ideal_answer.strip()[:500]
    ideal_answer_section = (
        f"\n## Expert reference answer (for scope — do not quote directly)\n"
        f"{ideal_answer_stripped}\n"
        if ideal_answer_stripped
        else ""
    )
    prompt = _REWRITE_USER.format(
        role=persona.role,
        medical_literacy=persona.medical_literacy,
        emotional_context=persona.emotional_context,
        information_goal=persona.information_goal,
        communication_style=persona.communication_style,
        goals=goals,
        original_question=original.strip(),
        context_summary=context_summary,
        ideal_answer_section=ideal_answer_section,
    )
    result = generator.generate(prompt, system_prompt=_REWRITE_SYSTEM)
    return result.strip() or original


# ---------------------------------------------------------------------------
# MASH-QA question rewrite (consumer health / WebMD)
# ---------------------------------------------------------------------------

_REWRITE_MASHQA_SYSTEM = """\
You are simulating a lay health information seeker on a consumer health website. \
Rewrite the given medical question as this user would naturally open a conversation \
with a health assistant.

The rewritten message must:
1. Preserve the original medical intent completely — ask about the same condition, \
symptom, treatment, or fact. Keep the core question wording as close to the \
original as possible.
2. Begin with at most one short sentence of relevant background (who they are or \
why they are asking). Do not add clinical details not implied by the question.
3. Use plain, everyday language appropriate for a general audience.
4. Do NOT reframe the question as a clinical decision, literature review, or \
professional consultation.

Do NOT add new medical topics or remove key medical specifics. \
Output only the rewritten user message, with no preamble or explanation.\
"""

_REWRITE_MASHQA_LIGHT_SYSTEM = """\
You are simulating a lay health information seeker. Add at most one brief sentence \
of personal context, then ask the original medical question with minimal changes.

Rules:
- Preserve the original question's wording and medical intent exactly.
- Use plain everyday language.
- Output only the user message.\
"""

_REWRITE_MASHQA_USER = """\
## User profile
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- Communication style: {communication_style}
- Goal: {primary_goal}

## Original medical question
{original_question}

## Relevant article excerpt (scope for this question)
{context_summary}
{answer_anchor_section}
Rewrite this as the user's opening message. Keep the core medical question intact. \
Reflect their emotional context and communication style naturally but briefly. \
Output only the rewritten user message.\
"""

_REWRITE_MASHQA_LIGHT_USER = """\
## User profile
- Role: {role}
- Emotional context: {emotional_context}

## Original medical question (preserve wording)
{original_question}

Add at most one short sentence of context, then ask this question. \
Output only the user message.\
"""


def _mashqa_primary_goal(persona: MedicalPersona) -> str:
    return persona.goals[0] if persona.goals else "understand this health topic clearly"


def _light_persona_framing(
    original: str,
    persona: MedicalPersona,
    generator: Generator,
) -> str:
    """Fallback rewrite: minimal persona framing around the original question."""
    prompt = _REWRITE_MASHQA_LIGHT_USER.format(
        role=persona.role,
        emotional_context=persona.emotional_context,
        original_question=original.strip(),
    )
    result = generator.generate(prompt, system_prompt=_REWRITE_MASHQA_LIGHT_SYSTEM).strip()
    if result:
        return result
    return f"I'm a {persona.role} and I'm {persona.emotional_context} about this. {original.strip()}"


def rewrite_question_mashqa(
    original: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    answer_span: str,
    generator: Generator,
    *,
    light_mode: bool = False,
) -> str:
    """Rewrite a MASH-QA question for a consumer-health persona."""
    article_text = str(contexts[0].get("text", "")) if contexts else ""
    context_summary = _extract_context_around_answer(
        article_text,
        answer_span,
        window_chars=_MASHQA_CONTEXT_SUMMARY_CHARS,
    )
    if not context_summary:
        context_summary = _format_contexts(contexts, max_chars=_MASHQA_CONTEXT_SUMMARY_CHARS)

    answer_anchor_section = ""
    if answer_span.strip():
        answer_anchor_section = (
            "\n## Reference answer span from the article (for scope — do not quote directly)\n"
            f"{answer_span.strip()[:_MASHQA_ANSWER_ANCHOR_CHARS]}\n"
        )

    if light_mode:
        return _light_persona_framing(original, persona, generator)

    prompt = _REWRITE_MASHQA_USER.format(
        role=persona.role,
        medical_literacy=persona.medical_literacy,
        emotional_context=persona.emotional_context,
        communication_style=persona.communication_style,
        primary_goal=_mashqa_primary_goal(persona),
        original_question=original.strip(),
        context_summary=context_summary,
        answer_anchor_section=answer_anchor_section,
    )
    result = generator.generate(prompt, system_prompt=_REWRITE_MASHQA_SYSTEM).strip()
    return result or original


def rewrite_question_with_drift_recovery(
    original: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    generator: Generator,
    validator: Generator,
    *,
    ideal_answer: str = "",
    answer_span: str = "",
    mashqa: bool = False,
    max_attempts: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Rewrite a question with intent-drift validation and recovery."""
    metadata: dict[str, Any] = {
        "attempts": 0,
        "retried": False,
        "fallback_light_framing": False,
        "passed": True,
        "reason": "",
    }
    best_rewritten = original
    best_passed = False
    best_reason = ""

    attempts = _MASHQA_INTENT_DRIFT_MAX_ATTEMPTS if mashqa else max(1, max_attempts)
    light_mode = False

    for attempt in range(1, attempts + 1):
        metadata["attempts"] = attempt
        if mashqa:
            rewritten = rewrite_question_mashqa(
                original,
                persona,
                contexts,
                answer_span,
                generator,
                light_mode=light_mode or attempt >= 2,
            )
        else:
            rewritten = rewrite_question(
                original, persona, contexts, ideal_answer, generator
            )

        passed, reason = validate_intent_drift(
            original, rewritten, contexts, validator
        )
        if passed:
            metadata["passed"] = True
            metadata["reason"] = reason
            metadata["retried"] = attempt > 1
            return rewritten, metadata

        best_rewritten = rewritten
        best_passed = passed
        best_reason = reason
        metadata["retried"] = True

    if mashqa and not best_passed:
        light = _light_persona_framing(original, persona, generator)
        light_passed, light_reason = validate_intent_drift(
            original, light, contexts, validator
        )
        metadata["fallback_light_framing"] = True
        metadata["passed"] = light_passed
        metadata["reason"] = (
            light_reason
            if light_passed
            else f"drift after {attempts} attempts: {best_reason}; light fallback: {light_reason}"
        )
        return light if light_passed else light, metadata

    metadata["passed"] = best_passed
    metadata["reason"] = best_reason
    return best_rewritten, metadata


# ---------------------------------------------------------------------------
# Step 2: generate_answer (turn 1)
# ---------------------------------------------------------------------------

_ANSWER_USER_TEMPLATE = """\
## Retrieved context passages
{context}

## Question
{question}
{ideal_answer_section}
Answer the question using the context passages above. \
{reference_note}Do not reproduce the reference verbatim.\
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
    ideal_answer_stripped = ideal_answer.strip()[:500]
    ideal_answer_section = (
        f"\n## Expert reference answer (factual anchor — do not quote verbatim)\n"
        f"{ideal_answer_stripped}\n"
        if ideal_answer_stripped
        else ""
    )
    reference_note = (
        "Use the expert reference only to ensure factual accuracy. "
        if ideal_answer_stripped
        else ""
    )
    prompt = _ANSWER_USER_TEMPLATE.format(
        context=_format_contexts(contexts),
        question=question.strip(),
        ideal_answer_section=ideal_answer_section,
        reference_note=reference_note,
    )
    return generator.generate(prompt, system_prompt=system_prompt).strip()


def generate_answer_with_grounding_retry(
    question: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    ideal_answer: str,
    generator: Generator,
    validator: Generator,
    *,
    answer_span: str = "",
    max_attempts: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Generate a turn-1 answer with optional MASH-QA grounding validation."""
    metadata: dict[str, Any] = {
        "attempts": 0,
        "grounded": True,
        "reason": "not checked",
        "retried": False,
    }
    answer = ""
    for attempt in range(1, max_attempts + 1):
        metadata["attempts"] = attempt
        answer = generate_answer(question, persona, contexts, ideal_answer, generator)
        if not answer_span:
            metadata["grounded"] = True
            metadata["reason"] = "no answer span to validate"
            return answer, metadata

        grounded, reason = validate_turn1_answer_grounding(
            question,
            answer,
            contexts,
            validator,
            answer_span=answer_span,
        )
        metadata["grounded"] = grounded
        metadata["reason"] = reason
        if grounded:
            metadata["retried"] = attempt > 1
            return answer, metadata
        metadata["retried"] = True

    return answer, metadata


# ---------------------------------------------------------------------------
# Step 3: generate_followup_questions
# ---------------------------------------------------------------------------

_FOLLOWUP_MASHQA_SYSTEM = """\
You are simulating a lay health information seeker asking follow-up questions \
after reading a consumer health article. Generate realistic, plain-language \
follow-up questions this user would ask next.

RULES — follow every rule strictly:
1. Every question must be directly answerable from the context passages shown \
in the user message. Ask only about facts explicitly stated in those passages \
or in the assistant's previous answer.
2. Each question must deepen, clarify, or extend a specific point already raised \
in the conversation — do not jump to a new topic.
3. Use everyday language — avoid clinical jargon, guidelines, trial names, or \
dosing unless the article uses them.
4. NEVER reference a passage or abstract by number.
5. NEVER introduce a factual premise that is not stated in the passages.
6. Pick distinct angles from the suggested follow-up seeds when provided.

Output ONLY a valid JSON array of question strings — no preamble, no commentary.\
"""

_FOLLOWUP_SYSTEM = """\
You are simulating a medical user asking follow-up questions after receiving \
an answer from an assistant. Generate realistic, natural follow-up questions \
that this specific user would ask next.

RULES — follow every rule strictly:
1. Every question must be directly answerable from the context passages shown \
in the user message. Ask only about facts that are explicitly stated in those \
passages or in the assistant's previous answer.
2. Each question must deepen, clarify, or extend a specific point already raised \
in the conversation — do not jump to a new topic.
3. Each question must reflect the user's role, literacy level, and goals.
4. NEVER reference a passage or abstract by number (e.g. do NOT write \
"as stated in Abstract 2" or "according to Passage 3").
5. NEVER introduce a factual premise that is not stated in the passages \
(e.g. do NOT write "given that X occurs..." unless X is explicitly in the text).
6. If the passages cannot support a distinct new question, rephrase or narrow \
an existing angle rather than inventing a new topic.

Output ONLY a valid JSON array of question strings — no preamble, no commentary, \
no extra text outside the brackets. The exact number of questions to generate \
is specified in the user message.

GOOD output format example (your topic and count will differ):
["What is the standard starting dose used to reverse anticoagulant toxicity?", \
"How long does INR typically remain elevated after a long-acting anticoagulant exposure?", \
"Which patient factors are associated with higher risk of serious bleeding complications?", \
"Is vitamin K the first-line reversal agent for all anticoagulant poisonings?"]

Do NOT produce output like any of these:
["Based on Abstract 2, what does the NMR analysis show about protein conformation?", \
"Could you elaborate further? (follow-up 2)", \
"Given the lack of cannabinoid receptor interaction discussed in the passage, \
how is this clinically managed?"]\
"""

_FOLLOWUP_USER_TEMPLATE = """\
## User profile
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- User goals: {goals}

## Available context passages (questions must be answerable from these)
{context}

## Conversation so far
User: {question}
Assistant: {answer}

Generate exactly {n} follow-up questions this user would naturally ask next. \
Base each question only on facts explicitly present in the passages or the \
assistant's answer above — do not assume or invent additional details. \
If the assistant's answer noted that certain information was unavailable, \
focus your questions on what IS covered in the passages, not on the gaps. \
{seed_section}\
Output only a JSON array of {n} question strings.\
"""

_FOLLOWUP_SEED_SECTION = """\
## Suggested follow-up angles (each question should target a different angle)
{seeds}
"""

# ---------------------------------------------------------------------------
# Grounded fallback question generation
# Used when the candidate pool is exhausted after filtering, to avoid emitting
# the generic "Could you elaborate further?" placeholder.
# ---------------------------------------------------------------------------

_FALLBACK_QUESTION_SYSTEM = """\
You are generating medical follow-up questions. \
Every question must be completely and directly answerable using only \
the provided context passages — not from memory or general knowledge. \
Write clear, specific questions about concrete facts stated in the passages. \
Output only a JSON array of question strings, with no preamble or explanation.\
"""

_FALLBACK_BATCH_USER = """\
## Context passages
{context}

## Questions already asked (do NOT repeat or rephrase any of these)
{prior}

Write exactly {n} NEW questions about the medical information above, \
each asking about a DIFFERENT specific fact stated in the passages. \
Do not duplicate or rephrase any question listed above. \
Output only a JSON array of exactly {n} question strings.\
"""

_FALLBACK_SINGLE_USER = """\
## Context passages
{context}

Write one specific question about the medical information above \
whose answer is explicitly contained in the passages. \
Output only the question.\
"""


def _align_followup_grounding_confidences(
    questions: list[str],
    source_items: list[dict[str, Any]],
    fallback_indices: list[int],
    contexts: list[dict[str, Any]],
    validator: Generator,
) -> list[int | None]:
    conf_by_question = {
        item["question"]: item.get("grounding_confidence")
        for item in source_items
        if item.get("grounding_confidence") is not None
    }
    fallback_set = set(fallback_indices)
    confidences: list[int | None] = []
    for index, question in enumerate(questions):
        if index not in fallback_set and question in conf_by_question:
            confidences.append(conf_by_question[question])
            continue
        _, _, confidence = validate_followup_grounding(
            question,
            contexts,
            validator,
        )
        confidences.append(confidence)
    return confidences


def generate_followup_questions(
    question: str,
    answer: str,
    persona: MedicalPersona,
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    validator: Generator | None = None,
    n: int | None = None,
    verify_grounding: bool = True,
    oversample_factor: int = 2,
    followup_seeds: list[str] | None = None,
    mashqa: bool = False,
) -> tuple[list[str], list[int], list[int | None]]:
    """Generate follow-up questions seeded by persona goals and constrained to the context.

    The model is asked to generate ``raw_n = n * oversample_factor`` candidate
    questions in a single call. When ``verify_grounding`` is True, candidates
    are then filtered by a hallucinated-premise pattern check and a predictive
    LLM grounding check; the best ``n`` survivors are returned. Oversampling
    ensures that enough grounded candidates remain even after filtering, greatly
    reducing the chance of hitting the generic "Could you elaborate further?"
    padding fallback.

    Args:
        question: The turn-1 user question.
        answer: The turn-1 assistant answer.
        persona: The user persona (used to seed goals and literacy).
        contexts: Context passages (follow-ups must be answerable from these).
            These should be the same passages that will be used to generate the
            follow-up answers, so that question generation and answering are aligned.
        generator: LLM used to generate follow-up question candidates and fallbacks.
        validator: LLM used for grounding checks on follow-up questions. Defaults
            to ``generator`` when omitted.
        n: Target number of follow-up questions to return (default
            ``clamp(len(contexts) + FOLLOWUP_EXTRA_TURNS, FOLLOWUP_MIN_TURNS,
            FOLLOWUP_MAX_TURNS)``).
        verify_grounding: When True, run a predictive grounding check on each
            candidate and drop questions that cannot be answered from ``contexts``.
        oversample_factor: Multiplier applied to ``n`` to determine how many
            candidates to request from the model. Higher values reduce fallback
            risk at the cost of a slightly larger prompt. Capped so that
            ``raw_n`` never exceeds ``n + 8`` for MASH-QA or ``n + 5`` otherwise.
        followup_seeds: Optional article-derived angles to guide follow-up generation.
        mashqa: When True, use consumer-health prompts and higher oversampling.

    Returns:
        A tuple of ``(questions, fallback_indices, grounding_confidences)``
        where ``questions`` is a list of exactly ``n`` follow-up question strings,
        ``fallback_indices`` lists the 0-based positions within ``questions``
        that were filled via grounded fallback generation rather than the main
        candidate pool, and ``grounding_confidences`` lists the 1–5 grounding
        confidence score for each committed question (``None`` when unavailable).
    """
    if n is None:
        n = _target_followup_count(contexts)
    validator = validator or generator
    effective_oversample = (
        _MASHQA_FOLLOWUP_OVERSAMPLE_FACTOR if mashqa else oversample_factor
    )
    raw_cap = n + 8 if mashqa else n + 5
    raw_n = min(n * effective_oversample, raw_cap)
    goals_text = "; ".join(persona.goals) if persona.goals else "get a clear and accurate answer"
    if mashqa and persona.role in ("patient", "caregiver"):
        goals_text = _mashqa_primary_goal(persona)

    seed_section = ""
    if followup_seeds:
        seed_lines = "\n".join(f"- {seed}" for seed in followup_seeds[:8])
        seed_section = _FOLLOWUP_SEED_SECTION.format(seeds=seed_lines)

    system_prompt = _FOLLOWUP_MASHQA_SYSTEM if mashqa else _FOLLOWUP_SYSTEM
    prompt = _FOLLOWUP_USER_TEMPLATE.format(
        role=persona.role,
        medical_literacy=persona.medical_literacy,
        emotional_context=persona.emotional_context,
        goals=goals_text,
        context=_format_contexts_for_generation(contexts),
        question=question.strip(),
        answer=answer.strip()[:_FOLLOWUP_ANSWER_CONTEXT_CHARS],
        n=raw_n,
        seed_section=seed_section,
    )
    raw = generator.generate(prompt, system_prompt=system_prompt).strip()
    candidates = _parse_followup_list(raw, n=raw_n)

    if not verify_grounding:
        questions, fallback_indices = _pad_with_fallbacks(
            candidates,
            n,
            contexts,
            generator,
            validator=validator,
        )
        grounding_confidences = _align_followup_grounding_confidences(
            questions,
            [],
            fallback_indices,
            contexts,
            validator,
        )
        return questions, fallback_indices, grounding_confidences

    return _filter_grounded_questions(
        candidates,
        contexts,
        generator,
        validator=validator,
        n=n,
    )


def _filter_grounded_questions(
    candidates: list[str],
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    validator: Generator,
    n: int,
) -> tuple[list[str], list[int], list[int | None]]:
    """Drop candidates that reference passages by number or fail a grounding check.

    Each surviving question is verified to be answerable from ``contexts`` before
    being included in the final list. Any remaining slots after filtering are filled
    with context-grounded fallback questions rather than generic placeholders.

    Returns:
        A tuple of ``(questions, fallback_indices, grounding_confidences)`` —
        see ``_pad_with_fallbacks``.
    """
    grounded: list[dict[str, Any]] = []
    for q in candidates:
        if len(grounded) >= n:
            break  # stop early once we have enough
        if _HALLUCINATED_PREMISE_RE.search(q):
            logger.info("Follow-up dropped (numbered passage reference): %s", q[:80])
            continue
        answerable, reason, confidence = validate_followup_grounding(
            q,
            contexts,
            validator,
        )
        if answerable:
            grounded.append({"question": q, "grounding_confidence": confidence})
        else:
            logger.info(
                "Follow-up dropped (grounding check failed): %s | %s",
                q[:80],
                reason,
            )

    if len(grounded) < n:
        logger.warning(
            "Only %d/%d follow-up questions passed grounding checks; "
            "filling remaining %d slot(s) with grounded fallbacks.",
            len(grounded),
            n,
            n - len(grounded),
        )
    questions, fallback_indices = _pad_with_fallbacks(
        [item["question"] for item in grounded],
        n,
        contexts,
        generator,
        validator=validator,
    )
    grounding_confidences = _align_followup_grounding_confidences(
        questions,
        grounded,
        fallback_indices,
        contexts,
        validator,
    )
    return questions, fallback_indices, grounding_confidences


def _effective_followup_count(contexts: list[dict[str, Any]], max_n: int) -> int:
    """Return a reduced follow-up count for contexts that are too thin.

    Very short contexts cannot support multiple distinct, answerable follow-up
    questions. Reducing ``n`` avoids padding the conversation with unanswerable
    generic placeholders.

    Thresholds:
        < 300 chars  → 1 follow-up
        300–899 chars → 2 follow-ups
        ≥ 900 chars  → max_n (the clamped target from ``_target_followup_count``)
    """
    total_chars = sum(len(str(c.get("text", ""))) for c in contexts)
    if total_chars < _MIN_CONTEXT_CHARS_FOR_FOLLOWUPS:
        effective = 1
    elif total_chars < _MIN_CONTEXT_CHARS_FOR_FOLLOWUPS * 3:
        effective = min(2, max_n)
    else:
        effective = max_n
    if effective < max_n:
        logger.info(
            "Thin context (%d chars): reducing follow-up count from %d to %d.",
            total_chars,
            max_n,
            effective,
        )
    return effective


def _parse_followup_list(raw: str, *, n: int) -> list[str]:
    """Parse up to ``n`` follow-up questions from raw LLM output.

    Returns however many questions were successfully parsed (up to ``n``).
    Does NOT pad the result — callers are responsible for padding via
    ``_pad_with_fallbacks``. Returns an empty list only when the output is
    completely unparseable.
    """
    # Try extracting a JSON array anywhere in the response
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                questions: list[str] = []
                for entry in parsed:
                    if isinstance(entry, dict):
                        question = str(
                            entry.get("question", entry.get("text", ""))
                        ).strip()
                        if question:
                            questions.append(question)
                    elif isinstance(entry, str) and entry.strip():
                        questions.append(entry.strip())
                if questions:
                    return questions[:n]
        except json.JSONDecodeError:
            pass

    # Fallback: extract numbered or bulleted lines
    lines = [
        re.sub(r"^[\d\.\-\*\)]+\s*", "", line).strip()
        for line in raw.splitlines()
        if line.strip() and re.match(r"^[\d\.\-\*\)]", line.strip())
    ]
    if lines:
        return lines[:n]

    # Last resort: split by question marks
    segments = [s.strip() + "?" for s in raw.split("?") if s.strip()]
    if segments:
        return segments[:n]

    logger.warning("Could not parse follow-up questions from LLM output.")
    return []


def _pad_or_trim(questions: list[str], n: int) -> list[str]:
    if len(questions) >= n:
        return questions[:n]
    while len(questions) < n:
        questions.append(f"Could you elaborate further? (follow-up {len(questions) + 1})")
    return questions


_SAFE_FALLBACK = "What is the main finding or conclusion described in the provided information?"


def _generate_grounded_fallbacks_batch(
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    n: int,
    prior_questions: list[str],
) -> list[str]:
    """Generate ``n`` diverse fallback questions in a single LLM call.

    Passing ``prior_questions`` to the prompt prevents the model from repeating
    questions already committed to the conversation. Generating all needed
    fallbacks at once also exploits the model's natural within-array diversity
    (it self-avoids repetition across items in a JSON array), which is more
    reliable than post-hoc deduplication or successive single-item calls.

    Returns however many questions were successfully parsed (up to ``n``).
    Returns an empty list on failure so the caller can fall back gracefully.
    """
    context_text = _format_contexts_for_generation(contexts, max_chars=2000)
    prior_text = (
        "\n".join(f"- {q}" for q in prior_questions)
        if prior_questions
        else "(none)"
    )
    prompt = _FALLBACK_BATCH_USER.format(
        context=context_text,
        prior=prior_text,
        n=n,
    )
    try:
        raw = generator.generate(prompt, system_prompt=_FALLBACK_QUESTION_SYSTEM).strip()
        candidates = _parse_followup_list(raw, n=n)
        if candidates:
            logger.info(
                "Batch fallback: requested %d, parsed %d questions.", n, len(candidates)
            )
            return candidates
    except Exception:
        logger.warning("Batch fallback question generation failed.", exc_info=True)
    return []


def _generate_grounded_fallback(
    contexts: list[dict[str, Any]],
    generator: Generator,
) -> str:
    """Generate a single fallback question directly answerable from ``contexts``.

    Used when batch generation fails entirely. Returns a safe generic question
    if the model output cannot be parsed or is too short.
    """
    context_text = _format_contexts_for_generation(contexts, max_chars=2000)
    prompt = _FALLBACK_SINGLE_USER.format(context=context_text)
    try:
        result = generator.generate(prompt, system_prompt=_FALLBACK_QUESTION_SYSTEM).strip()
        lines = [line.strip() for line in result.splitlines() if line.strip()]
        if lines:
            candidate = lines[-1] if lines[-1].endswith("?") else lines[0]
            if len(candidate) > 15 and candidate.endswith("?"):
                return candidate
    except Exception:
        logger.warning("Single fallback question generation failed.", exc_info=True)
    return _SAFE_FALLBACK


def _pad_with_fallbacks(
    questions: list[str],
    n: int,
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    validator: Generator | None = None,
) -> tuple[list[str], list[int]]:
    """Pad ``questions`` to exactly ``n`` items using context-grounded fallbacks.

    All needed fallbacks are generated in a **single batch call** so the model
    can produce diverse questions covering different aspects of the context, with
    already-committed questions passed as negative examples to prevent repetition.

    Falls back to individual single-shot generation if batch parsing fails, and
    finally to a generic safe question if that also fails. When ``validator`` is
    provided, fallback questions are checked for grounding before being committed.

    Returns:
        A tuple of ``(questions, fallback_indices)`` where ``fallback_indices``
        lists the 0-based positions in ``questions`` that were filled via fallback
        generation (batch or single-shot) rather than the main candidate pool.
    """
    validator = validator or generator
    result = list(questions[:n])
    fallback_indices: list[int] = []
    needed = n - len(result)
    if needed <= 0:
        return result, fallback_indices

    logger.info("Generating %d grounded fallback question(s) via batch call.", needed)
    batch = _generate_grounded_fallbacks_batch(
        contexts, generator, n=needed, prior_questions=result
    )
    for q in batch[:needed]:
        if validator is not None:
            answerable, _, _ = validate_followup_grounding(q, contexts, validator)
            if not answerable:
                continue
        fallback_indices.append(len(result))
        result.append(q)

    # If batch generation produced fewer than needed, fill remaining slots
    # individually as a last resort.
    while len(result) < n:
        logger.warning(
            "Batch fallback short (%d/%d); falling back to single-shot generation.",
            len(result),
            n,
        )
        candidate = _generate_grounded_fallback(contexts, generator)
        if validator is not None:
            answerable, _, _ = validate_followup_grounding(
                candidate, contexts, validator
            )
            if not answerable and candidate != _SAFE_FALLBACK:
                candidate = _SAFE_FALLBACK
        fallback_indices.append(len(result))
        result.append(candidate)

    return result, fallback_indices


# ---------------------------------------------------------------------------
# Step 4: generate_followup_answer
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
    """Generate the assistant's answer to a follow-up question.

    No ideal_answer hint is used — the answer is grounded solely in the
    provided context passages. These should be the same passages used for
    follow-up question generation (full PubMed abstracts when available) so
    that questions and answers are grounded in the same text.

    Args:
        question: The follow-up question.
        contexts: Context passages used to ground the answer. Should match the
            passages used during follow-up question generation.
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
        context=_format_contexts(contexts, max_chars=_MAX_FOLLOWUP_CONTEXT_CHARS),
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
# Step 5: extract_followup_exact_answer
# ---------------------------------------------------------------------------

_EXTRACT_EXACT_ANSWER_SYSTEM = """\
You are a medical information extractor. Given a follow-up question and an assistant's \
response, extract the key factual answer(s) in BioASQ exact_answer format.

BioASQ exact_answer format rules:
- Yes/No question → return the string "yes" or "no"
- Factoid question (a single specific entity) → return a list containing one inner list, \
  e.g. [["answer"]] or [["primary name", "synonym"]] when a recognized synonym exists
- List question (multiple distinct entities) → return a list of inner lists, one per \
  entity, e.g. [["entity1"], ["entity2", "synonym2"]]
- Summary or open-ended question where no specific fact can be pinpointed → return null

Extraction rules:
1. Extract only facts explicitly stated in the assistant's response — never infer or invent.
2. Use the most specific, concise name for each answer entity.
3. Place medically recognized synonyms or abbreviations for the same entity together \
   in the same inner list.
4. Return null when the question is open-ended, the response is a narrative summary, \
   or no concrete fact is directly stated.

Respond with a JSON object and nothing else:
{"exact_answer": "yes"} or {"exact_answer": "no"} for yes/no questions
{"exact_answer": [["answer"]]} for a single-entity factoid question
{"exact_answer": [["entity1"], ["entity2"]]} for a list question
{"exact_answer": null} when no specific exact answer applies\
"""

_EXTRACT_EXACT_ANSWER_USER = """\
## Follow-up question
{question}

## Assistant's response
{agent_response}

Extract the exact answer(s) from the assistant's response in BioASQ format. \
Answer with a JSON object: {{"exact_answer": ...}}\
"""


def _parse_exact_answer_extraction(raw: str) -> Any:
    """Return the ``exact_answer`` value from a JSON extraction response.

    Accepts direct JSON or a JSON object embedded anywhere in the response.
    Returns ``None`` on parse failure so callers can treat it as "no answer".
    """
    raw_stripped = raw.strip()
    try:
        data = json.loads(raw_stripped)
        if isinstance(data, dict) and "exact_answer" in data:
            return data["exact_answer"]
    except (json.JSONDecodeError, AttributeError):
        pass
    match = re.search(r"\{.*\}", raw_stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict) and "exact_answer" in data:
                return data["exact_answer"]
        except (json.JSONDecodeError, AttributeError):
            pass
    return None


def extract_followup_exact_answer(
    question: str,
    agent_response: str,
    generator: Generator,
) -> Any:
    """Extract exact answers from a follow-up response in BioASQ ``exact_answer`` format.

    The generator reads the question and assistant response and returns the key
    factual answers as:
    - ``"yes"`` / ``"no"`` for yes/no questions
    - ``[["answer"]]`` or ``[["answer", "synonym"], ...]`` for factoid/list questions
    - ``None`` for open-ended / summary questions or when extraction fails

    Args:
        question: The follow-up user question.
        agent_response: The assistant's response to extract answers from.
        generator: LLM generator conforming to the ``Generator`` protocol.

    Returns:
        The extracted ``exact_answer`` value, or ``None`` when no specific exact
        answer applies or extraction fails.
    """
    prompt = _EXTRACT_EXACT_ANSWER_USER.format(
        question=question.strip(),
        agent_response=agent_response.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_EXTRACT_EXACT_ANSWER_SYSTEM).strip()
        return _parse_exact_answer_extraction(raw)
    except Exception:
        logger.warning("Exact answer extraction failed for follow-up.", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Orchestrator: build_conversation
# ---------------------------------------------------------------------------

def _followup_contexts_for_record(
    record: BioASQRecord,
    snippet_contexts: list[dict[str, Any]],
    *,
    abstract_cache: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch full PubMed abstracts for JSONL storage and follow-up generation."""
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
    validator: Generator | None = None,
    abstract_cache: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate a complete 4-turn conversation from a BioASQ record and persona.

    The returned dict is in the format expected by ``to_extractor_history`` in
    ``step1_prepare_conversations_and_personas.py``:

        {
            "conversation_id": str,
            "turns": [{"speaker": "user"|"agent", "text": str}, ...],
            "contexts": [...],  # full PubMed abstracts (one per PMID), not snippets
            "metadata": {...},
        }

    Args:
        record: A BioASQ-QA record with question body, snippets, and ideal answer.
        persona: The medical user persona to simulate.
        generator: LLM used to generate conversation queries and answers.
        validator: LLM used for validation and quality checks. Defaults to
            ``generator`` when omitted.

    Returns:
        A conversation dict ready to be serialised to the output JSONL.
    """
    validator = validator or generator
    snippet_contexts = record.to_contexts()
    stored_contexts, stored_context_source = _followup_contexts_for_record(
        record,
        snippet_contexts,
        abstract_cache=abstract_cache,
    )
    conversation_id = f"bioasq-{record.bioasq_id}"

    # Turn 1: rewrite and validate (grounded in BioASQ snippet passages)
    rewritten = rewrite_question(
        record.body, persona, snippet_contexts, record.ideal_answer, generator
    )
    drift_passed, drift_reason = validate_intent_drift(
        record.body, rewritten, snippet_contexts, validator
    )
    intent_drift_retried = False
    if not drift_passed:
        logger.info(
            "Intent drift flagged for bioasq_id=%s; retrying question rewrite once.",
            record.bioasq_id,
        )
        rewritten_retry = rewrite_question(
            record.body, persona, snippet_contexts, record.ideal_answer, generator
        )
        retry_passed, retry_reason = validate_intent_drift(
            record.body, rewritten_retry, snippet_contexts, validator
        )
        intent_drift_retried = True
        if retry_passed:
            rewritten = rewritten_retry
            drift_passed, drift_reason = retry_passed, retry_reason
        else:
            drift_reason = f"initial: {drift_reason}; retry: {retry_reason}"

    answer_1 = generate_answer(
        rewritten, persona, snippet_contexts, record.ideal_answer, generator
    )
    coverage_passed, coverage_reason, missing_groups, coverage_details = (
        validate_exact_answer_coverage(
            answer_1,
            record.exact_answer,
            ideal_answers=record.ideal_answers,
            question=record.body,
            generator=validator,
        )
    )

    # Turns 2+: follow-up questions and answers
    # Both question generation and answering use the same stored_contexts (full
    # PubMed abstracts when available) so that the context scope is identical for
    # both steps — eliminating the generation/answering mismatch.
    followup_contexts = stored_contexts
    followup_context_source = stored_context_source
    target_n = _target_followup_count(followup_contexts)
    effective_n = _effective_followup_count(followup_contexts, target_n)
    followup_questions, fallback_followup_indices, followup_grounding_confidences = (
        generate_followup_questions(
            rewritten,
            answer_1,
            persona,
            followup_contexts,
            generator,
            validator=validator,
            n=effective_n,
        )
    )
    # Follow-up user turns are numbered 2, 3, 4, … (turn 1 is the initial question).
    fallback_turn_ids = [idx + 2 for idx in fallback_followup_indices]

    prior_turns = [{"user": rewritten, "assistant": answer_1}]
    followup_answers: list[str] = []
    followup_exact_answers: list[Any] = []
    followup_answer_flags: list[dict[str, Any]] = []
    for turn_id, fq in enumerate(followup_questions, start=2):
        fa = generate_followup_answer(fq, followup_contexts, prior_turns, persona, generator)
        answered, answer_reason = validate_followup_answer(
            fq,
            fa,
            validator,
            conversation_history=_format_turn_history(prior_turns),
            contexts=followup_contexts,
        )
        answer_retried = False
        if not answered:
            logger.info(
                "Follow-up answer failed validation for turn %d; retrying once. Reason: %s",
                turn_id,
                answer_reason,
            )
            fa_retry = generate_followup_answer(
                fq, followup_contexts, prior_turns, persona, generator
            )
            answered_retry, answer_reason_retry = validate_followup_answer(
                fq,
                fa_retry,
                validator,
                conversation_history=_format_turn_history(prior_turns),
                contexts=followup_contexts,
            )
            answer_retried = True
            if answered_retry:
                fa = fa_retry
                answered, answer_reason = answered_retry, answer_reason_retry
            else:
                answer_reason = f"initial: {answer_reason}; retry: {answer_reason_retry}"

        # Extract exact answers from the (possibly retried) follow-up answer
        extracted_ea = extract_followup_exact_answer(fq, fa, generator)
        ea_validated = extracted_ea is None
        ea_validation_reason = "no exact answer to validate" if extracted_ea is None else ""
        ea_extraction_retried = False

        if extracted_ea is not None:
            ea_passed, ea_reason, _, _ = validate_exact_answer_coverage(
                fa, extracted_ea, question=fq, generator=validator
            )
            if not ea_passed:
                logger.info(
                    "Exact answer extraction failed validation for turn %d; retrying once."
                    " Reason: %s",
                    turn_id,
                    ea_reason,
                )
                ea_extraction_retried = True
                extracted_ea_retry = extract_followup_exact_answer(fq, fa, generator)
                if extracted_ea_retry is None:
                    extracted_ea = None
                    ea_validated = True
                    ea_validation_reason = "extraction returned null on retry"
                else:
                    ea_passed_retry, ea_reason_retry, _, _ = validate_exact_answer_coverage(
                        fa, extracted_ea_retry, question=fq, generator=validator
                    )
                    if ea_passed_retry:
                        extracted_ea = extracted_ea_retry
                        ea_validated = True
                        ea_validation_reason = ea_reason_retry
                    else:
                        extracted_ea = extracted_ea_retry
                        ea_validated = False
                        ea_validation_reason = (
                            f"initial: {ea_reason}; retry: {ea_reason_retry}"
                        )
            else:
                ea_validated = True
                ea_validation_reason = ea_reason

        followup_answers.append(fa)
        followup_exact_answers.append(extracted_ea)
        followup_answer_flags.append({
            "turn_id": turn_id,
            "query": fq,
            "grounding_confidence": followup_grounding_confidences[turn_id - 2],
            "response": fa,
            "flagged": not answered,
            "reason": answer_reason,
            "retried": answer_retried,
            "exact_answer": extracted_ea,
            "exact_answer_validated": ea_validated,
            "exact_answer_validation_reason": ea_validation_reason,
            "exact_answer_extraction_retried": ea_extraction_retried,
        })
        prior_turns.append({"user": fq, "assistant": fa})

    # Assemble turns list (alternating user/agent); each agent turn carries exact_answer.
    turns: list[dict[str, Any]] = [
        {"speaker": "user", "text": rewritten},
        {"speaker": "agent", "text": answer_1, "exact_answer": record.exact_answer},
    ]
    for fq, fa, ea in zip(followup_questions, followup_answers, followup_exact_answers):
        turns.append({"speaker": "user", "text": fq})
        turns.append({"speaker": "agent", "text": fa, "exact_answer": ea})

    answer_length_ratio_turns: list[dict[str, Any]] = []
    turn_1_ratio = compute_answer_length_vs_context_ratio(answer_1, snippet_contexts)
    answer_length_ratio_turns.append({"turn_id": 1, **turn_1_ratio})
    for turn_id, fa in enumerate(followup_answers, start=2):
        answer_length_ratio_turns.append({
            "turn_id": turn_id,
            **compute_answer_length_vs_context_ratio(fa, followup_contexts),
        })
    answer_length_ratios = [turn["ratio"] for turn in answer_length_ratio_turns]

    followup_grounding_confidence_turns = [
        {
            "turn_id": turn_id,
            "confidence": confidence,
        }
        for turn_id, confidence in enumerate(followup_grounding_confidences, start=2)
    ]

    user_queries = [(1, rewritten)] + [
        (turn_id, fq) for turn_id, fq in enumerate(followup_questions, start=2)
    ]
    duplicate_passed, duplicate_reason, duplicate_pairs = validate_duplicate_user_queries(
        user_queries,
        validator,
    )

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "contexts": stored_contexts,
        "metadata": {
            "context_source": stored_context_source,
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
                "retried": intent_drift_retried,
            },
            "exact_answer_coverage_flag": {
                "flagged": not coverage_passed,
                "reason": coverage_reason,
                "missing": missing_groups,
                **coverage_details,
            },
            "duplicate_user_query_flag": {
                "flagged": duplicate_passed,
                "reason": duplicate_reason,
                "pairs": duplicate_pairs,
            },
            "followup_context_source": followup_context_source,
            "followup_context_count": len(followup_contexts),
            "followup_target_n": target_n,
            "followup_effective_n": effective_n,
            "followup_grounding_confidence": {
                "turns": followup_grounding_confidence_turns,
                "mean_confidence": _mean_numeric(followup_grounding_confidences),
                "min_confidence": (
                    min(
                        confidence
                        for confidence in followup_grounding_confidences
                        if confidence is not None
                    )
                    if any(confidence is not None for confidence in followup_grounding_confidences)
                    else None
                ),
            },
            "answer_length_vs_context_ratio": {
                "turns": answer_length_ratio_turns,
                "mean_ratio": _mean_numeric(answer_length_ratios),
            },
            "followup_pmids": extract_pmids(
                record.snippets,
                documents=record.documents,
                contexts=snippet_contexts,
            ),
            "followup_unanswered_flag": {
                "flagged": any(flag["flagged"] for flag in followup_answer_flags),
                "flagged_count": sum(1 for flag in followup_answer_flags if flag["flagged"]),
                "turns": followup_answer_flags,
            },
            "followup_fallback_flag": {
                "count": len(fallback_turn_ids),
                "turn_ids": fallback_turn_ids,
            },
        },
    }


# ---------------------------------------------------------------------------
# MASH-QA orchestrator
# ---------------------------------------------------------------------------


def build_conversation_mashqa(
    record: MashQARecord,
    persona: MedicalPersona,
    generator: Generator,
    *,
    validator: Generator | None = None,
) -> dict[str, Any]:
    """Generate a complete multi-turn conversation from a MASH-QA record and persona.

    Mirrors :func:`build_conversation` for BioASQ but adapted for the MASH-QA
    source format:

    * The full WebMD article is used as the single context document for both
      turn-1 and follow-up generation — no PubMed abstract fetching is performed.
    * ``record.answer_text`` anchors question rewrite scope and turn-1 grounding.
    * Follow-up count is capped by article section density, not length alone.
    * Article-derived follow-up seeds guide question generation.
    * ``validate_exact_answer_coverage`` is skipped — MASH-QA has no structured
      exact-answer field on the source record.

    The returned dict has the same shape as :func:`build_conversation` and is
    immediately consumable by the step-1 evaluation pipeline.
    """
    validator = validator or generator
    contexts = record.to_contexts()
    conversation_id = f"mash-qa-{record.mashqa_id}"
    section_count = _count_article_sections(record.context)

    # Turn 1: consumer-health rewrite with drift recovery
    rewritten, drift_meta = rewrite_question_with_drift_recovery(
        record.question,
        persona,
        contexts,
        generator,
        validator,
        answer_span=record.answer_text,
        mashqa=True,
    )
    drift_passed = drift_meta["passed"]
    drift_reason = drift_meta["reason"]
    intent_drift_retried = drift_meta.get("retried", False)

    # Turn-1 answer with grounding check against the article answer span
    answer_1, turn1_grounding_meta = generate_answer_with_grounding_retry(
        rewritten,
        persona,
        contexts,
        record.answer_text,
        generator,
        validator,
        answer_span=record.answer_text,
    )

    # Follow-up seeds and count
    followup_seeds = extract_article_followup_seeds(
        record.context,
        record.question,
        generator,
        max_seeds=8,
    )
    target_n = _target_followup_count_for_article(
        len(record.context),
        section_count=section_count,
    )
    effective_n = _effective_followup_count(contexts, target_n)
    followup_questions, fallback_followup_indices, followup_grounding_confidences = (
        generate_followup_questions(
            rewritten,
            answer_1,
            persona,
            contexts,
            generator,
            validator=validator,
            n=effective_n,
            followup_seeds=followup_seeds,
            mashqa=True,
        )
    )
    fallback_turn_ids = [idx + 2 for idx in fallback_followup_indices]

    prior_turns = [{"user": rewritten, "assistant": answer_1}]
    followup_answers: list[str] = []
    followup_exact_answers: list[Any] = []
    followup_answer_flags: list[dict[str, Any]] = []
    for turn_id, fq in enumerate(followup_questions, start=2):
        fa = generate_followup_answer(fq, contexts, prior_turns, persona, generator)
        answered, answer_reason = validate_followup_answer(
            fq,
            fa,
            validator,
            conversation_history=_format_turn_history(prior_turns),
            contexts=contexts,
        )
        answer_retried = False
        if not answered:
            logger.info(
                "Follow-up answer failed validation for turn %d; retrying once. Reason: %s",
                turn_id,
                answer_reason,
            )
            fa_retry = generate_followup_answer(fq, contexts, prior_turns, persona, generator)
            answered_retry, answer_reason_retry = validate_followup_answer(
                fq,
                fa_retry,
                validator,
                conversation_history=_format_turn_history(prior_turns),
                contexts=contexts,
            )
            answer_retried = True
            if answered_retry:
                fa = fa_retry
                answered, answer_reason = answered_retry, answer_reason_retry
            else:
                answer_reason = f"initial: {answer_reason}; retry: {answer_reason_retry}"

        extracted_ea = extract_followup_exact_answer(fq, fa, generator)
        ea_validated = extracted_ea is None
        ea_validation_reason = "no exact answer to validate" if extracted_ea is None else ""
        ea_extraction_retried = False

        if extracted_ea is not None:
            ea_passed, ea_reason, _, _ = validate_exact_answer_coverage(
                fa, extracted_ea, question=fq, generator=validator
            )
            if not ea_passed:
                logger.info(
                    "Exact answer extraction failed validation for turn %d; retrying once."
                    " Reason: %s",
                    turn_id,
                    ea_reason,
                )
                ea_extraction_retried = True
                extracted_ea_retry = extract_followup_exact_answer(fq, fa, generator)
                if extracted_ea_retry is None:
                    extracted_ea = None
                    ea_validated = True
                    ea_validation_reason = "extraction returned null on retry"
                else:
                    ea_passed_retry, ea_reason_retry, _, _ = validate_exact_answer_coverage(
                        fa, extracted_ea_retry, question=fq, generator=validator
                    )
                    if ea_passed_retry:
                        extracted_ea = extracted_ea_retry
                        ea_validated = True
                        ea_validation_reason = ea_reason_retry
                    else:
                        extracted_ea = extracted_ea_retry
                        ea_validated = False
                        ea_validation_reason = (
                            f"initial: {ea_reason}; retry: {ea_reason_retry}"
                        )
            else:
                ea_validated = True
                ea_validation_reason = ea_reason

        followup_answers.append(fa)
        followup_exact_answers.append(extracted_ea)
        followup_answer_flags.append({
            "turn_id": turn_id,
            "query": fq,
            "grounding_confidence": followup_grounding_confidences[turn_id - 2],
            "response": fa,
            "flagged": not answered,
            "reason": answer_reason,
            "retried": answer_retried,
            "exact_answer": extracted_ea,
            "exact_answer_validated": ea_validated,
            "exact_answer_validation_reason": ea_validation_reason,
            "exact_answer_extraction_retried": ea_extraction_retried,
        })
        prior_turns.append({"user": fq, "assistant": fa})

    turns: list[dict[str, Any]] = [
        {"speaker": "user", "text": rewritten},
        {"speaker": "agent", "text": answer_1, "exact_answer": None},
    ]
    for fq, fa, ea in zip(followup_questions, followup_answers, followup_exact_answers):
        turns.append({"speaker": "user", "text": fq})
        turns.append({"speaker": "agent", "text": fa, "exact_answer": ea})

    answer_length_ratio_turns: list[dict[str, Any]] = []
    turn_1_ratio = compute_answer_length_vs_context_ratio(answer_1, contexts)
    answer_length_ratio_turns.append({"turn_id": 1, **turn_1_ratio})
    for turn_id, fa in enumerate(followup_answers, start=2):
        answer_length_ratio_turns.append({
            "turn_id": turn_id,
            **compute_answer_length_vs_context_ratio(fa, contexts),
        })
    answer_length_ratios = [turn["ratio"] for turn in answer_length_ratio_turns]

    followup_grounding_confidence_turns = [
        {"turn_id": turn_id, "confidence": confidence}
        for turn_id, confidence in enumerate(followup_grounding_confidences, start=2)
    ]

    user_queries = [(1, rewritten)] + [
        (turn_id, fq) for turn_id, fq in enumerate(followup_questions, start=2)
    ]
    duplicate_passed, duplicate_reason, duplicate_pairs = validate_duplicate_user_queries(
        user_queries, validator
    )

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "contexts": contexts,
        "metadata": {
            "context_source": "webmd_article",
            "source": {
                "mashqa_id": record.mashqa_id,
                "original_question": record.question,
                "answer_text": record.answer_text,
                "article_url": record.article_url,
            },
            "persona": persona.to_dict(),
            "intent_drift_flag": {
                "flagged": not drift_passed,
                "reason": drift_reason,
                "retried": intent_drift_retried,
                "fallback_light_framing": drift_meta.get("fallback_light_framing", False),
                "attempts": drift_meta.get("attempts", 1),
            },
            "turn1_grounding_flag": {
                "flagged": not turn1_grounding_meta.get("grounded", True),
                "reason": turn1_grounding_meta.get("reason", ""),
                "retried": turn1_grounding_meta.get("retried", False),
                "attempts": turn1_grounding_meta.get("attempts", 1),
            },
            "article_section_count": section_count,
            "followup_seeds": followup_seeds,
            "exact_answer_coverage_flag": {
                "flagged": False,
                "reason": "skipped — no structured exact answer in MASH-QA source",
                "missing": [],
            },
            "duplicate_user_query_flag": {
                "flagged": duplicate_passed,
                "reason": duplicate_reason,
                "pairs": duplicate_pairs,
            },
            "followup_context_source": "webmd_article",
            "followup_context_count": len(contexts),
            "followup_target_n": target_n,
            "followup_effective_n": effective_n,
            "followup_grounding_confidence": {
                "turns": followup_grounding_confidence_turns,
                "mean_confidence": _mean_numeric(followup_grounding_confidences),
                "min_confidence": (
                    min(
                        c for c in followup_grounding_confidences if c is not None
                    )
                    if any(c is not None for c in followup_grounding_confidences)
                    else None
                ),
            },
            "answer_length_vs_context_ratio": {
                "turns": answer_length_ratio_turns,
                "mean_ratio": _mean_numeric(answer_length_ratios),
            },
            "followup_unanswered_flag": {
                "flagged": any(flag["flagged"] for flag in followup_answer_flags),
                "flagged_count": sum(
                    1 for flag in followup_answer_flags if flag["flagged"]
                ),
                "turns": followup_answer_flags,
            },
            "followup_fallback_flag": {
                "count": len(fallback_turn_ids),
                "turn_ids": fallback_turn_ids,
                "ratio": (
                    round(len(fallback_turn_ids) / effective_n, 4)
                    if effective_n
                    else None
                ),
            },
        },
    }


def mashqa_conversation_quality_ok(
    conversation: dict[str, Any],
    *,
    max_fallback_ratio: float = _MASHQA_MAX_FALLBACK_RATIO,
) -> bool:
    """Return False when a MASH-QA conversation has too many fallback follow-ups."""
    metadata = conversation.get("metadata", {})
    effective_n = int(metadata.get("followup_effective_n", 0) or 0)
    if effective_n <= 0:
        return True
    fallback_meta = metadata.get("followup_fallback_flag", {})
    fallback_count = int(fallback_meta.get("count", 0) or 0)
    ratio = fallback_count / effective_n
    return ratio <= max_fallback_ratio


def preview_dialogue_turn_count(
    record: BioASQRecord | MashQARecord,
    *,
    abstract_cache: dict[str, dict[str, str]] | None = None,
) -> int:
    """Return expected dialogue-turn count (1 + follow-ups) without generating.

    A dialogue turn is one user–agent pair. Turn 1 is the initial Q&A; each
    follow-up adds one more. The count matches what ``build_conversation`` /
    ``build_conversation_mashqa`` would set via ``followup_effective_n``.

    For BioASQ this may fetch PubMed abstracts (populating *abstract_cache*
    when provided) so the preview matches the contexts used at generation time.
    """
    if isinstance(record, MashQARecord):
        contexts = record.to_contexts()
        section_count = _count_article_sections(record.context)
        target_n = _target_followup_count_for_article(
            len(record.context),
            section_count=section_count,
        )
        effective_n = _effective_followup_count(contexts, target_n)
        return 1 + effective_n

    snippet_contexts = record.to_contexts()
    followup_contexts, _ = _followup_contexts_for_record(
        record,
        snippet_contexts,
        abstract_cache=abstract_cache,
    )
    target_n = _target_followup_count(followup_contexts)
    effective_n = _effective_followup_count(followup_contexts, target_n)
    return 1 + effective_n
