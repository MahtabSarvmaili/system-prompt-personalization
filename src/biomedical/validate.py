"""Validation helpers for persona-rewritten BioASQ conversations.

Includes:
- Persona question-fit validation (LLM-based, soft flag).
- Intent drift validation for persona-rewritten questions (LLM-based, soft flag).
- Duplicate user-query validation across conversation turns (LLM-based, soft flag).
- Exact answer coverage validation for the first agent response (deterministic, with LLM judge fallback).
- Follow-up answer validation to flag unanswered user queries (LLM-based, soft flag).
- Follow-up grounding validation with answerability and 1–5 confidence scoring.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_YES_NO_TERMS = frozenset({"yes", "no"})


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


_SYSTEM_PROMPT = """\
You are a medical question equivalence checker. \
Your job is to determine whether a rewritten question preserves the medical intent \
of an original question and can be answered using the same context passages.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of what intent was lost>"}
"""

_USER_TEMPLATE = """\
## Original question
{original}

## Rewritten question
{rewritten}

## Available context passages
{context_summary}

## Task
Does the rewritten question:
1. Ask about the same underlying medical concept or fact as the original?
2. Remain answerable using only the context passages provided?

The rewritten message may include brief persona or situational background before the \
core medical question. That framing does not count as intent drift as long as the \
underlying medical question is unchanged.

Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""

_MAX_CONTEXT_CHARS = 1500


def _summarise_contexts(
    contexts: list[dict[str, Any]],
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
    snippet_len: int = 300,
) -> str:
    """Return a truncated plaintext summary of the context passages.

    Args:
        contexts: List of context passage dicts with at least a ``"text"`` key.
        max_chars: Total character budget across all passages.
        snippet_len: Maximum characters to show from each individual passage.
            Increase this when the caller needs more of each passage to make a
            reliable judgment (e.g. the grounding check vs. the intent-drift check).
    """
    parts: list[str] = []
    total = 0
    for i, ctx in enumerate(contexts, start=1):
        text = str(ctx.get("text", "")).strip()
        if not text:
            continue
        snippet = text[:snippet_len]
        entry = f"[{i}] {snippet}{'...' if len(text) > snippet_len else ''}"
        total += len(entry)
        if total > max_chars and parts:
            break
        parts.append(entry)
    return "\n\n".join(parts) if parts else "(no context passages)"


def _parse_response(raw: str) -> tuple[bool, str]:
    """Extract (passes, reason) from the LLM response.

    Attempts JSON parsing first, then falls back to keyword detection.
    """
    # Try direct JSON parse
    raw_stripped = raw.strip()
    try:
        data = json.loads(raw_stripped)
        passes = bool(data.get("passes", True))
        reason = str(data.get("reason", "")).strip()
        return passes, reason
    except (json.JSONDecodeError, AttributeError):
        pass

    # Try to find a JSON object anywhere in the response
    match = re.search(r"\{[^{}]+\}", raw_stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            passes = bool(data.get("passes", True))
            reason = str(data.get("reason", "")).strip()
            return passes, reason
        except (json.JSONDecodeError, AttributeError):
            pass

    # Keyword fallback
    lower = raw_stripped.lower()
    if '"passes": false' in lower or "'passes': false" in lower or "passes: false" in lower:
        return False, raw_stripped[:200]
    return True, raw_stripped[:200]


def validate_intent_drift(
    original: str,
    rewritten: str,
    contexts: list[dict[str, Any]],
    generator: Generator,
) -> tuple[bool, str]:
    """Check whether the rewritten question preserves the medical intent of the original.

    This is a *soft* validation: the result is stored as a flag in the
    conversation metadata but does not cause the item to be discarded.

    Args:
        original: The source BioASQ question body.
        rewritten: The persona-rewritten version of the question.
        contexts: Context passages (dicts with at least a ``"text"`` key).
        generator: LLM generator conforming to the ``Generator`` protocol.

    Returns:
        A tuple ``(passed, reason)`` where ``passed`` is ``True`` if no
        significant intent drift was detected and ``reason`` is a short
        explanation from the LLM.
    """
    context_summary = _summarise_contexts(contexts)
    prompt = _USER_TEMPLATE.format(
        original=original.strip(),
        rewritten=rewritten.strip(),
        context_summary=context_summary,
    )
    try:
        raw = generator.generate(prompt, system_prompt=_SYSTEM_PROMPT)
        passed, reason = _parse_response(raw)
    except Exception:
        logger.warning(
            "Intent drift validation failed (LLM error); assuming no drift.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error"

    if not passed:
        logger.info(
            "Intent drift flagged.\n  Original:  %s\n  Rewritten: %s\n  Reason:    %s",
            original[:120],
            rewritten[:120],
            reason,
        )
    return passed, reason


_DUPLICATE_QUERY_SYSTEM = """\
You are a medical conversation quality checker. \
Determine whether any user queries in a multi-turn conversation are \
functionally identical — meaning they ask for the same information, \
would elicit substantively the same answer, or are mere rephrasings \
of each other.

Minor wording differences or added persona context do NOT make queries distinct \
if the underlying information need is the same.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<summary>", "duplicates": [{"turn_ids": [1, 3], "reason": "<why these are functionally identical>"}]}
"""

_DUPLICATE_QUERY_USER = """\
## User queries (by turn number)
{queries}

Are any of these queries functionally identical to another? \
Answer with a JSON object: {{"passes": true/false, "reason": "...", "duplicates": [...]}}\
"""


def _format_numbered_queries(queries: list[tuple[int, str]]) -> str:
    lines: list[str] = []
    for turn_id, text in queries:
        lines.append(f"Turn {turn_id}: {text.strip()}")
    return "\n\n".join(lines)


def _parse_duplicate_queries_response(
    raw: str,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Extract (passes, reason, duplicate_pairs) from the LLM response."""
    raw_stripped = raw.strip()
    candidates = [raw_stripped]
    match = re.search(r"\{.*\}", raw_stripped, re.DOTALL)
    if match:
        candidates.append(match.group())

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, AttributeError):
            continue
        if not isinstance(data, dict):
            continue

        passes = bool(data.get("passes", True))
        reason = str(data.get("reason", "")).strip()
        duplicates: list[dict[str, Any]] = []
        raw_dups = data.get("duplicates", [])
        if isinstance(raw_dups, list):
            for item in raw_dups:
                if not isinstance(item, dict):
                    continue
                turn_ids = item.get("turn_ids", [])
                if not isinstance(turn_ids, list) or len(turn_ids) < 2:
                    continue
                try:
                    normalised_ids = [int(turn_id) for turn_id in turn_ids]
                except (TypeError, ValueError):
                    continue
                duplicates.append({
                    "turn_ids": normalised_ids,
                    "reason": str(item.get("reason", "")).strip(),
                })
        if not passes and not duplicates:
            passes = False
        return passes, reason, duplicates

    lower = raw_stripped.lower()
    if '"passes": false' in lower or "'passes': false" in lower or "passes: false" in lower:
        return False, raw_stripped[:200], []
    return True, raw_stripped[:200], []


def validate_duplicate_user_queries(
    queries: list[tuple[int, str]],
    generator: Generator,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Check whether any user queries in a conversation are functionally identical.

    This is a *soft* validation: the result is stored as a flag in the
    conversation metadata but does not cause the item to be discarded.

    Args:
        queries: ``(turn_id, query_text)`` pairs for each user turn, in order.
        generator: LLM generator conforming to the ``Generator`` protocol.

    Returns:
        A tuple ``(passed, reason, duplicate_pairs)`` where ``passed`` is
        ``True`` when functional duplicates were found, ``reason`` is a
        short summary, and ``duplicate_pairs`` lists any flagged turn pairs.
    """
    if len(queries) < 2:
        return True, "only one user query", []

    prompt = _DUPLICATE_QUERY_USER.format(
        queries=_format_numbered_queries(queries),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_DUPLICATE_QUERY_SYSTEM)
        passed, reason, duplicates = _parse_duplicate_queries_response(raw)
    except Exception:
        logger.warning(
            "Duplicate user-query validation failed (LLM error); assuming no duplicates.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error", []

    if passed:
        logger.info(
            "Duplicate user queries flagged.\n  Pairs: %s\n  Reason: %s",
            duplicates,
            reason,
        )
    return passed, reason, duplicates


def flatten_exact_answer(exact_answer: Any) -> list[list[str]]:
    """Normalise a BioASQ ``exact_answer`` into groups of acceptable strings.

    Each inner list is an OR-group: at least one alternative must appear in
    the agent response. All groups must be satisfied (AND across groups).

    Examples:
        "no"                         -> [["no"]]
        [["XIa"]]                      -> [["XIa"]]
        [["casirivimab"], ["imdevimab"]] -> [["casirivimab"], ["imdevimab"]]
        [["BCMA", "B-cell maturation antigen"]] -> one OR-group with two alts
    """
    if exact_answer is None:
        return []
    if isinstance(exact_answer, str):
        value = exact_answer.strip()
        return [[value]] if value else []
    if isinstance(exact_answer, list):
        groups: list[list[str]] = []
        for item in exact_answer:
            if isinstance(item, list):
                alternatives = [str(alt).strip() for alt in item if str(alt).strip()]
                if alternatives:
                    groups.append(alternatives)
            else:
                value = str(item).strip()
                if value:
                    groups.append([value])
        return groups
    value = str(exact_answer).strip()
    return [[value]] if value else []


def _response_contains_term(response: str, term: str) -> bool:
    """Return whether ``term`` appears in ``response``.

    Uses word boundaries for yes/no answers to avoid false positives such as
    matching ``no`` inside ``non-coding``.
    """
    term_lower = term.lower()
    response_lower = response.lower()
    if term_lower in _YES_NO_TERMS:
        return bool(re.search(rf"\b{re.escape(term_lower)}\b", response_lower))
    return term_lower in response_lower


def _format_exact_answer_groups(groups: list[list[str]]) -> str:
    lines: list[str] = []
    for i, group in enumerate(groups, start=1):
        if len(group) == 1:
            lines.append(f"{i}. {group[0]}")
        else:
            lines.append(f"{i}. {' OR '.join(group)}")
    return "\n".join(lines)


def _format_ideal_answers(ideal_answers: list[str]) -> str:
    if not ideal_answers:
        return "(none provided)"
    return "\n".join(f"- {answer}" for answer in ideal_answers)


_EXACT_COVERAGE_JUDGE_SYSTEM = """\
You are a medical answer evaluator for BioASQ-style questions. \
Determine whether an assistant response conveys all required exact answers, \
even when phrased differently from the reference strings.

Accept paraphrases, synonyms, and clinically equivalent wording when the same \
medical fact is clearly stated. Reject responses that omit a required fact, \
contradict it, or are too vague to confirm it.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of what is missing or wrong>"}
"""

_EXACT_COVERAGE_JUDGE_USER = """\
## Question
{question}

## Required exact answers
Each numbered item must be satisfied. Items with OR list acceptable alternatives.

{exact_answers}

## Expert ideal answers (reference context only)
{ideal_answers}

## Assistant response to evaluate
{agent_response}

Does the assistant response correctly convey ALL required exact answers, \
allowing reasonable paraphrase? \
Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""


def _judge_exact_answer_coverage_llm(
    agent_response: str,
    exact_answer_groups: list[list[str]],
    ideal_answers: list[str],
    question: str,
    generator: Generator,
) -> tuple[bool, str]:
    prompt = _EXACT_COVERAGE_JUDGE_USER.format(
        question=question.strip() or "(not provided)",
        exact_answers=_format_exact_answer_groups(exact_answer_groups),
        ideal_answers=_format_ideal_answers(ideal_answers),
        agent_response=agent_response.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_EXACT_COVERAGE_JUDGE_SYSTEM)
        return _parse_response(raw)
    except Exception:
        logger.warning(
            "Exact answer LLM judge failed; keeping substring mismatch result.",
            exc_info=True,
        )
        return False, "LLM judge skipped due to error"


def validate_exact_answer_coverage(
    agent_response: str,
    exact_answer: Any,
    *,
    ideal_answers: list[str] | None = None,
    question: str = "",
    generator: Generator | None = None,
) -> tuple[bool, str, list[list[str]], dict[str, Any]]:
    """Check whether the first agent response covers all BioASQ exact answers.

    Uses deterministic substring matching first. When matches fail and a
    ``generator`` is available, an LLM judge uses ``ideal_answers`` as
    reference context to accept clinically equivalent paraphrases.

    This is a *soft* validation: callers store the result as metadata but do
    not discard or regenerate the item automatically.

    Args:
        agent_response: The turn-1 assistant response text.
        exact_answer: BioASQ ``exact_answer`` value (string, list, or nested list).
        ideal_answers: BioASQ expert ideal answers used by the LLM judge.
        question: Source question text, included in the LLM judge prompt.
        generator: Optional LLM used when substring matching fails.

    Returns:
        A tuple ``(passed, reason, missing_groups, details)`` where
        ``missing_groups`` lists OR-groups with no substring match and
        ``details`` contains match/judge metadata.
    """
    groups = flatten_exact_answer(exact_answer)
    details: dict[str, Any] = {
        "match_method": "none",
        "llm_judge_used": False,
        "llm_judge_passed": None,
        "llm_judge_reason": "",
    }
    if not groups:
        details["match_method"] = "none"
        return True, "no exact answers to validate", [], details

    missing_groups: list[list[str]] = []
    for group in groups:
        if not any(_response_contains_term(agent_response, alt) for alt in group):
            missing_groups.append(group)

    if not missing_groups:
        details["match_method"] = "substring"
        return True, "all exact answers present", [], details

    missing_desc = "; ".join(" or ".join(group) for group in missing_groups)
    if generator is None:
        details["match_method"] = "substring"
        reason = f"missing exact answers: {missing_desc}"
        logger.info(
            "Exact answer coverage flagged (substring only).\n  Missing: %s\n  Response: %s",
            missing_desc,
            agent_response[:200],
        )
        return False, reason, missing_groups, details

    judge_passed, judge_reason = _judge_exact_answer_coverage_llm(
        agent_response,
        groups,
        ideal_answers or [],
        question,
        generator,
    )
    details["llm_judge_used"] = True
    details["llm_judge_passed"] = judge_passed
    details["llm_judge_reason"] = judge_reason

    if judge_passed:
        details["match_method"] = "llm_judge"
        reason = f"LLM judge accepted rephrased answer: {judge_reason}"
        logger.info(
            "Exact answer coverage accepted by LLM judge after substring miss.\n  Reason: %s",
            judge_reason,
        )
        return True, reason, missing_groups, details

    details["match_method"] = "substring"
    reason = (
        f"missing exact answers: {missing_desc}; "
        f"LLM judge rejected rephrased answer: {judge_reason}"
    )
    logger.info(
        "Exact answer coverage flagged.\n  Missing: %s\n  LLM judge: %s\n  Response: %s",
        missing_desc,
        judge_reason,
        agent_response[:200],
    )
    return False, reason, missing_groups, details


_PERSONA_FIT_SYSTEM = """\
You are a medical conversation realism checker. \
Decide whether a described user persona would naturally ask the given medical question.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of the mismatch>"}
"""

_PERSONA_FIT_MASHQA_SYSTEM = """\
You are a medical conversation realism checker for consumer health (WebMD-style) questions. \
Decide whether the described user persona would naturally ask this question while \
browsing a general health website — not while conducting clinical research or \
reviewing medical literature.

Reject personas whose role is primarily clinical or research-oriented (e.g. specialist, \
researcher) when the question is written in everyday consumer language about personal \
health, symptoms, or appointments.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of the mismatch>"}
"""

_PERSONA_FIT_USER = """\
## User persona
- Role: {role}
- Medical literacy: {medical_literacy}
- Emotional context: {emotional_context}
- Information goal: {information_goal}
- Goals: {goals}

## Medical question
{question}

Would this persona realistically ask this question given their role, background, and goals? \
Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""


def validate_persona_question_fit(
    persona: Any,
    question: str,
    generator: Generator,
    *,
    dataset: str = "bioasq",
) -> tuple[bool, str]:
    """Check whether a persona would naturally ask the given medical question.

    This is a *soft* validation used during persona generation to trigger
    regeneration when the persona does not fit the question context.

    Args:
        persona: A ``MedicalPersona`` instance (or any object with the expected fields).
        question: The source question body.
        generator: LLM generator conforming to the ``Generator`` protocol.
        dataset: When ``"mashqa"``, applies stricter consumer-health fit criteria.

    Returns:
        A tuple ``(passed, reason)``.
    """
    goals_text = "; ".join(getattr(persona, "goals", []) or [])
    prompt = _PERSONA_FIT_USER.format(
        role=getattr(persona, "role", ""),
        medical_literacy=getattr(persona, "medical_literacy", ""),
        emotional_context=getattr(persona, "emotional_context", ""),
        information_goal=getattr(persona, "information_goal", ""),
        goals=goals_text or "(none)",
        question=question.strip(),
    )
    system_prompt = (
        _PERSONA_FIT_MASHQA_SYSTEM if dataset == "mashqa" else _PERSONA_FIT_SYSTEM
    )
    try:
        raw = generator.generate(prompt, system_prompt=system_prompt)
        passed, reason = _parse_response(raw)
    except Exception:
        logger.warning(
            "Persona question-fit validation failed (LLM error); assuming fit.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error"

    if not passed:
        logger.info(
            "Persona question-fit flagged.\n  Persona: %s\n  Question: %s\n  Reason:  %s",
            getattr(persona, "slug", persona),
            question[:120],
            reason,
        )
    return passed, reason


_FOLLOWUP_ANSWER_JUDGE_SYSTEM = """\
You are a medical conversation evaluator. \
Decide whether an assistant response substantively answers a user's follow-up question \
using only information grounded in the provided context passages and prior conversation.

Mark as NOT answered (passes: false) when the assistant:
- Says it lacks information, cannot answer, or the context is insufficient
- Deflects without addressing the question
- Gives only vague filler with no medical content relevant to the question
- Repeats that it already answered without adding new information
- States specific medical facts, statistics, dosages, or clinical findings as established \
  fact that are absent from the context passages and prior conversation (hallucination)
- Makes confident factual claims that directly contradict what the context passages say

Mark as answered (passes: true) when the assistant provides a direct, useful \
response that addresses the user's question with facts supported by the context passages \
or the established conversation, even if brief or partially hedged.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation of why the question was left unanswered or answer was hallucinated>"}
"""

_FOLLOWUP_ANSWER_JUDGE_USER = """\
## Context passages
{context_passages}

## Conversation so far
{conversation_history}

## Follow-up question
{question}

## Assistant response
{agent_response}

Did the assistant substantively answer the follow-up question using only information \
grounded in the context passages or prior conversation? \
Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""

_MAX_JUDGE_CONTEXT_CHARS = 24000


def validate_followup_answer(
    question: str,
    agent_response: str,
    generator: Generator,
    *,
    conversation_history: str = "",
    contexts: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Check whether a follow-up assistant response answers the user's question.

    This is a *soft* validation: callers store the result as metadata but do
    not discard or regenerate the item automatically.

    Args:
        question: The follow-up user question.
        agent_response: The assistant's response to that question.
        generator: LLM generator conforming to the ``Generator`` protocol.
        conversation_history: Prior user/assistant turns for conversational context.
        contexts: Context passages used to generate the answer. When provided,
            the judge uses them to detect hallucinated facts not present in the
            source material.

    Returns:
        A tuple ``(answered, reason)`` where ``answered`` is ``True`` when the
        follow-up was substantively answered without hallucination.
    """
    # Use full passages (same budget as answer generation) so the judge can verify
    # facts that appear after abstract headers/introductions.
    context_text = (
        _format_contexts_for_grounding(contexts, max_chars=_MAX_JUDGE_CONTEXT_CHARS)
        if contexts
        else "(not provided)"
    )
    prompt = _FOLLOWUP_ANSWER_JUDGE_USER.format(
        context_passages=context_text,
        conversation_history=conversation_history.strip() or "(start of conversation)",
        question=question.strip(),
        agent_response=agent_response.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_FOLLOWUP_ANSWER_JUDGE_SYSTEM)
        passed, reason = _parse_response(raw)
    except Exception:
        logger.warning(
            "Follow-up answer validation failed (LLM error); assuming answered.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error"

    if not passed:
        logger.info(
            "Follow-up left unanswered or hallucinated.\n  Question:  %s\n  Response:  %s\n  Reason:    %s",
            question[:120],
            agent_response[:200],
            reason,
        )
    return passed, reason


# ---------------------------------------------------------------------------
# Follow-up grounding check (predictive — run before generating the answer)
# ---------------------------------------------------------------------------

_FOLLOWUP_GROUNDING_SYSTEM = """\
You are a medical question answerability checker. \
Decide whether a follow-up question can be answered using only the provided \
context passages.

A question IS answerable when the passages contain enough explicit information \
to give a meaningful, specific response.

A question is NOT answerable when it:
- Asks about a topic not covered anywhere in the passages
- Contains a factual premise that is not stated in the passages
- References a specific passage or abstract by number (e.g. "Abstract 2") \
  rather than asking about the content itself
- Requires external knowledge or data not present in the passages

Respond with a JSON object and nothing else:
{"answerable": true, "confidence": 4, "reason": "<brief explanation>"}
or
{"answerable": false, "confidence": 2, "reason": "<brief explanation of what is missing>"}

Include "confidence" as an integer from 1 (very uncertain the passages support \
an answer) to 5 (passages explicitly and fully support an answer).
"""

_FOLLOWUP_GROUNDING_USER = """\
## Available context passages
{context_summary}

## Follow-up question
{question}

Can this follow-up question be answered from the context passages above? \
Answer with a JSON object: {{"answerable": true/false, "confidence": 1-5, "reason": "..."}}\
"""

# Match generate._MAX_FOLLOWUP_CONTEXT_CHARS so the grounding check sees the same
# passage budget as follow-up question generation.
_MAX_GROUNDING_CONTEXT_CHARS = 24000


def _format_contexts_for_grounding(
    contexts: list[dict[str, Any]],
    *,
    max_chars: int = _MAX_GROUNDING_CONTEXT_CHARS,
) -> str:
    """Format contexts for grounding checks using the same budget as generation."""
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
    return "\n\n---\n\n".join(parts) if parts else "(no context passages)"


def _clamp_grounding_confidence(value: Any) -> int | None:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    return max(1, min(5, score))


def _parse_grounding_response(raw: str) -> tuple[bool, str, int | None]:
    """Extract (answerable, reason, confidence) from a grounding-check LLM response."""
    raw_stripped = raw.strip()
    try:
        data = json.loads(raw_stripped)
        if isinstance(data, dict):
            return (
                bool(data.get("answerable", True)),
                str(data.get("reason", "")).strip(),
                _clamp_grounding_confidence(data.get("confidence")),
            )
    except (json.JSONDecodeError, AttributeError):
        pass

    match = re.search(r"\{[^{}]+\}", raw_stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return (
                    bool(data.get("answerable", True)),
                    str(data.get("reason", "")).strip(),
                    _clamp_grounding_confidence(data.get("confidence")),
                )
        except (json.JSONDecodeError, AttributeError):
            pass

    lower = raw_stripped.lower()
    if '"answerable": false' in lower or "answerable: false" in lower:
        return False, raw_stripped[:200], 1
    return True, raw_stripped[:200], None


def validate_followup_grounding(
    question: str,
    contexts: list[dict[str, Any]],
    generator: Generator,
) -> tuple[bool, str, int | None]:
    """Check whether a follow-up question is answerable from the provided contexts.

    This is a *predictive* check run before generating the assistant response.
    Use it to filter out questions that reach beyond the available context before
    committing them to the conversation.

    Args:
        question: A candidate follow-up question.
        contexts: The context passages that will be available to answer the question.
        generator: LLM generator conforming to the ``Generator`` protocol.

    Returns:
        A tuple ``(answerable, reason, confidence)`` where ``answerable`` is
        ``True`` when the question can be answered from the provided contexts,
        ``reason`` is a short explanation, and ``confidence`` is a 1–5 score
        (or ``None`` when the model did not return a valid score).
    """
    context_summary = _format_contexts_for_grounding(contexts)
    prompt = _FOLLOWUP_GROUNDING_USER.format(
        context_summary=context_summary,
        question=question.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_FOLLOWUP_GROUNDING_SYSTEM)
        return _parse_grounding_response(raw)
    except Exception:
        logger.warning(
            "Follow-up grounding check failed (LLM error); assuming answerable.",
            exc_info=True,
        )
        return True, "grounding check skipped due to LLM error", None


# ---------------------------------------------------------------------------
# MASH-QA: turn-1 answer grounding and follow-up seed extraction
# ---------------------------------------------------------------------------

_TURN1_GROUNDING_SYSTEM = """\
You are a medical answer grounding checker for consumer health articles. \
Decide whether an assistant response is supported by the provided article passages \
and reference answer span.

Mark as NOT grounded (passes: false) when the response:
- States specific medical facts, statistics, dosages, or recommendations not \
  present in the passages or reference span
- Contradicts the passages or reference span
- Goes far beyond what the passages support

Mark as grounded (passes: true) when the response addresses the question using \
facts from the passages or reference span, including reasonable paraphrase.

Respond with a JSON object and nothing else:
{"passes": true, "reason": "<brief explanation>"}
or
{"passes": false, "reason": "<brief explanation>"}
"""

_TURN1_GROUNDING_USER = """\
## Article passages
{context}

## Reference answer span from the article
{answer_span}

## User question
{question}

## Assistant response
{agent_response}

Is the assistant response grounded in the article passages and reference span? \
Answer with a JSON object: {{"passes": true/false, "reason": "..."}}\
"""

_FOLLOWUP_SEED_SYSTEM = """\
You are analyzing a consumer health article. Extract distinct follow-up question \
angles a lay reader might ask after reading the article — each angle must be \
answerable from text explicitly present in the article.

Focus on: causes, symptoms, treatments, lifestyle changes, when to see a doctor, \
risks, and comparisons mentioned in the article. Use plain consumer language.

Respond with a JSON object and nothing else:
{"seeds": ["angle 1", "angle 2", ...]}
"""

_FOLLOWUP_SEED_USER = """\
## Article
{article_excerpt}

## Initial question already asked
{question}

Extract up to {max_seeds} distinct follow-up question angles answerable from this \
article. Do not repeat the initial question's topic. \
Answer with a JSON object: {{"seeds": [...]}}\
"""


def validate_turn1_answer_grounding(
    question: str,
    agent_response: str,
    contexts: list[dict[str, Any]],
    generator: Generator,
    *,
    answer_span: str = "",
) -> tuple[bool, str]:
    """Check whether a turn-1 answer is grounded in the article and answer span."""
    context_text = _format_contexts_for_grounding(
        contexts,
        max_chars=8000,
    )
    prompt = _TURN1_GROUNDING_USER.format(
        context=context_text,
        answer_span=answer_span.strip() or "(not provided)",
        question=question.strip(),
        agent_response=agent_response.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_TURN1_GROUNDING_SYSTEM)
        return _parse_response(raw)
    except Exception:
        logger.warning(
            "Turn-1 answer grounding check failed (LLM error); assuming grounded.",
            exc_info=True,
        )
        return True, "validation skipped due to LLM error"


def _parse_seed_response(raw: str) -> list[str]:
    raw_stripped = raw.strip()
    candidates = [raw_stripped]
    match = re.search(r"\{.*\}", raw_stripped, re.DOTALL)
    if match:
        candidates.append(match.group())
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, AttributeError):
            continue
        if not isinstance(data, dict):
            continue
        seeds = data.get("seeds", [])
        if isinstance(seeds, list):
            return [str(seed).strip() for seed in seeds if str(seed).strip()]
    return []


def extract_article_followup_seeds(
    article_text: str,
    question: str,
    generator: Generator,
    *,
    max_seeds: int = 8,
) -> list[str]:
    """Extract follow-up question angles answerable from a WebMD article."""
    excerpt = article_text.strip()[:12000]
    prompt = _FOLLOWUP_SEED_USER.format(
        article_excerpt=excerpt,
        question=question.strip(),
        max_seeds=max_seeds,
    )
    try:
        raw = generator.generate(prompt, system_prompt=_FOLLOWUP_SEED_SYSTEM)
        return _parse_seed_response(raw)[:max_seeds]
    except Exception:
        logger.warning(
            "Follow-up seed extraction failed (LLM error); using no seeds.",
            exc_info=True,
        )
        return []
