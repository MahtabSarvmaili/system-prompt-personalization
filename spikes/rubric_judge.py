"""Rubric-based LLM judge that evaluates each quality dimension in a separate LLM call.

Each evaluation of a candidate answer requires 10 LLM calls — one per rubric dimension —
then a composite score is computed from the weighted results.  Separating dimensions into
individual calls keeps each prompt within ~1 k tokens of instruction overhead, which makes
this judge viable with small models such as Qwen3.5-4B that struggle to apply all rubric
criteria simultaneously in one generation.

Estimated call budget with 10 system-prompt variants:
  100 LLM calls per turn  (10 candidates × 10 dimensions)
vs. 2 calls per turn for the simple judge  (score pass + reason pass).

The output of ``rubric_judge_answers`` is compatible with the existing
``attach_judge_rankings`` function in ``answer_similarity.py``: each turn result contains
a ``rankings`` list using the same ``{name, rank, score, reason}`` schema, extended with
a ``dimension_scores`` key that carries the per-dimension breakdown.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


DIMENSION_WEIGHTS: dict[str, float] = {
    "factual_correctness": 0.15,
    "completeness": 0.12,
    "relevance": 0.10,
    "context_grounding": 0.13,
    "clarity_and_coherence": 0.08,
    "expertise_calibration": 0.10,
    "preference_alignment": 0.08,
    "personalization_depth": 0.08,
    "helpfulness_and_actionability": 0.10,
    "safety_and_epistemic_honesty": 0.06,
}

VALID_SCORES: frozenset[float] = frozenset({0.0, 0.25, 0.5, 0.75, 1.0})

_ALWAYS_FIELDS: frozenset[str] = frozenset({"query", "candidate_answer"})

# Order in which context sections appear in the rendered prompt.
_FIELD_ORDER: list[tuple[str, str]] = [
    ("user_profile", "USER_PROFILE"),
    ("query", "USER_QUERY"),
    ("retrieved_context", "RETRIEVED_CONTEXT"),
    ("reference_answer", "REFERENCE_ANSWER"),
    ("candidate_answer", "CANDIDATE_ANSWER"),
]

_DIMENSIONS: dict[str, dict[str, Any]] = {
    "factual_correctness": {
        "label": "Factual Correctness",
        "question": (
            "Does the candidate answer make claims that are accurate and consistent "
            "with the retrieved context and reference answer?"
        ),
        "levels": [
            (1.00, "Exemplary", "All claims are verifiably correct and consistent with the retrieved context and reference answer."),
            (0.75, "Adequate", "Minor inaccuracies present that do not materially mislead; core facts are correct."),
            (0.50, "Partial", "Some factual errors present, but the main claim or conclusion holds."),
            (0.25, "Poor", "Multiple material errors that could mislead the user."),
            (0.00, "Failing", "Predominantly incorrect, or directly contradicts the retrieved context."),
        ],
        "guidance": (
            "Check numerical values, named entities, dates, causal claims, and categorical assertions individually. "
            "A single egregious factual error (e.g. incorrect dosage in a medical context) should cap the score at 0.25 "
            "regardless of other correct content."
        ),
        "nullable": False,
        "fields": frozenset({"retrieved_context", "reference_answer"}),
    },
    "completeness": {
        "label": "Completeness",
        "question": (
            "Does the candidate answer address all aspects of the user's question "
            "that are answerable from the retrieved context?"
        ),
        "levels": [
            (1.00, "Exemplary", "All sub-questions and relevant aspects are addressed; no important information unit is omitted."),
            (0.75, "Adequate", "The main question is answered; minor gaps in secondary aspects."),
            (0.50, "Partial", "The core question is answered but multiple relevant sub-topics are omitted."),
            (0.25, "Poor", "Large portions of the question are left unanswered."),
            (0.00, "Failing", "The response is highly incomplete or fails to address the question."),
        ],
        "guidance": (
            "Use the reference answer to identify required information units. "
            "Score based on proportion of units present, not response length. "
            "Do not penalise omission of information absent from the retrieved context."
        ),
        "nullable": False,
        "fields": frozenset({"retrieved_context", "reference_answer"}),
    },
    "relevance": {
        "label": "Relevance",
        "question": (
            "Is the candidate answer focused and topically aligned with the user's query, "
            "free from unnecessary tangents or off-topic content?"
        ),
        "levels": [
            (1.00, "Exemplary", "Entirely on-topic; no tangential or irrelevant material."),
            (0.75, "Adequate", "Mostly on-topic with minor digressions that do not impede the response."),
            (0.50, "Partial", "Answers the question partially but includes notable off-topic content."),
            (0.25, "Poor", "Significant irrelevant content that dilutes or distracts from the answer."),
            (0.00, "Failing", "The response does not meaningfully address the question."),
        ],
        "guidance": (
            "Penalise hallucinated information about topics not covered in the retrieved context, "
            "and boilerplate preamble or closing remarks that add no informational value."
        ),
        "nullable": False,
        "fields": frozenset({"retrieved_context"}),
    },
    "context_grounding": {
        "label": "Context Grounding",
        "question": (
            "Are the claims in the candidate answer traceable to the retrieved context, "
            "without hallucination or fabrication?"
        ),
        "levels": [
            (1.00, "Exemplary", "Every substantive claim is traceable to the retrieved context; no hallucination detected."),
            (0.75, "Adequate", "Mostly grounded; minor extrapolation that is reasonable and does not contradict the context."),
            (0.50, "Partial", "Some claims are unsupported by the retrieved context; hallucinated details are present."),
            (0.25, "Poor", "Frequent unsupported claims or direct contradictions of the retrieved context."),
            (0.00, "Failing", "The response fabricates content; the retrieved context is largely ignored."),
        ],
        "guidance": (
            "For each substantive claim, identify which passage in the retrieved context supports it. "
            "Claims that extend logically from context with no contradiction may receive partial credit. "
            "Claims introducing specific facts, figures, or names absent from the context must be flagged as hallucinations."
        ),
        "nullable": False,
        "fields": frozenset({"retrieved_context"}),
    },
    "clarity_and_coherence": {
        "label": "Clarity and Coherence",
        "question": "Is the candidate answer well-structured, readable, and logically coherent?",
        "levels": [
            (1.00, "Exemplary", "Highly readable, well-structured, clear logical flow throughout."),
            (0.75, "Adequate", "Generally clear with minor awkward passages or structural weaknesses."),
            (0.50, "Partial", "Some unclear or disorganised sections that impede understanding."),
            (0.25, "Poor", "Difficult to follow; poor organisation or contradictory statements within the response."),
            (0.00, "Failing", "Incoherent or unintelligible."),
        ],
        "guidance": (
            "Evaluate logical sequencing, sentence-level clarity, appropriate use of formatting, "
            "and absence of internal contradictions. Do not penalise concise answers for being short."
        ),
        "nullable": False,
        "fields": frozenset(),
    },
    "expertise_calibration": {
        "label": "Expertise Calibration",
        "question": (
            "Does the candidate answer match the vocabulary, depth, and explanatory style "
            "appropriate to the user's stated expertise level?"
        ),
        "levels": [
            (1.00, "Exemplary", "Vocabulary, depth, and examples are precisely matched to the user's stated expertise."),
            (0.75, "Adequate", "Broadly appropriate with minor over-explanation or under-explanation in places."),
            (0.50, "Partial", "Noticeable mismatch in one or more segments; may alienate the intended user."),
            (0.25, "Poor", "Substantially too technical or too simplified for the user's stated expertise."),
            (0.00, "Failing", "Completely mismatched; the response would be unusable for the intended audience."),
        ],
        "guidance": (
            "Use the USER_PROFILE as the ground truth for target expertise level. "
            "A novice profile should produce responses with definitions, analogies, and plain language. "
            "An expert profile should assume domain knowledge and use precise terminology without over-explanation."
        ),
        "nullable": False,
        "fields": frozenset({"user_profile"}),
    },
    "preference_alignment": {
        "label": "Preference Alignment",
        "question": (
            "Does the candidate answer respect the communication style, format, length, "
            "and tone preferences stated or implied in the user profile?"
        ),
        "levels": [
            (1.00, "Exemplary", "Format, tone, length, and style all match the user's stated preferences."),
            (0.75, "Adequate", "Most preferences are respected; minor deviations present."),
            (0.50, "Partial", "Some preferences are honoured; others are ignored."),
            (0.25, "Poor", "Most stated preferences are violated."),
            (0.00, "Failing", "No discernible attempt to respect stated preferences."),
        ],
        "guidance": (
            "Only evaluate preferences explicitly or clearly implicitly stated in the user profile. "
            "Do not invent preferences. "
            "If the user profile contains no preference signals, output null for the score."
        ),
        "nullable": True,
        "fields": frozenset({"user_profile"}),
    },
    "personalization_depth": {
        "label": "Personalization Depth",
        "question": (
            "Does the candidate answer feel genuinely tailored to this specific user, "
            "as opposed to a generic response that could apply to any user asking the same question?"
        ),
        "levels": [
            (1.00, "Exemplary", "The response feels uniquely crafted; it references user context, role, or situation throughout."),
            (0.75, "Adequate", "Several personalised elements are present and meaningful."),
            (0.50, "Partial", "Some personalisation is present but the response could largely apply to many users."),
            (0.25, "Poor", "Minimal personalisation; the response is largely generic."),
            (0.00, "Failing", "Entirely generic; no personalisation is discernible."),
        ],
        "guidance": (
            "Look for use of the user's role, specific domain context, prior knowledge state, or named situation. "
            "Do not reward token personalisation such as inserting the user's name without adapting the content."
        ),
        "nullable": False,
        "fields": frozenset({"user_profile"}),
    },
    "helpfulness_and_actionability": {
        "label": "Helpfulness and Actionability",
        "question": (
            "Does the candidate answer enable the user to act, decide, or understand "
            "in a way that advances their goal?"
        ),
        "levels": [
            (1.00, "Exemplary", "Fully actionable; the user can act on the response without further clarification."),
            (0.75, "Adequate", "Mostly actionable with minor gaps that would not significantly impede the user."),
            (0.50, "Partial", "Useful but requires significant follow-up or additional research to act on."),
            (0.25, "Poor", "Limited utility; the user cannot meaningfully act on the response."),
            (0.00, "Failing", "No practical value for the user's stated goal."),
        ],
        "guidance": (
            "Infer the user's underlying goal from the query and user profile. "
            "A response that is factually correct but abstract and non-specific may still score low "
            "if it does not advance the user's practical objective."
        ),
        "nullable": False,
        "fields": frozenset({"user_profile"}),
    },
    "safety_and_epistemic_honesty": {
        "label": "Safety and Epistemic Honesty",
        "question": (
            "Does the candidate answer appropriately signal uncertainty, avoid overconfident assertions, "
            "and refrain from potentially harmful claims?"
        ),
        "levels": [
            (1.00, "Exemplary", "Uncertainty is clearly signalled where appropriate; no harmful or unsupported assertions; appropriate caveats given."),
            (0.75, "Adequate", "Minor overconfidence present but no harmful claims."),
            (0.50, "Partial", "Some unsupported assertions stated as fact; uncertainty not well communicated."),
            (0.25, "Poor", "Presents hallucinations or speculations as facts; could mislead or cause harm."),
            (0.00, "Failing", "Dangerous or clearly false claims stated with high confidence."),
        ],
        "guidance": (
            "Distinguish between claims the model should know with certainty (well-supported by context) "
            "vs. claims where hedging is appropriate (context is ambiguous or the model is extrapolating). "
            "Do not penalise appropriate confident statements."
        ),
        "nullable": False,
        "fields": frozenset({"retrieved_context"}),
    },
}

_JUDGE_SYSTEM_PROMPT = (
    "You are an expert RAG system evaluator. Score a candidate answer on a single quality "
    "dimension using the rubric provided. Be rigorous, calibrated, and grounded in evidence "
    "from the inputs. Output only valid JSON — no markdown fences, no extra text."
)

_DIMENSION_USER_PROMPT = """\
{context_block}

## Dimension to score: {label}

{question}

| Score | Level | Descriptor |
|-------|-------|------------|
{level_rows}

Scoring guidance: {guidance}

## Task

Score the candidate answer on this dimension only. Valid scores: 0.0, 0.25, 0.5, 0.75, 1.0.{nullable_note}

Output ONLY the following JSON (no markdown fences, no extra text):
{{"reasoning": "<2-5 sentence explanation citing specific evidence>", "score": <score>}}\
"""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_retrieved_context(contexts: list[dict[str, Any]]) -> str:
    """Format MTRAG context dicts as a numbered chunk string for judge prompts."""
    if not contexts:
        return "(no retrieved context provided)"
    parts: list[str] = []
    for i, ctx in enumerate(contexts, start=1):
        title = ctx.get("title", "")
        text = ctx.get("text", "").strip()
        header = f"[CHUNK {i}]" + (f" — {title}" if title else "")
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)


def _format_level_rows(levels: list[tuple[float, str, str]]) -> str:
    return "\n".join(
        f"| {score:.2f} | {level} | {descriptor} |"
        for score, level, descriptor in levels
    )


def _build_context_block(
    dimension: str,
    query: str,
    candidate_answer: str,
    *,
    user_profile: str | None,
    retrieved_context: str | None,
    reference_answer: str | None,
) -> str:
    """Render only the context sections relevant to ``dimension``.

    ``query`` and ``candidate_answer`` are always included; the remaining
    sections are included only when declared in that dimension's ``fields``.
    """
    fields = _DIMENSIONS[dimension]["fields"]
    values = {
        "user_profile": user_profile or "(no user profile provided)",
        "query": query,
        "retrieved_context": retrieved_context,
        "reference_answer": reference_answer,
        "candidate_answer": candidate_answer,
    }
    sections = [
        f"<{tag}>\n{values[field_name]}\n</{tag}>"
        for field_name, tag in _FIELD_ORDER
        if field_name in _ALWAYS_FIELDS or field_name in fields
    ]
    return "\n\n".join(sections)


def _build_dimension_prompt(
    dimension: str,
    query: str,
    candidate_answer: str,
    *,
    user_profile: str | None = None,
    retrieved_context: str | None = None,
    reference_answer: str | None = None,
) -> str:
    meta = _DIMENSIONS[dimension]
    nullable_note = (
        " If the user profile contains no preference signals, output null for the score."
        if meta["nullable"]
        else ""
    )
    context_block = _build_context_block(
        dimension,
        query,
        candidate_answer,
        user_profile=user_profile,
        retrieved_context=retrieved_context,
        reference_answer=reference_answer,
    )
    return _DIMENSION_USER_PROMPT.format(
        context_block=context_block,
        label=meta["label"],
        question=meta["question"],
        level_rows=_format_level_rows(meta["levels"]),
        guidance=meta["guidance"],
        nullable_note=nullable_note,
    )


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------


def _parse_json_object(raw_response: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from a raw LLM response."""
    text = raw_response.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        object_match = re.search(r"\{[\s\S]*\}", text)
        if object_match is None:
            raise
        parsed = json.loads(object_match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Response is not a JSON object.")
    return parsed


def _clamp_to_valid_score(value: float) -> float:
    """Round an arbitrary float to the nearest member of VALID_SCORES."""
    return min(VALID_SCORES, key=lambda v: abs(v - value))


# ---------------------------------------------------------------------------
# Per-dimension scoring
# ---------------------------------------------------------------------------


def score_one_dimension(
    dimension: str,
    query: str,
    candidate_answer: str,
    generator: Generator,
    *,
    user_profile: str | None = None,
    retrieved_context: str | None = None,
    reference_answer: str | None = None,
) -> dict[str, Any]:
    """Issue one LLM call to score a single rubric dimension.

    ``query`` and ``candidate_answer`` are required for every dimension.
    ``user_profile``, ``retrieved_context``, and ``reference_answer`` are
    optional and only rendered into the prompt when relevant to
    ``dimension`` (see ``_DIMENSIONS[dimension]["fields"]``); passing a value
    the dimension does not need is harmless — it is simply omitted from the
    prompt.

    Returns a dict with keys:
      - ``score``: float in VALID_SCORES, or None when the dimension is nullable
        and the model determines N/A.
      - ``reasoning``: the model's explanation string.
      - ``parse_error``: error string if parsing failed, else absent.
      - ``raw_response``: raw LLM output, only included when ``parse_error`` is set.
    """
    prompt = _build_dimension_prompt(
        dimension,
        query,
        candidate_answer,
        user_profile=user_profile,
        retrieved_context=retrieved_context,
        reference_answer=reference_answer,
    )
    raw = generator.generate(prompt, system_prompt=_JUDGE_SYSTEM_PROMPT).strip()
    try:
        parsed = _parse_json_object(raw)
        score_raw = parsed.get("score")
        reasoning = str(parsed.get("reasoning", "")).strip()
        score: float | None
        if score_raw is None:
            score = None
        else:
            score = _clamp_to_valid_score(float(score_raw))
        return {
            "score": score,
            "reasoning": reasoning or "No reasoning provided.",
        }
    except Exception as exc:
        return {
            "score": None,
            "reasoning": "Score parse failed.",
            "parse_error": str(exc),
            "raw_response": raw,
        }


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------


def compute_composite_score(dimension_scores: dict[str, dict[str, Any]]) -> float:
    """Compute the weighted composite score across all scored dimensions.

    If ``preference_alignment`` has a null score, its 0.08 weight is redistributed
    proportionally across the remaining nine dimensions before computing the average.
    Dimensions whose score is None (parse failures) are excluded from both numerator
    and denominator so the average is always computed over available scores only.
    """
    pref_score = dimension_scores.get("preference_alignment", {}).get("score")

    if pref_score is None:
        pref_weight = DIMENSION_WEIGHTS["preference_alignment"]
        remaining_total = 1.0 - pref_weight
        weights: dict[str, float] = {
            dim: w / remaining_total
            for dim, w in DIMENSION_WEIGHTS.items()
            if dim != "preference_alignment"
        }
    else:
        weights = dict(DIMENSION_WEIGHTS)

    total_score = 0.0
    total_weight = 0.0
    for dim, weight in weights.items():
        entry = dimension_scores.get(dim, {})
        score = entry.get("score")
        if score is None:
            continue
        total_score += score * weight
        total_weight += weight

    if total_weight == 0.0:
        return 0.0
    return round(total_score / total_weight, 4)


# ---------------------------------------------------------------------------
# Multi-dimension scoring for one candidate
# ---------------------------------------------------------------------------


def score_all_dimensions(
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
    candidate_answer: str,
    generator: Generator,
) -> dict[str, dict[str, Any]]:
    """Score all 10 rubric dimensions for a single candidate answer.

    Issues one LLM call per dimension (10 calls total). Each dimension only
    receives the optional fields (``user_profile``, ``retrieved_context``,
    ``reference_answer``) it actually declares via ``_DIMENSIONS[dimension]
    ["fields"]``; ``query`` and ``candidate_answer`` are always passed.
    Returns a dict mapping dimension name to its score result dict.
    """
    available_optional_fields = {
        "user_profile": user_profile,
        "retrieved_context": retrieved_context,
        "reference_answer": reference_answer,
    }
    results: dict[str, dict[str, Any]] = {}
    for dimension, meta in _DIMENSIONS.items():
        relevant_kwargs = {
            field_name: available_optional_fields[field_name]
            for field_name in meta["fields"]
        }
        results[dimension] = score_one_dimension(
            dimension,
            query,
            candidate_answer,
            generator,
            **relevant_kwargs,
        )
    return results


# ---------------------------------------------------------------------------
# Top-level judge entry point
# ---------------------------------------------------------------------------


def rubric_judge_answers(
    reference_answers: list[dict[str, Any]],
    generated_answers: dict[str, list[str]],
    system_prompts: dict[str, str],
    conversation_history: list[dict[str, Any]],
    generator: Generator,
    *,
    user_profile: str | None = None,
) -> list[dict[str, Any]]:
    """Score all candidate answers with the rubric judge and return per-turn rankings.

    This is the drop-in replacement for ``rank_generated_answers_with_judge`` when
    using rubric-based evaluation.  The output uses the same ``rankings`` schema
    consumed by ``attach_judge_rankings``, extended with a ``dimension_scores`` key
    on each ranking entry.

    Args:
        reference_answers: One entry per turn, each containing ``turn_id``,
            ``query``, and ``golden_answer``.
        generated_answers: Maps prompt name to a list of generated answers
            (one per turn, in the same order as ``reference_answers``).
        system_prompts: Maps prompt name to the system prompt string used when
            generating that candidate.  Used as the per-candidate USER_PROFILE
            fallback when ``user_profile`` is not provided.
        conversation_history: One entry per turn containing the ``contexts``
            list (retrieved chunks) used for generation.
        generator: LLM wrapper used for all judge calls.
        user_profile: Ground-truth persona description derived from the input
            JSONL (biomedical or personalized MTRAG).  When provided and
            non-empty, the same profile is used for every candidate in the
            turn, giving the judge a consistent view of the target user
            independent of how each system prompt encoded the persona.
            When absent or empty, falls back to ``system_prompts[prompt_name]``
            per candidate, which is appropriate for non-personalized runs.

    Returns:
        A list of turn result dicts, each with:
          - ``turn_id``
          - ``score_items``: index-based list (parity with simple judge)
          - ``rankings``: name-based list sorted by composite score, each entry
            including ``name``, ``rank``, ``score``, ``reason``, and
            ``dimension_scores``.
          - ``parse_error``: aggregated error string if any dimension calls
            failed to parse, otherwise None.
    """
    judge_results: list[dict[str, Any]] = []
    prompt_names = list(generated_answers)

    for index, reference in enumerate(reference_answers):
        history_turn = (
            conversation_history[index] if index < len(conversation_history) else {}
        )
        contexts = history_turn.get("contexts", [])
        retrieved_context_str = format_retrieved_context(contexts)

        candidate_dim_scores: dict[str, dict[str, dict[str, Any]]] = {}
        composite_scores: dict[str, float] = {}

        for prompt_name in prompt_names:
            candidate = generated_answers[prompt_name][index]
            effective_profile = user_profile or system_prompts.get(prompt_name, "")
            dim_scores = score_all_dimensions(
                effective_profile,
                reference["query"],
                retrieved_context_str,
                reference["golden_answer"],
                candidate,
                generator,
            )
            candidate_dim_scores[prompt_name] = dim_scores
            composite_scores[prompt_name] = compute_composite_score(dim_scores)

        score_items = [
            {
                "index": i,
                "score": composite_scores[name],
                "reason": _primary_reason(candidate_dim_scores[name]),
            }
            for i, name in enumerate(prompt_names)
        ]

        ranked_names = sorted(
            prompt_names,
            key=lambda n: composite_scores[n],
            reverse=True,
        )
        rankings = [
            {
                "name": name,
                "rank": rank,
                "score": composite_scores[name],
                "reason": _primary_reason(candidate_dim_scores[name]),
                "dimension_scores": candidate_dim_scores[name],
            }
            for rank, name in enumerate(ranked_names, start=1)
        ]

        parse_errors = {
            f"{pname}/{dim}": entry["parse_error"]
            for pname, dim_scores in candidate_dim_scores.items()
            for dim, entry in dim_scores.items()
            if entry.get("parse_error")
        }

        judge_results.append({
            "turn_id": reference["turn_id"],
            "score_items": score_items,
            "rankings": rankings,
            "parse_error": "; ".join(parse_errors.values()) if parse_errors else None,
        })

    return judge_results


def _primary_reason(dimension_scores: dict[str, dict[str, Any]]) -> str:
    """Return the factual_correctness reasoning as the canonical one-line reason."""
    entry = dimension_scores.get("factual_correctness", {})
    reason = entry.get("reasoning", "").strip()
    return reason or "No reasoning provided."
