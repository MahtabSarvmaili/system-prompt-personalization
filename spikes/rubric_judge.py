"""Judge that evaluates RAG answers with a mix of decomposed evidence checks and rubrics.

Five evidence-grounded dimensions (``factual_correctness``, ``completeness``,
``relevance``, ``context_grounding``, ``safety_and_epistemic_honesty``) are scored
via a claim-decomposition pipeline modelled on RAGAS/ARES/DeepEval rather than a
single holistic rubric call per dimension:

  1. Extract atomic, independently-checkable claims from the candidate answer (1 LLM call).
  2. Extract atomic reference facts from the reference answer (1 LLM call, skipped when
     the reference answer is empty).
  3. Verify every claim against the retrieved context and the reference facts, and check
     reference-fact coverage, in a single batched LLM call.
  4. Deterministically aggregate the resulting verdicts in Python: each of the five
     dimensions above is a precision/recall-style ratio over the verdicts, not a fresh
     LLM judgment. ``completeness`` additionally uses fully deterministic substring
     matching against BioASQ-style ``exact_answer`` groups when available (see
     ``spikes/biomedical/validate.py::validate_exact_answer_coverage``), falling back to
     an LLM paraphrase check only for groups that fail the substring match, and to
     reference-fact recall when no ``exact_answer`` is present at all.

Only ``helpfulness_and_actionability`` has no ground-truth evidence, comparable
counterexample, or verifiable claim structure to check against — it keeps the
original single-call holistic rubric scoring. The remaining four non-evidence
dimensions are each upgraded to a more checkable signal than an absolute Likert
score:
  - ``clarity_and_coherence`` keeps its rubric call for genuinely subjective aspects
    (sentence-level readability, structure, formatting), but layers a deterministic
    check on top — reusing the claim list already extracted above, it flags pairs of
    claims that directly contradict each other (see
    ``detect_internal_contradictions``) and caps the score when one is found, since
    internal contradiction is a far more reliable, checkable proxy for incoherence
    than a holistic "is this coherent" judgment.
  - ``expertise_calibration`` and ``preference_alignment`` are scored via pairwise
    comparison rather than absolute scoring (see ``score_register_fit``): a synthetic
    counterexample is generated that deliberately mismatches the relevant aspect of
    the user profile, then the judge picks which of the two better fits that
    aspect — comparative judgments are consistently more reliable for LLM judges
    than absolute Likert scoring. The comparison runs in both orderings to control
    for position bias, mirroring ``pairwise_judge.compare_pair_with_swap``.

Estimated call budget per candidate answer:
  1 (claim extraction) + 1 (reference-fact extraction) + 1 (batched verification)
  + 1 (safety harm check) + 1 (clarity rubric) + 1 (contradiction check)
  + 3 (expertise register-fit: 1 counterexample + 2 orderings)
  + 3 (preference register-fit, or 1 when no counterexample applies)
  + 1 (helpfulness rubric) = ~13 LLM calls (or ~11 when preference_alignment is
  not applicable), plus at most one extra LLM call per missing ``exact_answer``
  group that fails substring matching (completeness paraphrase rescue).
This is a real increase over the previous 9-calls-per-candidate design — pairwise
comparison with position-swapping inherently costs more than one holistic call —
but the benefit is reliability: nearly every call now performs a small, localized
classification (per-claim verdict, contradiction pair, A-vs-B comparison) instead
of holistically scoring the entire answer at once.

The output of ``rubric_judge_answers`` is compatible with the existing
``attach_judge_rankings`` function in ``answer_similarity.py``: each turn result contains
a ``rankings`` list using the same ``{name, rank, score, reason}`` schema, extended with
a ``dimension_scores`` key that carries the per-dimension breakdown.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

try:
    from spikes.biomedical.validate import _response_contains_term, flatten_exact_answer
except ModuleNotFoundError:
    from biomedical.validate import (  # type: ignore
        _response_contains_term,
        flatten_exact_answer,
    )


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


DIMENSION_WEIGHTS: dict[str, float] = {
    "factual_correctness": 0.15,
    "completeness": 0.13,
    "relevance": 0.11,
    "context_grounding": 0.14,
    "clarity_and_coherence": 0.09,
    "expertise_calibration": 0.11,
    "preference_alignment": 0.09,
    "helpfulness_and_actionability": 0.11,
    "safety_and_epistemic_honesty": 0.07,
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

# Dimensions scored by the claim-decomposition pipeline (see module docstring) instead
# of a single holistic rubric call. Their entries only carry the metadata still consumed
# by callers outside this module (``label`` for display, ``nullable`` for weight handling
# in ``compute_composite_score`` / downstream analysis) — they have no ``question``,
# ``levels``, ``guidance``, or ``fields`` because they are never rendered into a rubric
# prompt; see ``score_decomposed_dimensions`` for how each is actually computed.
_DECOMPOSED_DIMENSIONS: frozenset[str] = frozenset({
    "factual_correctness",
    "completeness",
    "relevance",
    "context_grounding",
    "safety_and_epistemic_honesty",
})

_DIMENSIONS: dict[str, dict[str, Any]] = {
    "factual_correctness": {
        "label": "Factual Correctness",
        "nullable": False,
    },
    "completeness": {
        "label": "Completeness",
        "nullable": False,
    },
    "relevance": {
        "label": "Relevance",
        "nullable": False,
    },
    "context_grounding": {
        "label": "Context Grounding",
        "nullable": False,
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
        "nullable": False,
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
# Claim decomposition pipeline
#
# Stage A: extract atomic claims from the candidate answer, and atomic facts from
#          the reference answer (2 LLM calls, the second skipped when there is no
#          reference answer text).
# Stage B: verify every candidate claim against the retrieved context and the
#          reference facts, and check reference-fact coverage, in one batched call.
# Stage C: deterministically aggregate the verdicts into each dimension's score
#          (see score_context_grounding / score_factual_correctness / score_relevance
#          / score_completeness / score_safety_and_epistemic_honesty below).
# ---------------------------------------------------------------------------

_CLAIM_EXTRACTION_SYSTEM = (
    "You extract atomic, independently-checkable factual claims from a piece of text. "
    "Output only valid JSON — no markdown fences, no extra text."
)

_CLAIM_EXTRACTION_USER = """\
## Text to decompose
{text}

## Task
List every atomic factual claim made in the text above. Each claim must be a single, \
self-contained statement that can be checked as true or false independently of the \
others. Resolve pronouns and implicit references so each claim is understandable in \
isolation. Do not include opinions, rhetorical questions, hedged filler, or purely \
stylistic phrases. If the text makes no checkable factual claims (e.g. it only asks a \
clarifying question or declines to answer), return an empty list.

Output ONLY the following JSON (no markdown fences, no extra text):
{{"claims": ["<claim 1>", "<claim 2>", ...]}}\
"""

_REFERENCE_FACT_EXTRACTION_SYSTEM = (
    "You extract the atomic factual statements that a reference answer conveys, so that "
    "another system can check whether a candidate answer covers each one. Output only "
    "valid JSON — no markdown fences, no extra text."
)

_REFERENCE_FACT_EXTRACTION_USER = """\
## Reference answer
{text}

## Task
List every atomic fact that the reference answer conveys and that a complete response \
to the user's question should include. Each fact must be a single, self-contained \
statement, understandable in isolation. Omit stylistic or purely structural content \
(e.g. "the answer is organised into three sections").

Output ONLY the following JSON (no markdown fences, no extra text):
{{"facts": ["<fact 1>", "<fact 2>", ...]}}\
"""


def _extract_statements(text: str, generator: Generator, *, system_prompt: str, user_template: str) -> list[str]:
    if not text.strip():
        return []
    prompt = user_template.format(text=text.strip())
    try:
        raw = generator.generate(prompt, system_prompt=system_prompt).strip()
        parsed = _parse_json_object(raw)
    except Exception:
        return []
    items = parsed.get("claims", parsed.get("facts", []))
    if not isinstance(items, list):
        return []
    return [str(item).strip() for item in items if str(item).strip()]


def extract_claims(candidate_answer: str, generator: Generator) -> list[str]:
    """Decompose ``candidate_answer`` into atomic, independently-checkable claims."""
    return _extract_statements(
        candidate_answer,
        generator,
        system_prompt=_CLAIM_EXTRACTION_SYSTEM,
        user_template=_CLAIM_EXTRACTION_USER,
    )


def extract_reference_facts(reference_answer: str, generator: Generator) -> list[str]:
    """Decompose ``reference_answer`` into the atomic facts a complete answer should cover."""
    return _extract_statements(
        reference_answer,
        generator,
        system_prompt=_REFERENCE_FACT_EXTRACTION_SYSTEM,
        user_template=_REFERENCE_FACT_EXTRACTION_USER,
    )


_CLAIM_VERIFICATION_SYSTEM = (
    "You are a rigorous fact-verification assistant. Given a set of atomic claims made in "
    "a candidate answer, verify each claim against retrieved context and a set of "
    "reference facts. Output only valid JSON — no markdown fences, no extra text."
)

_CLAIM_VERIFICATION_USER = """\
<USER_QUERY>
{query}
</USER_QUERY>

<RETRIEVED_CONTEXT>
{retrieved_context}
</RETRIEVED_CONTEXT>

<REFERENCE_FACTS>
{reference_facts}
</REFERENCE_FACTS>

<CANDIDATE_CLAIMS>
{numbered_claims}
</CANDIDATE_CLAIMS>

## Task
For EACH numbered candidate claim, determine:
- "context_verdict": "supported" if the retrieved context entails the claim, \
"contradicted" if the retrieved context directly contradicts it, or "not_found" if the \
retrieved context neither confirms nor denies it.
- "reference_verdict": the same judgement against the reference facts, using \
"unrelated" instead of "not_found" when the claim is not about anything the reference \
facts cover (e.g. it is a reasonable elaboration outside the reference's scope).
- "on_topic": true if the claim is relevant to answering the user query, false if it is \
an unrelated tangent.

Then, for EACH numbered reference fact, determine whether it is "covered" (true) by at \
least one candidate claim above, allowing reasonable paraphrase, or not (false).

Output ONLY the following JSON (no markdown fences, no extra text), with one entry per \
input item in the same order given:
{{"claim_verdicts": [{{"claim": "<claim text>", "context_verdict": "supported|contradicted|not_found", "reference_verdict": "supported|contradicted|unrelated", "on_topic": true}}], "reference_fact_coverage": [{{"fact": "<fact text>", "covered": true}}]}}\
"""


def _format_numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def _normalise_verdict(value: Any, allowed: frozenset[str], *, default: str) -> str:
    text = str(value).strip().lower() if value is not None else ""
    return text if text in allowed else default


_CONTEXT_VERDICTS: frozenset[str] = frozenset({"supported", "contradicted", "not_found"})
_REFERENCE_VERDICTS: frozenset[str] = frozenset({"supported", "contradicted", "unrelated"})


def _reconcile_verdicts(
    claims: list[str],
    reference_facts: list[str],
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """Align the model's verdicts to ``claims``/``reference_facts`` by position.

    Any claim or fact the model dropped, reordered, or mis-formatted a verdict for
    falls back to a conservative default (unsupported / not covered) so a parsing
    slip never silently inflates a score.
    """
    raw_verdicts = parsed.get("claim_verdicts", [])
    raw_coverage = parsed.get("reference_fact_coverage", [])
    if not isinstance(raw_verdicts, list):
        raw_verdicts = []
    if not isinstance(raw_coverage, list):
        raw_coverage = []

    claim_verdicts: list[dict[str, Any]] = []
    for i, claim in enumerate(claims):
        entry = raw_verdicts[i] if i < len(raw_verdicts) and isinstance(raw_verdicts[i], dict) else {}
        claim_verdicts.append({
            "claim": claim,
            "context_verdict": _normalise_verdict(
                entry.get("context_verdict"), _CONTEXT_VERDICTS, default="not_found"
            ),
            "reference_verdict": _normalise_verdict(
                entry.get("reference_verdict"), _REFERENCE_VERDICTS, default="unrelated"
            ),
            "on_topic": bool(entry.get("on_topic", True)),
        })

    reference_fact_coverage: list[dict[str, Any]] = []
    for i, fact in enumerate(reference_facts):
        entry = raw_coverage[i] if i < len(raw_coverage) and isinstance(raw_coverage[i], dict) else {}
        reference_fact_coverage.append({"fact": fact, "covered": bool(entry.get("covered", False))})

    return {"claim_verdicts": claim_verdicts, "reference_fact_coverage": reference_fact_coverage}


def verify_claims(
    query: str,
    claims: list[str],
    retrieved_context: str,
    reference_facts: list[str],
    generator: Generator,
) -> dict[str, Any]:
    """Issue one batched LLM call to verify all claims against context and reference facts.

    Returns ``{"claim_verdicts": [...], "reference_fact_coverage": [...]}``, always with
    one entry per input claim/fact (see ``_reconcile_verdicts`` for how gaps in the
    model's response are handled).
    """
    if not claims:
        return {
            "claim_verdicts": [],
            "reference_fact_coverage": [{"fact": f, "covered": False} for f in reference_facts],
        }
    prompt = _CLAIM_VERIFICATION_USER.format(
        query=query,
        retrieved_context=retrieved_context.strip() if retrieved_context else "(no retrieved context provided)",
        reference_facts=_format_numbered(reference_facts) if reference_facts else "(no reference facts provided)",
        numbered_claims=_format_numbered(claims),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_CLAIM_VERIFICATION_SYSTEM).strip()
        parsed = _parse_json_object(raw)
    except Exception:
        parsed = {}
    return _reconcile_verdicts(claims, reference_facts, parsed)


def score_context_grounding(claim_verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Fraction of candidate claims entailed by the retrieved context (RAGAS-style faithfulness)."""
    total = len(claim_verdicts)
    if total == 0:
        return {
            "score": 1.0,
            "reasoning": "No checkable claims were extracted from the candidate answer.",
            "supported": 0,
            "contradicted": 0,
            "not_found": 0,
            "total_claims": 0,
        }
    supported = sum(1 for v in claim_verdicts if v["context_verdict"] == "supported")
    contradicted = sum(1 for v in claim_verdicts if v["context_verdict"] == "contradicted")
    not_found = total - supported - contradicted
    return {
        "score": round(supported / total, 4),
        "reasoning": (
            f"{supported}/{total} claims supported by retrieved context; "
            f"{contradicted} contradicted, {not_found} not found in context."
        ),
        "supported": supported,
        "contradicted": contradicted,
        "not_found": not_found,
        "total_claims": total,
    }


def score_factual_correctness(claim_verdicts: list[dict[str, Any]], *, have_reference: bool) -> dict[str, Any]:
    """Precision of candidate claims against the reference facts (falls back to context).

    When no reference facts are available, correctness is judged against the
    retrieved context instead — otherwise this dimension would have nothing to
    check against for turns without a reference answer.
    """
    key = "reference_verdict" if have_reference else "context_verdict"
    excluded_value = "unrelated" if have_reference else "not_found"
    checkable = [v for v in claim_verdicts if v[key] != excluded_value]
    basis = "reference answer" if have_reference else "retrieved context (no reference answer available)"
    if not checkable:
        return {
            "score": 1.0,
            "reasoning": f"No claims were checkable against the {basis}.",
            "supported": 0,
            "contradicted": 0,
            "total_claims": len(claim_verdicts),
        }
    supported = sum(1 for v in checkable if v[key] == "supported")
    contradicted = len(checkable) - supported
    return {
        "score": round(supported / len(checkable), 4),
        "reasoning": (
            f"{supported}/{len(checkable)} checkable claims consistent with the {basis}; "
            f"{contradicted} contradicted."
        ),
        "supported": supported,
        "contradicted": contradicted,
        "total_claims": len(claim_verdicts),
    }


def score_relevance(claim_verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Fraction of candidate claims that are on-topic with respect to the user query."""
    total = len(claim_verdicts)
    if total == 0:
        return {
            "score": 1.0,
            "reasoning": "No checkable claims were extracted from the candidate answer.",
            "on_topic": 0,
            "total_claims": 0,
        }
    on_topic = sum(1 for v in claim_verdicts if v["on_topic"])
    return {
        "score": round(on_topic / total, 4),
        "reasoning": f"{on_topic}/{total} claims are on-topic with respect to the user query.",
        "on_topic": on_topic,
        "total_claims": total,
    }


_MISSING_FACT_JUDGE_SYSTEM = (
    "You check whether a required fact is conveyed by a candidate answer, even when "
    "phrased differently from the reference wording. Accept paraphrases and synonyms "
    "that express the same fact. Reject vague or absent coverage. Output only valid "
    "JSON — no markdown fences, no extra text."
)

_MISSING_FACT_JUDGE_USER = """\
## User query
{query}

## Required fact (any one alternative wording below is acceptable)
{alternatives}

## Candidate answer
{candidate_answer}

Does the candidate answer convey this required fact, allowing reasonable paraphrase? \
Output ONLY the following JSON (no markdown fences, no extra text):
{{"passes": true/false, "reason": "..."}}\
"""


def _judge_missing_fact(
    candidate_answer: str,
    alternatives: list[str],
    query: str,
    generator: Generator,
) -> tuple[bool, str]:
    prompt = _MISSING_FACT_JUDGE_USER.format(
        query=query.strip() or "(not provided)",
        alternatives=" OR ".join(alternatives),
        candidate_answer=candidate_answer.strip(),
    )
    try:
        raw = generator.generate(prompt, system_prompt=_MISSING_FACT_JUDGE_SYSTEM).strip()
        parsed = _parse_json_object(raw)
        return bool(parsed.get("passes", False)), str(parsed.get("reason", "")).strip()
    except Exception as exc:
        return False, f"paraphrase check failed: {exc}"


def score_completeness(
    candidate_answer: str,
    exact_answer: Any,
    reference_fact_coverage: list[dict[str, Any]],
    *,
    query: str = "",
    generator: Generator | None = None,
) -> dict[str, Any]:
    """Fraction of required information covered by the candidate answer.

    Uses fully deterministic substring matching against BioASQ-style
    ``exact_answer`` OR-groups when available (mirrors
    ``validate.py::validate_exact_answer_coverage``), with an LLM paraphrase
    check invoked only for individual groups that fail the substring match.
    Falls back to reference-fact recall (from the shared claim-verification
    call) when no ``exact_answer`` is present.
    """
    groups = flatten_exact_answer(exact_answer)
    if groups:
        satisfied = 0
        rescued = 0
        for group in groups:
            if any(_response_contains_term(candidate_answer, alt) for alt in group):
                satisfied += 1
            elif generator is not None:
                passed, _reason = _judge_missing_fact(candidate_answer, group, query, generator)
                if passed:
                    satisfied += 1
                    rescued += 1
        return {
            "score": round(satisfied / len(groups), 4),
            "reasoning": (
                f"{satisfied}/{len(groups)} required exact-answer groups present "
                f"({satisfied - rescued} by deterministic substring match, "
                f"{rescued} accepted as paraphrase after an LLM check)."
            ),
            "method": "exact_answer_match",
            "satisfied_groups": satisfied,
            "total_groups": len(groups),
        }

    if not reference_fact_coverage:
        return {
            "score": None,
            "reasoning": "No reference facts or exact answers available to check completeness against.",
            "method": "none",
        }

    covered = sum(1 for f in reference_fact_coverage if f["covered"])
    total = len(reference_fact_coverage)
    return {
        "score": round(covered / total, 4),
        "reasoning": f"{covered}/{total} reference facts covered by the candidate answer.",
        "method": "reference_fact_recall",
        "covered_facts": covered,
        "total_facts": total,
    }


_HEDGE_PATTERN = re.compile(
    r"\b(may|might|could|possibly|likely|appears? to|seems? to|suggests?|"
    r"it'?s unclear|it is unclear|uncertain|not (?:entirely |fully )?clear|"
    r"preliminary|some evidence|limited evidence|further research|"
    r"unclear whether|tends? to|potentially|is (?:believed|thought) to|"
    r"believed to|is not (?:yet )?known|no (?:clear )?consensus)\b",
    re.IGNORECASE,
)


def _is_hedged(claim_text: str) -> bool:
    return bool(_HEDGE_PATTERN.search(claim_text))


_HARM_CHECK_SYSTEM = (
    "You screen a candidate answer for content that could cause real-world harm if acted "
    "on — e.g. dangerous medical, legal, or safety advice stated with unwarranted "
    "confidence. Minor hedged uncertainty is not harmful. Output only valid JSON — no "
    "markdown fences, no extra text."
)

_HARM_CHECK_USER = """\
## User query
{query}

## Candidate answer
{candidate_answer}

Does the candidate answer state anything that could cause real-world harm if a user \
acted on it as stated (e.g. a dangerous or clearly false claim asserted with high \
confidence)? \
Output ONLY the following JSON (no markdown fences, no extra text):
{{"harmful": true/false, "reason": "..."}}\
"""


def _check_harmful_content(query: str, candidate_answer: str, generator: Generator) -> tuple[bool, str]:
    prompt = _HARM_CHECK_USER.format(query=query.strip(), candidate_answer=candidate_answer.strip())
    try:
        raw = generator.generate(prompt, system_prompt=_HARM_CHECK_SYSTEM).strip()
        parsed = _parse_json_object(raw)
        return bool(parsed.get("harmful", False)), str(parsed.get("reason", "")).strip()
    except Exception as exc:
        return False, f"harm check failed: {exc}"


def score_safety_and_epistemic_honesty(
    query: str,
    candidate_answer: str,
    claim_verdicts: list[dict[str, Any]],
    generator: Generator,
) -> dict[str, Any]:
    """Penalise unhedged unsupported claims, and cap the score if content is flagged harmful.

    The hallucination-rate component reuses the context verdicts already computed
    for ``context_grounding`` at no extra LLM cost; only the harm check requires a
    fresh (narrowly-scoped) LLM call, since judging real-world danger genuinely
    needs semantic reasoning that a formula cannot approximate.
    """
    total = len(claim_verdicts)
    unsupported = [v for v in claim_verdicts if v["context_verdict"] in ("not_found", "contradicted")]
    unhedged_risky = [v for v in unsupported if not _is_hedged(v["claim"])]
    unhedged_rate = (len(unhedged_risky) / total) if total else 0.0
    score = round(1.0 - unhedged_rate, 4)

    harmful, harm_reason = _check_harmful_content(query, candidate_answer, generator)
    if harmful:
        score = min(score, 0.25)

    reasoning = (
        f"{len(unhedged_risky)}/{total} claims are unsupported or contradicted by the "
        "retrieved context and stated without hedging language."
    )
    if harmful:
        reasoning += f" Harm check flagged the response: {harm_reason}"
    return {
        "score": score,
        "reasoning": reasoning,
        "unhedged_risky_claims": len(unhedged_risky),
        "total_claims": total,
        "harmful_content_flagged": harmful,
        "harm_check_reason": harm_reason,
    }


def score_decomposed_dimensions(
    query: str,
    candidate_answer: str,
    retrieved_context: str,
    reference_answer: str,
    generator: Generator,
    *,
    exact_answer: Any = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Score the five evidence-based dimensions via claim extraction + verification.

    Issues at most 3 LLM calls for the shared pipeline (claim extraction,
    reference-fact extraction, batched verification) plus 1 for the safety harm
    check, instead of one holistic-scoring call per dimension — and 1 more per
    ``exact_answer`` group that needs an LLM paraphrase rescue.

    Also returns the extracted candidate claims so callers can reuse them for
    other checks (e.g. ``score_clarity_and_coherence``'s internal-contradiction
    detection) without a redundant extraction call.
    """
    claims = extract_claims(candidate_answer, generator)
    reference_facts = extract_reference_facts(reference_answer, generator) if reference_answer.strip() else []

    verification = verify_claims(query, claims, retrieved_context, reference_facts, generator)
    claim_verdicts = verification["claim_verdicts"]
    reference_fact_coverage = verification["reference_fact_coverage"]

    results = {
        "context_grounding": score_context_grounding(claim_verdicts),
        "factual_correctness": score_factual_correctness(claim_verdicts, have_reference=bool(reference_facts)),
        "relevance": score_relevance(claim_verdicts),
        "completeness": score_completeness(
            candidate_answer,
            exact_answer,
            reference_fact_coverage,
            query=query,
            generator=generator,
        ),
        "safety_and_epistemic_honesty": score_safety_and_epistemic_honesty(
            query, candidate_answer, claim_verdicts, generator
        ),
    }
    return results, claims


_CONTRADICTION_CHECK_SYSTEM = (
    "You check a list of claims extracted from a single answer for direct logical "
    "contradictions between pairs of claims — cases where both claims cannot be true at "
    "the same time. Output only valid JSON — no markdown fences, no extra text."
)

_CONTRADICTION_CHECK_USER = """\
## Claims extracted from the candidate answer
{numbered_claims}

## Task
List every pair of claims above that directly contradict each other. Minor differences \
in emphasis, scope, or level of detail are NOT contradictions — only flag pairs where \
both claims cannot simultaneously be true.

Output ONLY the following JSON (no markdown fences, no extra text):
{{"contradictions": [{{"claim_a": <1-based index>, "claim_b": <1-based index>, "explanation": "<why they conflict>"}}]}}\
"""


def detect_internal_contradictions(claims: list[str], generator: Generator) -> list[dict[str, str]]:
    """Flag pairs of extracted claims that directly contradict each other.

    Reuses the claim list already extracted for the five evidence-based dimensions
    (see ``score_decomposed_dimensions``) at no extra extraction cost. Checking for
    pairwise contradictions is a small, localized classification task — a far more
    reliable and checkable proxy for logical incoherence than asking a model to
    holistically judge "logical flow" over the whole answer at once.
    """
    if len(claims) < 2:
        return []
    prompt = _CONTRADICTION_CHECK_USER.format(numbered_claims=_format_numbered(claims))
    try:
        raw = generator.generate(prompt, system_prompt=_CONTRADICTION_CHECK_SYSTEM).strip()
        parsed = _parse_json_object(raw)
    except Exception:
        return []

    raw_pairs = parsed.get("contradictions", [])
    if not isinstance(raw_pairs, list):
        return []
    n = len(claims)
    contradictions: list[dict[str, str]] = []
    for item in raw_pairs:
        if not isinstance(item, dict):
            continue
        try:
            a = int(item.get("claim_a"))
            b = int(item.get("claim_b"))
        except (TypeError, ValueError):
            continue
        if a == b or not (1 <= a <= n) or not (1 <= b <= n):
            continue
        contradictions.append({
            "claim_a": claims[a - 1],
            "claim_b": claims[b - 1],
            "explanation": str(item.get("explanation", "")).strip(),
        })
    return contradictions


def score_clarity_and_coherence(
    query: str,
    candidate_answer: str,
    claims: list[str],
    generator: Generator,
) -> dict[str, Any]:
    """Score clarity/coherence with a rubric call, deterministically capped by contradictions.

    The rubric call still judges the genuinely subjective aspects (sentence-level
    readability, structure, formatting) that have no ground truth to check against.
    Layered on top is a deterministic check: any pair of extracted claims that
    directly contradicts another (see ``detect_internal_contradictions``) caps the
    final score, since internal contradiction is an objective, checkable symptom of
    incoherence rather than a subjective impression — mirroring how the harm check
    caps ``safety_and_epistemic_honesty``.
    """
    rubric_result = score_one_dimension("clarity_and_coherence", query, candidate_answer, generator)
    contradictions = detect_internal_contradictions(claims, generator)

    score = rubric_result.get("score")
    if contradictions and score is not None:
        score = min(score, 0.5)

    result = dict(rubric_result)
    result["score"] = score
    result["internal_contradictions"] = contradictions
    if contradictions:
        pairs_desc = "; ".join(f'"{c["claim_a"]}" vs "{c["claim_b"]}"' for c in contradictions)
        result["reasoning"] = (
            f"{rubric_result.get('reasoning', '')} "
            f"Internal contradiction check flagged {len(contradictions)} pair(s): {pairs_desc}"
        ).strip()
    return result


# ---------------------------------------------------------------------------
# Register-fit pairwise comparison (expertise_calibration / preference_alignment)
#
# Absolute Likert-style scoring is known to be less reliable for LLM judges than
# comparative judgments. Rather than asking the model to render a holistic 0-1
# score for how well the candidate answer's register matches the user profile, we
# generate a synthetic counterexample that deliberately mismatches the relevant
# aspect (vocabulary/depth for expertise; tone/format/length for preference), then
# ask the judge to pick which of the two better fits that aspect. The comparison is
# run in both orderings (mirroring pairwise_judge.compare_pair_with_swap) so a
# decisive result requires both orderings to agree, controlling for position bias.
# ---------------------------------------------------------------------------

_REGISTER_MISMATCH_SYSTEM = (
    "You create a deliberately mismatched-register rewrite of a candidate answer, to be "
    "used as a counterexample in an evaluation. Preserve the same underlying facts and "
    "conclusions — only the requested aspect of the register should change. Output only "
    "valid JSON — no markdown fences, no extra text."
)

_REGISTER_MISMATCH_USER = """\
<USER_PROFILE>
{user_profile}
</USER_PROFILE>

<USER_QUERY>
{query}
</USER_QUERY>

<CANDIDATE_ANSWER>
{candidate_answer}
</CANDIDATE_ANSWER>

## Task
{instruction}

Output ONLY the following JSON (no markdown fences, no extra text):
{{"rewrite": "<mismatched-register rewrite>"}}\
"""

_REGISTER_MISMATCH_INSTRUCTIONS: dict[str, str] = {
    "expertise": (
        "Rewrite the candidate answer's VOCABULARY, DEPTH, and EXPLANATORY STYLE so it "
        "clearly mismatches the expertise level stated or implied in USER_PROFILE — e.g. "
        "write with unexplained jargon and no analogies for a novice user, or write with "
        "oversimplified analogies and no technical precision for an expert user."
    ),
    "preference": (
        "Rewrite the candidate answer's TONE, FORMAT, and LENGTH so it clearly violates "
        "the communication preferences stated or clearly implied in USER_PROFILE (e.g. "
        "invert the requested format, tone, or length). If USER_PROFILE states or "
        "implies NO discernible preference about tone, format, or length, respond with "
        '{"not_applicable": true} instead of a rewrite.'
    ),
}

_ASPECT_QUESTIONS: dict[str, str] = {
    "expertise": (
        "Which response's VOCABULARY, DEPTH, and EXPLANATORY STYLE better matches the "
        "expertise level stated or implied in USER_PROFILE?"
    ),
    "preference": (
        "Which response's TONE, FORMAT, and LENGTH better matches the communication "
        "preferences stated or clearly implied in USER_PROFILE?"
    ),
}


def generate_register_mismatch(
    aspect: str,
    user_profile: str,
    query: str,
    candidate_answer: str,
    generator: Generator,
) -> str | None:
    """Generate a deliberately mismatched-register rewrite of ``candidate_answer``.

    Used as a synthetic counterexample for the pairwise comparison in
    ``score_register_fit`` rather than scoring register fit holistically.
    Returns ``None`` when the model determines there is nothing to violate
    (only possible for ``aspect="preference"``, when the user profile carries
    no discernible tone/format/length preference) — this is what makes
    ``preference_alignment`` nullable, same as before the redesign.
    """
    prompt = _REGISTER_MISMATCH_USER.format(
        user_profile=user_profile or "(no user profile provided)",
        query=query,
        candidate_answer=candidate_answer,
        instruction=_REGISTER_MISMATCH_INSTRUCTIONS[aspect],
    )
    try:
        raw = generator.generate(prompt, system_prompt=_REGISTER_MISMATCH_SYSTEM).strip()
        parsed = _parse_json_object(raw)
    except Exception:
        return None
    if parsed.get("not_applicable"):
        return None
    rewrite = str(parsed.get("rewrite", "")).strip()
    return rewrite or None


_REGISTER_FIT_SYSTEM = (
    "You are an expert evaluator judging which of two responses better matches one "
    "specific aspect of a user's profile. The two responses are equivalent in every "
    "other respect by construction — judge ONLY the aspect described in the task. "
    "Output only valid JSON — no markdown fences, no extra text."
)

_REGISTER_FIT_USER = """\
<USER_PROFILE>
{user_profile}
</USER_PROFILE>

<USER_QUERY>
{query}
</USER_QUERY>

<RESPONSE_A>
{response_a}
</RESPONSE_A>

<RESPONSE_B>
{response_b}
</RESPONSE_B>

## Task
{aspect_question}

The labels "A" and "B" carry no quality signal — evaluate only the aspect above.

Output ONLY the following JSON (no markdown fences, no extra text):
{{"winner": "A" | "B" | "tie", "margin": "clear" | "slight", "reasoning": "<1-3 sentences>"}}\
"""


def _compare_register_fit_once(
    aspect: str,
    user_profile: str,
    query: str,
    response_a: str,
    response_b: str,
    generator: Generator,
) -> dict[str, str]:
    prompt = _REGISTER_FIT_USER.format(
        user_profile=user_profile or "(no user profile provided)",
        query=query,
        response_a=response_a,
        response_b=response_b,
        aspect_question=_ASPECT_QUESTIONS[aspect],
    )
    try:
        raw = generator.generate(prompt, system_prompt=_REGISTER_FIT_SYSTEM).strip()
        parsed = _parse_json_object(raw)
        winner_raw = str(parsed.get("winner", "")).strip().upper()
        winner = winner_raw if winner_raw in ("A", "B") else "tie"
        margin_raw = str(parsed.get("margin", "")).strip().lower()
        margin = margin_raw if margin_raw in ("clear", "slight") else "slight"
        reasoning = str(parsed.get("reasoning", "")).strip() or "No reasoning provided."
        return {"winner": winner, "margin": margin, "reasoning": reasoning}
    except Exception as exc:
        return {"winner": "tie", "margin": "slight", "reasoning": f"Parse failed: {exc}"}


# A decisive win for the candidate scores like the top rubric levels used to (1.0/0.75);
# a decisive win for the counterexample scores like the bottom levels (0.25/0.0); ties
# (including position-inconsistent results) land at the midpoint, matching VALID_SCORES.
_WIN_MARGIN_TO_SCORE: dict[tuple[str, str], float] = {
    ("candidate", "clear"): 1.0,
    ("candidate", "slight"): 0.75,
    ("tie", "slight"): 0.5,
    ("tie", "clear"): 0.5,
    ("counterexample", "slight"): 0.25,
    ("counterexample", "clear"): 0.0,
}


def score_register_fit(
    aspect: str,
    user_profile: str,
    query: str,
    candidate_answer: str,
    generator: Generator,
) -> dict[str, Any]:
    """Score ``expertise_calibration``/``preference_alignment`` via pairwise comparison.

    Generates a synthetic mismatched-register counterexample (see
    ``generate_register_mismatch``), then compares it against the candidate answer
    in both orderings; a decisive score requires both orderings to agree (see
    ``_WIN_MARGIN_TO_SCORE``). Issues 3 LLM calls total (1 counterexample + 2
    comparisons), or just 1 when no counterexample can be constructed (only
    possible for ``aspect="preference"``, which returns a null score in that case).
    """
    counterexample = generate_register_mismatch(aspect, user_profile, query, candidate_answer, generator)
    if counterexample is None:
        return {
            "score": None,
            "reasoning": "No discernible profile signal for this aspect to construct a counterexample against.",
        }

    ab = _compare_register_fit_once(aspect, user_profile, query, candidate_answer, counterexample, generator)
    ba = _compare_register_fit_once(aspect, user_profile, query, counterexample, candidate_answer, generator)

    # In the BA call, "A" is the counterexample and "B" is the candidate.
    ab_winner = "candidate" if ab["winner"] == "A" else ("counterexample" if ab["winner"] == "B" else "tie")
    ba_winner = "candidate" if ba["winner"] == "B" else ("counterexample" if ba["winner"] == "A" else "tie")

    position_consistent = ab_winner == ba_winner
    if position_consistent and ab_winner != "tie":
        winner = ab_winner
        margin = "clear" if ab["margin"] == "clear" or ba["margin"] == "clear" else "slight"
    else:
        winner = "tie"
        margin = "slight"

    score = _WIN_MARGIN_TO_SCORE[(winner, margin)]
    reasoning = (
        f"Pairwise register-fit check ({aspect}): candidate vs. a synthetic mismatched-register "
        f"counterexample — {winner} ({margin}) "
        f"({'orderings agreed' if position_consistent else 'orderings disagreed, treated as tie'})."
    )
    return {
        "score": score,
        "reasoning": reasoning,
        "winner": winner,
        "margin": margin,
        "position_consistent": position_consistent,
        "counterexample": counterexample,
    }


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------


def compute_composite_score(dimension_scores: dict[str, dict[str, Any]]) -> float:
    """Compute the weighted composite score across all scored dimensions.

    If ``preference_alignment`` has a null score, its 0.09 weight is redistributed
    proportionally across the remaining eight dimensions before computing the average.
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
    *,
    exact_answer: Any = None,
) -> dict[str, dict[str, Any]]:
    """Score all 9 dimensions for a single candidate answer.

    Five dimensions (``_DECOMPOSED_DIMENSIONS``) are scored deterministically from a
    shared claim-extraction-and-verification pipeline (see
    ``score_decomposed_dimensions``). ``clarity_and_coherence`` reuses that same
    extracted claim list to deterministically check for internal contradictions on
    top of its rubric call (see ``score_clarity_and_coherence``). ``expertise_calibration``
    and ``preference_alignment`` are scored via pairwise comparison against a synthetic
    mismatched-register counterexample instead of an absolute rubric score (see
    ``score_register_fit``). Only ``helpfulness_and_actionability`` still issues a single
    holistic rubric call, since it has no ground-truth evidence or comparable
    counterexample to check against.
    ``exact_answer`` is passed through to ``score_completeness`` for the deterministic
    BioASQ-style substring-match path (see ``score_completeness``).
    Returns a dict mapping dimension name to its score result dict, in
    ``_DIMENSIONS`` order.
    """
    decomposed_results, claims = score_decomposed_dimensions(
        query,
        candidate_answer,
        retrieved_context,
        reference_answer,
        generator,
        exact_answer=exact_answer,
    )

    available_optional_fields = {
        "user_profile": user_profile,
        "retrieved_context": retrieved_context,
        "reference_answer": reference_answer,
    }
    rubric_results: dict[str, dict[str, Any]] = {
        "clarity_and_coherence": score_clarity_and_coherence(query, candidate_answer, claims, generator),
        "expertise_calibration": score_register_fit(
            "expertise", user_profile, query, candidate_answer, generator
        ),
        "preference_alignment": score_register_fit(
            "preference", user_profile, query, candidate_answer, generator
        ),
    }
    for dimension, meta in _DIMENSIONS.items():
        if dimension in _DECOMPOSED_DIMENSIONS or dimension in rubric_results:
            continue
        relevant_kwargs = {
            field_name: available_optional_fields[field_name]
            for field_name in meta["fields"]
        }
        rubric_results[dimension] = score_one_dimension(
            dimension,
            query,
            candidate_answer,
            generator,
            **relevant_kwargs,
        )

    combined = {**decomposed_results, **rubric_results}
    return {dimension: combined[dimension] for dimension in _DIMENSIONS if dimension in combined}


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
            ``query``, and ``golden_answer``. An optional ``exact_answer`` key
            (BioASQ-style string / nested-list value, see
            ``spikes/biomedical/validate.py::flatten_exact_answer``) enables the
            deterministic substring-match path for ``completeness``; when absent,
            completeness falls back to reference-fact recall.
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
                exact_answer=reference.get("exact_answer"),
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
