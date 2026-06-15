"""Golden/hallucinated answer extraction and answer-correctness scoring."""

from __future__ import annotations

import math
import re
import string
from typing import Any, Protocol


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


_GOLDEN_ANSWER_PROMPT = """\
You are evaluating answers to finance questions.

## Question
{question}

## Reference Response
{response}

## Task
Extract a concise golden answer to the question based on the reference response.
State only the correct factual content, without hedging or filler.

Return ONLY the golden answer text, with no preamble or quotes.
"""

_HALLUCINATED_ANSWER_PROMPT = """\
You are creating evaluation data for a finance QA system.

## Question
{question}

## Golden Answer (correct - do NOT repeat or closely paraphrase this)
{golden_answer}

## Task
Write a plausible but factually incorrect answer that an LLM might hallucinate for this question.
The answer should sound confident and on-topic, but be wrong in a meaningful way.

Return ONLY the hallucinated answer text, with no preamble or quotes.
"""

_ARTICLES = {"a", "an", "the"}
_YES_WORDS = {"yes", "true", "correct"}
_NO_WORDS = {"no", "false", "incorrect", "not"}
_UP_WORDS = {
    "above",
    "appreciate",
    "appreciated",
    "appreciates",
    "gain",
    "gained",
    "gains",
    "grew",
    "growth",
    "higher",
    "increase",
    "increased",
    "increases",
    "increasing",
    "outperform",
    "outperformed",
    "positive",
    "profit",
    "profitable",
    "rise",
    "rises",
    "rising",
    "rose",
    "up",
}
_DOWN_WORDS = {
    "below",
    "decline",
    "declined",
    "declines",
    "decrease",
    "decreased",
    "decreases",
    "decreasing",
    "down",
    "drop",
    "dropped",
    "drops",
    "fall",
    "falling",
    "fell",
    "loss",
    "losses",
    "lower",
    "negative",
    "underperform",
    "underperformed",
}
_MONTHS = (
    "jan(?:uary)?",
    "feb(?:ruary)?",
    "mar(?:ch)?",
    "apr(?:il)?",
    "may",
    "jun(?:e)?",
    "jul(?:y)?",
    "aug(?:ust)?",
    "sep(?:tember)?",
    "oct(?:ober)?",
    "nov(?:ember)?",
    "dec(?:ember)?",
)
_NUMBER_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])
    (?P<prefix>[$\u20ac\u00a3])?
    (?P<number>
        -?
        (?:
            \d{1,3}(?:,\d{3})+
            |
            \d+
        )
        (?:\.\d+)?
    )
    \s*
    (?P<suffix>%|bps?|basis\s+points?|[kmbt]|million|billion|trillion)?
    (?![A-Za-z0-9])
    """,
    re.IGNORECASE | re.VERBOSE,
)
_DATE_RE = re.compile(
    rf"\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|(?:{'|'.join(_MONTHS)})\.?\s+"
    rf"\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})\b",
    re.IGNORECASE,
)
_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])\$?[A-Z]{1,5}(?:\.[A-Z])?(?![A-Za-z0-9])")


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(x * x for x in left))
    norm_right = math.sqrt(sum(y * y for y in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(max(value, lower), upper)


def normalize_text(text: str) -> str:
    """Normalize text for lexical answer matching."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def tokenize_answer(text: str) -> list[str]:
    """Tokenize text with light SQuAD-style normalization."""
    normalized = normalize_text(text)
    return [token for token in normalized.split() if token not in _ARTICLES]


def f1_score(reference_items: list[str], candidate_items: list[str]) -> float:
    """Compute multiset F1 for normalized tokens or facts."""
    if not reference_items and not candidate_items:
        return 1.0
    if not reference_items or not candidate_items:
        return 0.0

    candidate_counts: dict[str, int] = {}
    for item in candidate_items:
        candidate_counts[item] = candidate_counts.get(item, 0) + 1

    overlap = 0
    for item in reference_items:
        count = candidate_counts.get(item, 0)
        if count:
            overlap += 1
            candidate_counts[item] = count - 1

    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_items)
    recall = overlap / len(reference_items)
    return 2 * precision * recall / (precision + recall)


def token_f1(reference: str, candidate: str) -> float:
    """Compute normalized token F1 between a golden and generated answer."""
    return f1_score(tokenize_answer(reference), tokenize_answer(candidate))


def normalize_number_match(match: re.Match[str]) -> str:
    """Normalize numeric facts while preserving finance-relevant units."""
    raw_number = match.group("number").replace(",", "")
    try:
        number = float(raw_number)
    except ValueError:
        number_text = raw_number
    else:
        number_text = f"{number:.6f}".rstrip("0").rstrip(".")

    prefix = match.group("prefix") or ""
    suffix = (match.group("suffix") or "").lower().replace(" ", "_")
    suffix_aliases = {
        "basis_points": "bp",
        "bps": "bp",
        "bp": "bp",
        "million": "m",
        "billion": "b",
        "trillion": "t",
    }
    suffix = suffix_aliases.get(suffix, suffix)
    return f"{prefix}{number_text}{suffix}"


def extract_numbers(text: str) -> list[str]:
    """Extract normalized numbers, percentages, currencies, and magnitudes."""
    return [normalize_number_match(match) for match in _NUMBER_RE.finditer(text)]


def extract_dates(text: str) -> list[str]:
    """Extract date-like facts."""
    return [normalize_text(match.group(0)) for match in _DATE_RE.finditer(text)]


def extract_tickers(text: str) -> list[str]:
    """Extract likely ticker symbols while avoiding common English acronyms."""
    stopwords = {
        "A",
        "AI",
        "AM",
        "APR",
        "AUG",
        "CEO",
        "CFO",
        "DEC",
        "EPS",
        "ETF",
        "FEB",
        "GDP",
        "IPO",
        "IRS",
        "JAN",
        "JUL",
        "JUN",
        "LLC",
        "MAR",
        "MAY",
        "NOV",
        "OCT",
        "PM",
        "Q",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "SEC",
        "SEP",
        "US",
        "USA",
        "USD",
        "YOY",
    }
    tickers = []
    for match in _TICKER_RE.finditer(text):
        ticker = match.group(0).removeprefix("$").upper()
        if ticker not in stopwords:
            tickers.append(ticker)
    return tickers


def extract_key_phrases(text: str) -> list[str]:
    """Extract lightweight named-entity-like phrases from answer text."""
    phrases = re.findall(
        r"\b[A-Z][A-Za-z&.-]*(?:\s+[A-Z][A-Za-z&.-]*){0,3}",
        text,
    )
    normalized = []
    for phrase in phrases:
        clean = normalize_text(phrase)
        if clean and clean not in _ARTICLES:
            normalized.append(clean)
    return normalized


def extract_polarity(text: str) -> str | None:
    tokens = set(tokenize_answer(text))
    has_yes = bool(tokens & _YES_WORDS)
    has_no = bool(tokens & _NO_WORDS)
    if has_yes == has_no:
        return None
    return "yes" if has_yes else "no"


def extract_direction(text: str) -> str | None:
    tokens = set(tokenize_answer(text))
    has_up = bool(tokens & _UP_WORDS)
    has_down = bool(tokens & _DOWN_WORDS)
    if has_up == has_down:
        return None
    return "up" if has_up else "down"


def score_fact_overlap(reference: str, candidate: str) -> dict[str, Any]:
    """Score overlap for facts embeddings often blur together."""
    reference_facts = {
        "numbers": extract_numbers(reference),
        "dates": extract_dates(reference),
        "tickers": extract_tickers(reference),
        "key_phrases": extract_key_phrases(reference),
    }
    candidate_facts = {
        "numbers": extract_numbers(candidate),
        "dates": extract_dates(candidate),
        "tickers": extract_tickers(candidate),
        "key_phrases": extract_key_phrases(candidate),
    }

    category_scores = {
        category: f1_score(reference_values, candidate_facts[category])
        for category, reference_values in reference_facts.items()
    }
    weights = {
        "numbers": 0.45,
        "dates": 0.20,
        "tickers": 0.20,
        "key_phrases": 0.15,
    }
    active_weights = {
        category: weight
        for category, weight in weights.items()
        if reference_facts[category]
    }
    weight_total = sum(active_weights.values())
    weighted_score = (
        sum(
            active_weights[category] * category_scores[category]
            for category in active_weights
        )
        / weight_total
        if weight_total
        else 1.0
    )

    reference_all = [
        fact
        for values in reference_facts.values()
        for fact in values
    ]
    candidate_all = [
        fact
        for values in candidate_facts.values()
        for fact in values
    ]

    return {
        "score": weighted_score if reference_all else 1.0,
        "category_scores": category_scores,
        "reference_facts": reference_facts,
        "candidate_facts": candidate_facts,
        "missing_golden_facts": sorted(set(reference_all) - set(candidate_all)),
        "unsupported_generated_facts": sorted(set(candidate_all) - set(reference_all)),
    }


def score_contradiction(reference: str, candidate: str) -> dict[str, Any]:
    """Estimate answer contradiction from numeric, polarity, and direction clashes."""
    reasons = []

    reference_numbers = set(extract_numbers(reference))
    candidate_numbers = set(extract_numbers(candidate))
    if reference_numbers and candidate_numbers and reference_numbers.isdisjoint(candidate_numbers):
        reasons.append("numeric_mismatch")

    reference_polarity = extract_polarity(reference)
    candidate_polarity = extract_polarity(candidate)
    if reference_polarity and candidate_polarity and reference_polarity != candidate_polarity:
        reasons.append("polarity_mismatch")

    reference_direction = extract_direction(reference)
    candidate_direction = extract_direction(candidate)
    if reference_direction and candidate_direction and reference_direction != candidate_direction:
        reasons.append("direction_mismatch")

    score = clamp(0.35 * len(reasons))
    return {"score": score, "reasons": reasons}


def score_answer_correctness(
    golden_answer: str,
    generated_answer: str,
    similarity_to_golden: float,
) -> dict[str, Any]:
    """Combine lexical, fact, semantic, and contradiction signals."""
    lexical_score = token_f1(golden_answer, generated_answer)
    fact_overlap = score_fact_overlap(golden_answer, generated_answer)
    contradiction = score_contradiction(golden_answer, generated_answer)
    semantic_score = clamp((similarity_to_golden + 1.0) / 2.0)
    raw_score = (
        0.35 * fact_overlap["score"]
        + 0.25 * lexical_score
        + 0.25 * semantic_score
        + 0.15 * (1.0 - contradiction["score"])
    )
    correctness_estimate = clamp(raw_score - 0.25 * contradiction["score"])

    return {
        "correctness_estimate": correctness_estimate,
        "token_f1_to_golden": lexical_score,
        "answer_unit_overlap": fact_overlap,
        "semantic_pair_score": semantic_score,
        "contradiction": contradiction,
    }


def extract_golden_answer(
    question: str,
    response: str,
    generator: Generator,
) -> str:
    """Distill a concise correct answer from the reference response."""
    prompt = _GOLDEN_ANSWER_PROMPT.format(question=question, response=response)
    return generator.generate(prompt).strip()


def extract_hallucinated_answer(
    question: str,
    golden_answer: str,
    generator: Generator,
) -> str:
    """Generate a plausible but incorrect answer for similarity baselining."""
    prompt = _HALLUCINATED_ANSWER_PROMPT.format(
        question=question,
        golden_answer=golden_answer,
    )
    return generator.generate(prompt).strip()


def extract_reference_answers(
    conversation_history: list[dict[str, str]],
    generator: Generator,
) -> list[dict[str, str]]:
    """Extract golden and hallucinated answers for each conversation turn."""
    reference_answers: list[dict[str, str]] = []
    for turn in conversation_history:
        golden_answer = extract_golden_answer(
            turn["query"],
            turn["response"],
            generator,
        )
        hallucinated_answer = extract_hallucinated_answer(
            turn["query"],
            golden_answer,
            generator,
        )
        reference_answers.append({
            "turn_id": turn["turn_id"],
            "query": turn["query"],
            "original_response": turn["response"],
            "golden_answer": golden_answer,
            "hallucinated_answer": hallucinated_answer,
        })
    return reference_answers


def score_generated_answers(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    embedder: Embedder,
) -> list[dict[str, Any]]:
    """Score generated answers with fact-aware correctness estimates."""
    turn_scores: list[dict[str, Any]] = []

    for index, reference in enumerate(reference_answers):
        golden_embedding = embedder.embed_query(reference["golden_answer"])
        reference_embedding = embedder.embed_query(reference["original_response"])
        hallucinated_embedding = embedder.embed_query(reference["hallucinated_answer"])
        golden_to_reference_similarity = cosine_similarity(
            golden_embedding,
            reference_embedding,
        )
        golden_to_hallucinated_similarity = cosine_similarity(
            golden_embedding,
            hallucinated_embedding,
        )

        prompt_scores: dict[str, dict[str, Any]] = {}
        for prompt_name, answers in generated_answers.items():
            generated_answer = answers[index]
            generated_embedding = embedder.embed_query(generated_answer)
            similarity_to_golden = cosine_similarity(generated_embedding, golden_embedding)
            correctness_scores = score_answer_correctness(
                reference["golden_answer"],
                generated_answer,
                similarity_to_golden,
            )

            prompt_scores[prompt_name] = {
                "answer": generated_answer,
                "similarity_to_golden": similarity_to_golden,
                **correctness_scores,
                "surpasses_hallucinated": (
                    similarity_to_golden > golden_to_hallucinated_similarity
                ),
                "surpasses_reference": (
                    similarity_to_golden > golden_to_reference_similarity
                ),
            }

        turn_scores.append({
            **reference,
            "golden_to_reference_similarity": golden_to_reference_similarity,
            "golden_to_hallucinated_similarity": golden_to_hallucinated_similarity,
            "metric_notes": {
                "correctness_estimate": (
                    "Composite rough estimate using fact overlap, token F1, "
                    "embedding similarity, and heuristic contradiction penalties."
                ),
                "embedding_baselines": (
                    "Retained for comparison only; these measure topical similarity "
                    "more than factual correctness."
                ),
            },
            "generated_answer_scores": prompt_scores,
        })

    return turn_scores
