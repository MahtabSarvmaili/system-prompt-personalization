"""Golden/hallucinated answer extraction and answer-quality scoring."""

from __future__ import annotations

import math
import json
import re
from typing import Any, Literal, Protocol


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


AnswerMetric = Literal["none", "bertscore", "embedding_cosine"]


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

## Golden Answer (correct — do NOT repeat or closely paraphrase this)
{golden_answer}

## Task
Write a plausible but factually incorrect answer that an LLM might hallucinate for this question.
The answer should sound confident and on-topic, but be wrong in a meaningful way.

Return ONLY the hallucinated answer text, with no preamble or quotes.
"""

_JUDGE_SCORE_PROMPT = """\
You are an impartial evaluator scoring candidate answers to a finance question.

## Question
{question}

## Golden Answer
{golden_answer}

## Candidate Answers
{candidate_answers}

## Task
For each candidate index, assign a real-valued score between 0 and 1 indicating how
well the candidate answers the question using the golden answer as the factual reference.

Evaluation criteria (in order):
1. Factual agreement with the golden answer.
2. Completeness: includes the important information needed to answer the question.
3. Directness: answers the user's question without irrelevant or evasive content.
4. Clarity: is understandable and appropriately specific.

Rules:
- Return ONLY a JSON object.
- Output JSON schema exactly:
{{
  "scores": [
    {{"index": 0, "score": 0.85}},
    {{"index": 1, "score": 0.30}}
  ]
}}
- The scores array must contain exactly {candidate_count} entries.
- Each entry's `index` must be an integer from 0 to candidate_count - 1 and appear exactly once.
- Do not include any keys other than `index` and `score`.
- Do not use markdown fences.
- Do not use smart quotes or any extra formatting.
"""

_JUDGE_REPAIR_PROMPT = """\
You are fixing a malformed JSON response from an answer-scoring evaluator.

## Question
{question}

## Golden Answer
{golden_answer}

## Candidate Answers
{candidate_answers}

## Parse Error
{parse_error}

## Malformed Response
{raw_response}

## Task
Repair the malformed response so it is valid JSON that matches this exact schema:
{{
  "scores": [
    {{"index": 0, "score": 0.85}},
    {{"index": 1, "score": 0.30}}
  ]
}}

Rules:
- The scores array must contain exactly {candidate_count} entries.
- Each entry's `index` must be an integer from 0 to candidate_count - 1 and appear exactly once.
- Use the candidate index values; do not invent other indices.
- Do not include any keys other than `index` and `score`.
- Return ONLY the repaired JSON object, with no preamble, markdown fences, or commentary.
"""

_JUDGE_REASON_PROMPT = """\
You are explaining scores assigned to candidate answers for a finance question.

## Question
{question}

## Golden Answer
{golden_answer}

## Scored Candidate Answers
{scored_candidate_answers}

## Task
For each candidate index, write a brief reason that justifies the assigned score.
The scores are fixed; do not change them.

Rules:
- Return ONLY a JSON object.
- Output JSON schema exactly — an ordered array of plain strings, one per candidate in index order:
{{
  "reasons": [
    "brief reason for candidate 0",
    "brief reason for candidate 1"
  ]
}}
- The reasons array must contain exactly {candidate_count} strings, in candidate index order (0 to candidate_count - 1).
- Each reason must be at most 20 words.
- Do not use single quotes or double quotes inside reason text.
- Do not use markdown fences.
"""


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(x * x for x in left))
    norm_right = math.sqrt(sum(y * y for y in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


def resolve_bertscore_device(device: str) -> str:
    """Resolve the requested BERTScore device, including an automatic GPU check."""
    if device != "auto":
        return device

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def compute_bertscores(
    candidates: list[str],
    references: list[str],
    *,
    model_type: str,
    lang: str,
    device: str,
    batch_size: int,
) -> list[dict[str, float]]:
    """Compute BERTScore precision/recall/F1 for aligned candidate/reference pairs."""
    if len(candidates) != len(references):
        raise ValueError("BERTScore candidates and references must have the same length.")
    if not candidates:
        return []

    from bert_score import BERTScorer

    scorer = BERTScorer(
        model_type=model_type,
        lang=lang,
        device=resolve_bertscore_device(device),
    )
    precision, recall, f1 = scorer.score(
        candidates,
        references,
        batch_size=batch_size,
        verbose=False,
    )
    return [
        {
            "precision": float(item_precision),
            "recall": float(item_recall),
            "f1": float(item_f1),
        }
        for item_precision, item_recall, item_f1 in zip(
            precision,
            recall,
            f1,
            strict=True,
        )
    ]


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


def rank_generated_answers_with_judge(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    generator: Generator,
) -> list[dict[str, Any]]:
    """Use an LLM judge to score prompt variants for each turn and derive rankings."""
    judge_results: list[dict[str, Any]] = []
    prompt_names = list(generated_answers)

    for index, reference in enumerate(reference_answers):
        candidates = [
            generated_answers[prompt_name][index]
            for prompt_name in prompt_names
        ]
        candidate_block = _format_indexed_candidate_answers(candidates)
        prompt = _JUDGE_SCORE_PROMPT.format(
            question=reference["query"],
            golden_answer=reference["golden_answer"],
            candidate_answers=candidate_block,
            candidate_count=len(prompt_names),
        )
        raw_response = generator.generate(prompt).strip()
        parsed = _parse_judge_scores(
            raw_response,
            candidate_count=len(prompt_names),
            generator=generator,
            question=reference["query"],
            golden_answer=reference["golden_answer"],
            candidate_answers=candidate_block,
        )
        score_items, reason_metadata = _add_judge_reasons(
            parsed["scores"],
            candidates,
            generator,
            question=reference["query"],
            golden_answer=reference["golden_answer"],
        )
        rankings = _rank_candidates_from_scores(prompt_names, score_items)
        judge_results.append({
            "turn_id": reference["turn_id"],
            "raw_response": raw_response,
            "score_items": score_items,
            "rankings": rankings,
            "parse_error": parsed.get("parse_error"),
            "original_parse_error": parsed.get("original_parse_error"),
            "repair_error": parsed.get("repair_error"),
            "repaired_response": parsed.get("repaired_response"),
            "salvaged_from_text": bool(parsed.get("salvaged_from_text")),
            **reason_metadata,
        })

    return judge_results


def score_generated_answers(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    embedder: Embedder | None = None,
    *,
    metric: AnswerMetric = "none",
    bertscore_model: str = "roberta-large",
    bertscore_lang: str = "en",
    bertscore_device: str = "auto",
    bertscore_batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Score generated answers against golden/hallucinated baselines."""
    if metric == "none":
        return _score_generated_answers_without_metric(
            reference_answers,
            generated_answers,
        )
    if metric == "embedding_cosine":
        if embedder is None:
            raise ValueError("embedder is required when metric='embedding_cosine'.")
        return _score_generated_answers_with_embeddings(
            reference_answers,
            generated_answers,
            embedder,
        )
    if metric == "bertscore":
        return _score_generated_answers_with_bertscore(
            reference_answers,
            generated_answers,
            model_type=bertscore_model,
            lang=bertscore_lang,
            device=bertscore_device,
            batch_size=bertscore_batch_size,
        )
    raise ValueError(f"Unsupported answer metric: {metric}")


def attach_judge_rankings(
    turn_scores: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add LLM-judge rankings to each turn and each generated-answer score."""
    rankings_by_turn_id = {
        ranking["turn_id"]: ranking
        for ranking in judge_rankings
    }

    for turn_score in turn_scores:
        judge_result = rankings_by_turn_id.get(turn_score["turn_id"])
        if judge_result is None:
            continue

        turn_score["llm_judge_ranking"] = judge_result
        rank_by_name = {
            item["name"]: item
            for item in judge_result.get("rankings", [])
            if isinstance(item, dict) and "name" in item
        }
        for prompt_name, prompt_score in turn_score["generated_answer_scores"].items():
            prompt_judgment = rank_by_name.get(prompt_name)
            if prompt_judgment is None:
                continue
            prompt_score["llm_judge_score"] = prompt_judgment.get("score")
            prompt_score["llm_judge_rank"] = prompt_judgment["rank"]
            prompt_score["llm_judge_reason"] = prompt_judgment.get("reason", "")
            dim_scores = prompt_judgment.get("dimension_scores")
            if dim_scores is not None:
                prompt_score["llm_judge_dimension_scores"] = dim_scores
            decomposition_details = prompt_judgment.get("decomposition_details")
            if decomposition_details is not None:
                prompt_score["llm_judge_decomposition_details"] = decomposition_details

    return turn_scores


def _score_generated_answers_without_metric(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build answer-score records without running a similarity metric."""
    turn_scores: list[dict[str, Any]] = []

    for index, reference in enumerate(reference_answers):
        prompt_scores = {
            prompt_name: {"answer": answers[index]}
            for prompt_name, answers in generated_answers.items()
        }
        turn_scores.append({
            **reference,
            "evaluation_metric": "none",
            "generated_answer_scores": prompt_scores,
        })

    return turn_scores


def _score_generated_answers_with_bertscore(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    *,
    model_type: str,
    lang: str,
    device: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Score generated answers against golden/hallucinated BERTScore baselines."""
    candidates: list[str] = []
    references: list[str] = []
    score_keys: list[tuple[int, str, str | None]] = []

    for index, reference in enumerate(reference_answers):
        golden_answer = reference["golden_answer"]
        candidates.extend([
            reference["original_response"],
            reference["hallucinated_answer"],
        ])
        references.extend([golden_answer, golden_answer])
        score_keys.extend([
            (index, "golden_to_reference_bertscore", None),
            (index, "golden_to_hallucinated_bertscore", None),
        ])

        for prompt_name, answers in generated_answers.items():
            candidates.append(answers[index])
            references.append(golden_answer)
            score_keys.append((index, "generated_answer_scores", prompt_name))

    pair_scores = compute_bertscores(
        candidates,
        references,
        model_type=model_type,
        lang=lang,
        device=device,
        batch_size=batch_size,
    )

    turn_scores: list[dict[str, Any]] = [
        {
            **reference,
            "evaluation_metric": "bertscore",
            "generated_answer_scores": {},
        }
        for reference in reference_answers
    ]

    for (turn_index, score_type, prompt_name), bertscore in zip(
        score_keys,
        pair_scores,
        strict=True,
    ):
        if score_type != "generated_answer_scores":
            turn_scores[turn_index][score_type] = bertscore
            continue

        assert prompt_name is not None
        turn_scores[turn_index]["generated_answer_scores"][prompt_name] = {
            "answer": generated_answers[prompt_name][turn_index],
            "bertscore_to_golden": bertscore,
            "score_to_golden": bertscore["f1"],
        }

    for turn_score in turn_scores:
        hallucinated_f1 = turn_score["golden_to_hallucinated_bertscore"]["f1"]
        reference_f1 = turn_score["golden_to_reference_bertscore"]["f1"]
        for prompt_score in turn_score["generated_answer_scores"].values():
            generated_f1 = prompt_score["score_to_golden"]
            prompt_score["surpasses_hallucinated"] = generated_f1 > hallucinated_f1
            prompt_score["surpasses_reference"] = generated_f1 > reference_f1

    return turn_scores


def _score_generated_answers_with_embeddings(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    embedder: Embedder,
) -> list[dict[str, Any]]:
    """Score generated answers against golden/hallucinated embedding baselines."""
    turn_scores: list[dict[str, Any]] = []

    for index, reference in enumerate(reference_answers):
        golden_embedding = embedder.embed_query(reference["golden_answer"])
        reference_embedding = embedder.embed_query(reference["original_response"])
        hallucinated_embedding = embedder.embed_query(reference["hallucinated_answer"])
        golden_to_reference_similarity = cosine_similarity(golden_embedding, reference_embedding)
        golden_to_hallucinated_similarity = cosine_similarity(golden_embedding, hallucinated_embedding)

        prompt_scores: dict[str, dict[str, Any]] = {}
        for prompt_name, answers in generated_answers.items():
            generated_answer = answers[index]
            generated_embedding = embedder.embed_query(generated_answer)
            similarity_to_golden = cosine_similarity(generated_embedding, golden_embedding)

            prompt_scores[prompt_name] = {
                "answer": generated_answer,
                "similarity_to_golden": similarity_to_golden,
                "surpasses_hallucinated": (
                    similarity_to_golden > golden_to_hallucinated_similarity
                ),
                "surpasses_reference": (
                    similarity_to_golden > golden_to_reference_similarity
                ),
            }

        turn_scores.append({
            **reference,
            "evaluation_metric": "embedding_cosine",
            "golden_to_reference_similarity": golden_to_reference_similarity,
            "golden_to_hallucinated_similarity": golden_to_hallucinated_similarity,
            "generated_answer_scores": prompt_scores,
        })

    return turn_scores


def _format_candidate_answers(candidates: dict[str, str]) -> str:
    return "\n\n".join(
        f"### {name}\n{answer.strip() or '(empty answer)'}"
        for name, answer in candidates.items()
    )


def _format_indexed_candidate_answers(candidates: list[str]) -> str:
    """Format candidate answers as an indexed list for the judge."""
    return "\n\n".join(
        f"### Candidate {index}\n{answer.strip() or '(empty answer)'}"
        for index, answer in enumerate(candidates)
    )


def _format_scored_candidate_answers(
    candidates: list[str],
    score_items: list[dict[str, Any]],
) -> str:
    """Format candidate answers with assigned scores for the reason pass."""
    score_by_index = {
        int(item["index"]): float(item["score"])
        for item in score_items
        if "index" in item and "score" in item
    }
    return "\n\n".join(
        (
            f"### Candidate {index} (score: {score_by_index.get(index, 0.0):.2f})\n"
            f"{answer.strip() or '(empty answer)'}"
        )
        for index, answer in enumerate(candidates)
    )


def _add_judge_reasons(
    score_items: list[dict[str, Any]],
    candidates: list[str],
    generator: Generator,
    *,
    question: str,
    golden_answer: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a second judge pass to attach brief reasons to fixed scores."""
    candidate_count = len(candidates)
    scored_block = _format_scored_candidate_answers(candidates, score_items)
    prompt = _JUDGE_REASON_PROMPT.format(
        question=question,
        golden_answer=golden_answer,
        scored_candidate_answers=scored_block,
        candidate_count=candidate_count,
    )
    raw_reason_response = generator.generate(prompt).strip()
    reason_parse = _parse_judge_reasons(raw_reason_response, candidate_count)
    merged_scores = _merge_reasons_into_scores(score_items, reason_parse["reasons"])
    return merged_scores, {
        "reason_response": raw_reason_response,
        "reason_parse_error": reason_parse.get("parse_error"),
        "reason_salvaged_from_text": bool(reason_parse.get("salvaged_from_text")),
    }


def _merge_reasons_into_scores(
    score_items: list[dict[str, Any]],
    reasons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach parsed reasons to score items without changing scores."""
    reason_by_index = {
        int(item["index"]): str(item.get("reason", "")).strip()
        for item in reasons
        if "index" in item
    }
    merged: list[dict[str, Any]] = []
    for item in score_items:
        index = int(item["index"])
        reason = reason_by_index.get(index, "")
        if not reason:
            reason = str(item.get("reason", "")).strip()
        if not reason:
            reason = "LLM judge did not provide a reason."
        merged.append({
            "index": index,
            "score": float(item["score"]),
            "reason": reason,
        })
    return merged


def _parse_judge_reasons(
    raw_response: str,
    candidate_count: int,
) -> dict[str, Any]:
    try:
        reasons = _extract_judge_reasons(raw_response, candidate_count)
        return {
            "reasons": reasons,
            "parse_error": None,
        }
    except Exception as exc:
        salvaged = _extract_reason_pairs_from_text(raw_response, candidate_count)
        if salvaged is not None:
            return {
                "reasons": salvaged,
                "parse_error": None,
                "original_parse_error": str(exc),
                "salvaged_from_text": True,
            }
        return {
            "reasons": _fallback_judge_reasons(candidate_count),
            "parse_error": str(exc),
        }


def _extract_judge_reasons(
    raw_response: str,
    candidate_count: int,
) -> list[dict[str, Any]]:
    parsed = _parse_json_object(raw_response)
    items = parsed.get("reasons", [])
    if not isinstance(items, list):
        raise ValueError("Judge reason response field 'reasons' is not a list.")
    return _normalize_judge_reasons(items, candidate_count)


def _normalize_judge_reasons(
    items: list[Any],
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Normalise a reasons list that may be flat strings or {index, reason} dicts.

    The preferred format is a flat ordered array of strings (one per candidate,
    in index order). The {index, reason} object format is also accepted for
    backwards compatibility.
    """
    normalized: list[dict[str, Any]] = []
    seen_indices: set[int] = set()

    for position, item in enumerate(items):
        if isinstance(item, str):
            # Flat string array — position is the index.
            index = position
            reason = item.strip()
        elif isinstance(item, dict):
            # {index, reason} object format.
            try:
                index = int(item.get("index", position))
            except Exception:
                index = position
            reason = str(item.get("reason", "")).strip()
        else:
            continue

        if index < 0 or index >= candidate_count or index in seen_indices:
            continue

        if not reason:
            reason = "LLM judge did not provide a reason."

        normalized.append({
            "index": index,
            "reason": reason,
        })
        seen_indices.add(index)

    for index in range(candidate_count):
        if index in seen_indices:
            continue
        normalized.append({
            "index": index,
            "reason": "LLM judge did not provide a reason.",
        })

    return sorted(normalized, key=lambda item: item["index"])


def _fallback_judge_reasons(candidate_count: int) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "reason": "Judge reason parse failed.",
        }
        for index in range(candidate_count)
    ]


def _parse_judge_scores(
    raw_response: str,
    candidate_count: int,
    generator: Generator | None = None,
    *,
    question: str | None = None,
    golden_answer: str | None = None,
    candidate_answers: str | None = None,
) -> dict[str, Any]:
    try:
        scores = _extract_judge_scores(raw_response, candidate_count)
        return {
            "scores": scores,
            "parse_error": None,
        }
    except Exception as exc:
        salvaged_scores = _extract_score_pairs_from_text(raw_response, candidate_count)
        if salvaged_scores is not None:
            return {
                "scores": salvaged_scores,
                "parse_error": None,
                "original_parse_error": str(exc),
                "salvaged_from_text": True,
            }
        if generator is not None and _has_judge_repair_context(
            question,
            golden_answer,
            candidate_answers,
        ):
            try:
                repaired_response = _repair_judge_scores(
                    raw_response,
                    candidate_count,
                    str(exc),
                    generator,
                    question=question,
                    golden_answer=golden_answer,
                    candidate_answers=candidate_answers,
                )
                scores = _extract_judge_scores(repaired_response, candidate_count)
                return {
                    "scores": scores,
                    "parse_error": None,
                    "original_parse_error": str(exc),
                    "repaired_response": repaired_response,
                }
            except Exception as repair_exc:
                repaired_salvaged = _extract_score_pairs_from_text(
                    repaired_response,
                    candidate_count,
                )
                if repaired_salvaged is not None:
                    return {
                        "scores": repaired_salvaged,
                        "parse_error": None,
                        "original_parse_error": str(exc),
                        "repair_error": str(repair_exc),
                        "repaired_response": repaired_response,
                        "salvaged_from_text": True,
                    }
                return {
                    "scores": _fallback_judge_scores(candidate_count),
                    "parse_error": str(exc),
                    "repair_error": str(repair_exc),
                }

        return {
            "scores": _fallback_judge_scores(candidate_count),
            "parse_error": str(exc),
        }


def _has_judge_repair_context(
    question: str | None,
    golden_answer: str | None,
    candidate_answers: str | None,
) -> bool:
    return all(
        value is not None and value.strip()
        for value in (question, golden_answer, candidate_answers)
    )


def _extract_judge_scores(
    raw_response: str,
    candidate_count: int,
) -> list[dict[str, Any]]:
    parsed = _parse_json_object(raw_response)
    items = parsed.get("scores", [])
    if not isinstance(items, list):
        raise ValueError("Judge response field 'scores' is not a list.")
    return _normalize_judge_scores(items, candidate_count)


def _repair_judge_scores(
    raw_response: str,
    candidate_count: int,
    parse_error: str,
    generator: Generator,
    *,
    question: str,
    golden_answer: str,
    candidate_answers: str,
) -> str:
    prompt = _JUDGE_REPAIR_PROMPT.format(
        question=question,
        golden_answer=golden_answer,
        candidate_answers=candidate_answers,
        parse_error=parse_error,
        raw_response=raw_response,
        candidate_count=candidate_count,
    )
    return generator.generate(prompt).strip()


def _fallback_judge_scores(candidate_count: int) -> list[dict[str, Any]]:
    """Return a deterministic, lowest-information score list when parsing fails."""
    return [
        {
            "index": index,
            "score": 0.0,
            "reason": "Judge scoring parse failed.",
        }
        for index in range(candidate_count)
    ]


def _rank_candidates_from_scores(
    prompt_names: list[str],
    score_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert index-based score items into name/rank records.

    This function trusts the indices and scores but derives a consistent ranking
    that includes every prompt exactly once, even if some scores are missing or
    malformed.
    """
    count = len(prompt_names)
    # Start with defaults.
    scores: list[float] = [0.0] * count
    reasons: list[str] = ["" for _ in range(count)]

    for item in score_items:
        try:
            index = int(item.get("index", -1))
        except Exception:
            continue
        if index < 0 or index >= count:
            continue
        try:
            score = float(item.get("score", 0.0))
        except Exception:
            score = 0.0
        scores[index] = score
        reason = str(item.get("reason", "")).strip()
        if reason:
            reasons[index] = reason

    # Build ranking: higher score gets better (lower) rank.
    order = sorted(range(count), key=lambda i: scores[i], reverse=True)
    rankings: list[dict[str, Any]] = []
    for rank, index in enumerate(order, start=1):
        rankings.append({
            "name": prompt_names[index],
            "rank": rank,
            "score": scores[index],
            "reason": reasons[index] or "LLM judge did not provide a reason.",
        })
    return rankings


def _parse_json_object(raw_response: str) -> dict[str, Any]:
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
        raise ValueError("Judge response is not a JSON object.")
    return parsed


def _normalize_judge_scores(
    items: list[Any],
    candidate_count: int,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_indices: set[int] = set()

    for item in items:
        if not isinstance(item, dict):
            # Skip non-object entries rather than failing hard.
            continue
        try:
            index = int(item.get("index", -1))
        except Exception:
            continue
        if index < 0 or index >= candidate_count:
            # Ignore out-of-range indices.
            continue
        if index in seen_indices:
            # Ignore duplicate indices, keeping the first occurrence.
            continue

        try:
            score = float(item.get("score", 0.0))
        except Exception:
            continue
        normalized.append({
            "index": index,
            "score": score,
            "reason": str(item.get("reason", "")).strip(),
        })
        seen_indices.add(index)

    # Ensure we have exactly one entry per candidate; fill any missing with default.
    for index in range(candidate_count):
        if index in seen_indices:
            continue
        normalized.append({
            "index": index,
            "score": 0.0,
            "reason": "Judge did not provide a score; treated as lowest.",
        })

    # Sort by index for determinism; caller controls ranking by score.
    return sorted(normalized, key=lambda item: item["index"])


def _extract_score_pairs_from_text(
    raw_response: str,
    candidate_count: int,
) -> list[dict[str, Any]] | None:
    """Salvage index/score pairs from malformed JSON text.

    This is a fallback path for cases where reasons contain invalid quote escaping
    that breaks strict JSON parsing but index/score fields are still present.
    """
    pattern = re.compile(
        r'"index"\s*:\s*(-?\d+)\s*,\s*"score"\s*:\s*(-?\d+(?:\.\d+)?)'
    )
    matches = pattern.findall(raw_response)
    if not matches:
        return None

    seen_indices: set[int] = set()
    salvaged: list[dict[str, Any]] = []
    for index_text, score_text in matches:
        index = int(index_text)
        if index < 0 or index >= candidate_count or index in seen_indices:
            continue
        score = float(score_text)
        salvaged.append({
            "index": index,
            "score": score,
            "reason": "Recovered from malformed judge JSON.",
        })
        seen_indices.add(index)

    if not salvaged:
        return None

    # Reuse normalization to backfill missing candidates deterministically.
    return _normalize_judge_scores(salvaged, candidate_count)


def _extract_reason_pairs_from_text(
    raw_response: str,
    candidate_count: int,
) -> list[dict[str, Any]] | None:
    """Salvage index/reason pairs from malformed reason JSON."""
    pattern = re.compile(
        r'"index"\s*:\s*(-?\d+)\s*,\s*"reason"\s*:\s*"([^"]*)"'
    )
    matches = pattern.findall(raw_response)
    if not matches:
        return None

    seen_indices: set[int] = set()
    salvaged: list[dict[str, Any]] = []
    for index_text, reason_text in matches:
        index = int(index_text)
        if index < 0 or index >= candidate_count or index in seen_indices:
            continue
        reason = reason_text.strip() or "Recovered from malformed judge JSON."
        salvaged.append({
            "index": index,
            "reason": reason,
        })
        seen_indices.add(index)

    if not salvaged:
        return None

    return _normalize_judge_reasons(salvaged, candidate_count)
