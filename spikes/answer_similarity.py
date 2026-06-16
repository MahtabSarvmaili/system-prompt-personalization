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

_JUDGE_RANKING_PROMPT = """\
You are an impartial evaluator ranking answers to a finance question.

## Question
{question}

## Golden Answer
{golden_answer}

## Candidate Answers
{candidate_answers}

## Task
Rank every candidate answer from best to worst at answering the question using the
golden answer as the factual reference. Rank 1 is the best answer.

Evaluation criteria, in order:
1. Factual agreement with the golden answer.
2. Completeness: includes the important information needed to answer the question.
3. Directness: answers the user's question without irrelevant or evasive content.
4. Clarity: is understandable and appropriately specific.

Rules:
- Rank every candidate exactly once.
- Use the candidate IDs exactly as provided.
- Do not give equal ranks.
- Do not reward confident wording if the factual content is wrong.
- Penalize answers that are vague, evasive, unsupported, or contradict the golden answer.
- Do not use smart quotes or any formatting in the response.

Return ONLY a JSON object with this shape:
{{
  "rankings": [
    {{"name": "candidate_id", "rank": 1, "reason": "brief reason"}},
    {{"name": "candidate_id", "rank": 2, "reason": "brief reason"}}
  ]
}}
"""

_JUDGE_REPAIR_PROMPT = """\
You are fixing a malformed JSON response from an answer-ranking evaluator.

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
Repair the malformed response so it is valid JSON that matches this exact shape:
{{
  "rankings": [
    {{"name": "candidate_id", "rank": 1, "reason": "brief reason"}},
    {{"name": "candidate_id", "rank": 2, "reason": "brief reason"}}
  ]
}}

Evaluation criteria, in order:
1. Factual agreement with the golden answer.
2. Completeness: includes the important information needed to answer the question.
3. Directness: answers the user's question without irrelevant or evasive content.
4. Clarity: is understandable and appropriately specific.

Rules:
- Rank every candidate exactly once using the candidate IDs exactly as provided above.
- Assign ranks 1 through {candidate_count} with no duplicates or gaps.
- Preserve the evaluator's intended rankings and reasons when the malformed response is recoverable.
- If the malformed response omitted candidates, used wrong IDs, or is otherwise unreliable, \
re-rank all candidates using the evaluation criteria above.
- Do not reward confident wording if the factual content is wrong.
- Penalize answers that are vague, evasive, unsupported, or contradict the golden answer.
- Return ONLY the repaired JSON object, with no preamble, markdown fences, or commentary.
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
    """Use an LLM judge to rank prompt variants for each turn."""
    judge_results: list[dict[str, Any]] = []
    prompt_names = list(generated_answers)

    for index, reference in enumerate(reference_answers):
        candidates = {
            prompt_name: generated_answers[prompt_name][index]
            for prompt_name in prompt_names
        }
        prompt = _JUDGE_RANKING_PROMPT.format(
            question=reference["query"],
            golden_answer=reference["golden_answer"],
            candidate_answers=_format_candidate_answers(candidates),
        )
        raw_response = generator.generate(prompt).strip()
        parsed = _parse_judge_response(
            raw_response,
            prompt_names,
            generator,
            question=reference["query"],
            golden_answer=reference["golden_answer"],
            candidate_answers=_format_candidate_answers(candidates),
        )
        judge_results.append({
            "turn_id": reference["turn_id"],
            "raw_response": raw_response,
            **parsed,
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
            prompt_score["llm_judge_rank"] = prompt_judgment["rank"]
            prompt_score["llm_judge_reason"] = prompt_judgment.get("reason", "")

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


def _parse_judge_response(
    raw_response: str,
    expected_names: list[str],
    generator: Generator | None = None,
    *,
    question: str | None = None,
    golden_answer: str | None = None,
    candidate_answers: str | None = None,
) -> dict[str, Any]:
    expected_set = set(expected_names)
    try:
        normalized = _extract_judge_rankings(raw_response, expected_names)
        return {
            "rankings": normalized,
            "parse_error": None,
        }
    except Exception as exc:
        if generator is not None and _has_judge_repair_context(
            question,
            golden_answer,
            candidate_answers,
        ):
            try:
                repaired_response = _repair_judge_response(
                    raw_response,
                    expected_names,
                    str(exc),
                    generator,
                    question=question,
                    golden_answer=golden_answer,
                    candidate_answers=candidate_answers,
                )
                normalized = _extract_judge_rankings(repaired_response, expected_names)
                return {
                    "rankings": normalized,
                    "parse_error": None,
                    "original_parse_error": str(exc),
                    "repaired_response": repaired_response,
                }
            except Exception as repair_exc:
                return _fallback_judge_rankings(
                    expected_names,
                    expected_set,
                    parse_error=str(exc),
                    repair_error=str(repair_exc),
                )

        return _fallback_judge_rankings(
            expected_names,
            expected_set,
            parse_error=str(exc),
        )


def _has_judge_repair_context(
    question: str | None,
    golden_answer: str | None,
    candidate_answers: str | None,
) -> bool:
    return all(
        value is not None and value.strip()
        for value in (question, golden_answer, candidate_answers)
    )


def _extract_judge_rankings(
    raw_response: str,
    expected_names: list[str],
) -> list[dict[str, Any]]:
    parsed = _parse_json_object(raw_response)
    rankings = parsed.get("rankings", [])
    if not isinstance(rankings, list):
        raise ValueError("Judge response field 'rankings' is not a list.")
    return _normalize_judge_rankings(rankings, expected_names)


def _repair_judge_response(
    raw_response: str,
    expected_names: list[str],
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
        candidate_count=len(expected_names),
    )
    return generator.generate(prompt).strip()


def _fallback_judge_rankings(
    expected_names: list[str],
    expected_set: set[str],
    *,
    parse_error: str,
    repair_error: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rankings": [
            {"name": name, "rank": index + 1, "reason": "Judge ranking parse failed."}
            for index, name in enumerate(expected_names)
        ],
        "parse_error": parse_error,
        "expected_names": sorted(expected_set),
    }
    if repair_error is not None:
        result["repair_error"] = repair_error
    return result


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


def _normalize_judge_rankings(
    rankings: list[Any],
    expected_names: list[str],
) -> list[dict[str, Any]]:
    expected_set = set(expected_names)
    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_ranks: set[int] = set()

    for item in rankings:
        if not isinstance(item, dict):
            raise ValueError("Judge ranking item is not an object.")
        name = str(item.get("name", "")).strip()
        if name not in expected_set:
            raise ValueError(f"Judge ranked unexpected candidate: {name!r}.")
        if name in seen_names:
            raise ValueError(f"Judge ranked candidate more than once: {name!r}.")

        rank = int(item.get("rank"))
        if rank < 1 or rank > len(expected_names):
            raise ValueError(f"Judge rank out of range for {name!r}: {rank}.")
        if rank in seen_ranks:
            raise ValueError(f"Judge reused rank: {rank}.")

        normalized.append({
            "name": name,
            "rank": rank,
            "reason": str(item.get("reason", "")).strip(),
        })
        seen_names.add(name)
        seen_ranks.add(rank)

    missing_names = expected_set - seen_names
    if missing_names:
        raise ValueError(f"Judge omitted candidates: {sorted(missing_names)}.")

    return sorted(normalized, key=lambda item: item["rank"])
