"""Golden/hallucinated answer extraction and embedding similarity scoring."""

from __future__ import annotations

import math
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

## Golden Answer (correct — do NOT repeat or closely paraphrase this)
{golden_answer}

## Task
Write a plausible but factually incorrect answer that an LLM might hallucinate for this question.
The answer should sound confident and on-topic, but be wrong in a meaningful way.

Return ONLY the hallucinated answer text, with no preamble or quotes.
"""


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(x * x for x in left))
    norm_right = math.sqrt(sum(y * y for y in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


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
            "golden_to_reference_similarity": golden_to_reference_similarity,
            "golden_to_hallucinated_similarity": golden_to_hallucinated_similarity,
            "reference_similarity": reference_similarity,
            "generated_answer_scores": prompt_scores,
        })

    return turn_scores
