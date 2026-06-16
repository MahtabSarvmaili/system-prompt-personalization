"""Golden/hallucinated answer extraction and answer-quality scoring."""

from __future__ import annotations

import math
from typing import Any, Literal, Protocol


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


AnswerMetric = Literal["bertscore", "embedding_cosine"]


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


def score_generated_answers(
    reference_answers: list[dict[str, str]],
    generated_answers: dict[str, list[str]],
    embedder: Embedder | None = None,
    *,
    metric: AnswerMetric = "bertscore",
    bertscore_model: str = "roberta-large",
    bertscore_lang: str = "en",
    bertscore_device: str = "auto",
    bertscore_batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Score generated answers against golden/hallucinated baselines."""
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
