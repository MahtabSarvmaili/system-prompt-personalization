"""Answer quality metrics: Exact Match and F1."""

import strip_markdown

_PUNCTUATION_MAP = str.maketrans("", "", "!?.,;\"'()")


def compute_answer_metrics(
    response: str,
    gold_answer: str | None,
    precision: float,
    recall: float,
    gold_answer_aliases: list[str] | None = None,
) -> dict[str, float | None]:
    """Compute EM and F1 for a generated answer.

    EM is omitted (None) when gold_answer is not provided. If aliases are
    provided, any alias is accepted as an exact match.
    F1 is derived from retrieval precision and recall.
    """
    em: int | None = None
    if gold_answer is not None:
        cleaned_response = _normalize_answer(response)
        accepted_answers = [gold_answer]
        if gold_answer_aliases is not None:
            accepted_answers.extend(gold_answer_aliases)
        cleaned_gold_answers = {
            _normalize_answer(answer) for answer in accepted_answers if answer
        }
        em = 1 if cleaned_response in cleaned_gold_answers else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"em": em, "f1": f1}


def _normalize_answer(answer: str) -> str:
    return (
        strip_markdown.strip_markdown(answer.translate(_PUNCTUATION_MAP))
        .strip()
        .lower()
    )
