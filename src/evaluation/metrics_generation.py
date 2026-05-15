"""Answer quality metrics: Exact Match and F1."""

import strip_markdown

_PUNCTUATION_MAP = str.maketrans("", "", "!?.,;\"'()")


def compute_answer_metrics(
    response: str,
    gold_answer: str | None,
    precision: float,
    recall: float,
) -> dict[str, float | None]:
    """Compute EM and F1 for a generated answer.

    EM is omitted (None) when gold_answer is not provided.
    F1 is derived from retrieval precision and recall.
    """
    em: int | None = None
    if gold_answer is not None:
        cleaned_response = (
            strip_markdown.strip_markdown(response.translate(_PUNCTUATION_MAP))
            .strip()
            .lower()
        )
        cleaned_gold = gold_answer.strip().lower()
        em = 1 if cleaned_response == cleaned_gold else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"em": em, "f1": f1}
