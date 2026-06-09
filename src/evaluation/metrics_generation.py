"""Answer quality metrics: Exact Match and F1."""

from evaluation.answer_normalization import answers_match


def compute_answer_metrics(
    response: str,
    gold_answer: str | None,
    precision: float,
    recall: float,
    gold_answer_aliases: list[str] | None = None,
    *,
    numeric_em: bool = False,
    numeric_tolerance: float = 0.01,
) -> dict[str, float | None]:
    """Compute EM and F1 for a generated answer.

    EM is omitted (None) when gold_answer is not provided. If aliases are
    provided, any alias is accepted as an exact match.
    F1 is derived from retrieval precision and recall.

    When ``numeric_em=True``, answers that parse as numbers are compared with
    a relative tolerance rather than exact string matching, accommodating
    equivalent representations such as ``"$1,577.00"`` and ``"1577"``.
    """
    em: int | None = None
    if gold_answer is not None:
        matched = answers_match(
            response,
            gold_answer,
            gold_answer_aliases,
            numeric_em=numeric_em,
            numeric_tolerance=numeric_tolerance,
        )
        em = 1 if matched else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"em": em, "f1": f1}
