"""Semantic answer-quality metrics: ROUGE and BERTScore."""

from core.schemas import AnswerMetrics, BertScore, RougeScores
from evaluation.metric_config import DEFAULT_METRIC_CONFIG, MetricConfig


def compute_semantic_answer_metrics(
    response: str,
    gold_answer: str | None,
    gold_answer_aliases: list[str] | None = None,
    metric_config: MetricConfig = DEFAULT_METRIC_CONFIG,
) -> AnswerMetrics | None:
    """Compute ROUGE and BERTScore against gold_answer and aliases.

    When multiple references are provided, each sub-metric uses the maximum
    score across references. best_gold_reference is the reference that
    achieved the highest BERTScore F1.
    """
    if gold_answer is None:
        return None

    references = _unique_references(gold_answer, gold_answer_aliases)
    if not references:
        return None

    rouge, best_rouge_ref = _compute_rouge(response, references)
    bertscore, best_bert_ref = _compute_bertscore(response, references, metric_config)

    return AnswerMetrics(
        rouge=rouge,
        bertscore=bertscore,
        best_gold_reference=best_bert_ref or best_rouge_ref,
    )


def _unique_references(
    gold_answer: str,
    gold_answer_aliases: list[str] | None,
) -> list[str]:
    ordered = [gold_answer]
    if gold_answer_aliases is not None:
        ordered.extend(gold_answer_aliases)
    return list(dict.fromkeys(ref for ref in ordered if ref))


def _compute_rouge(
    response: str,
    references: list[str],
) -> tuple[RougeScores, str | None]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    best_rouge_1 = best_rouge_2 = best_rouge_l = -1.0
    best_ref: str | None = None

    for ref in references:
        scores = scorer.score(ref, response)
        rouge_l = scores["rougeL"].fmeasure
        if rouge_l > best_rouge_l:
            best_rouge_l = rouge_l
            best_rouge_1 = scores["rouge1"].fmeasure
            best_rouge_2 = scores["rouge2"].fmeasure
            best_ref = ref

    return (
        RougeScores(
            rouge_1=best_rouge_1,
            rouge_2=best_rouge_2,
            rouge_l=best_rouge_l,
        ),
        best_ref,
    )


def _compute_bertscore(
    response: str,
    references: list[str],
    metric_config: MetricConfig,
) -> tuple[BertScore, str | None]:
    import bert_score

    precision, recall, f1 = bert_score.score(
        [response],
        [references],
        lang=metric_config.bertscore_lang,
        model_type=metric_config.bertscore_model,
        verbose=False,
    )

    best_ref = references[0]
    if len(references) > 1:
        best_f1 = -1.0
        for ref in references:
            _, _, ref_f1 = bert_score.score(
                [response],
                [ref],
                lang=metric_config.bertscore_lang,
                model_type=metric_config.bertscore_model,
                verbose=False,
            )
            ref_f1_value = float(ref_f1[0])
            if ref_f1_value > best_f1:
                best_f1 = ref_f1_value
                best_ref = ref

    return (
        BertScore(
            precision=float(precision[0]),
            recall=float(recall[0]),
            f1=float(f1[0]),
        ),
        best_ref,
    )
