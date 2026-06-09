"""Defaults for answer-quality metric computation and report metadata."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricConfig:
    comparison_text: str = "generated_answer"
    multi_reference_strategy: str = "max"
    rouge_implementation: str = "rouge-score"
    bertscore_model: str = "distilbert-base-uncased"
    bertscore_lang: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_text": self.comparison_text,
            "multi_reference_strategy": self.multi_reference_strategy,
            "rouge_implementation": self.rouge_implementation,
            "bertscore_model": self.bertscore_model,
            "bertscore_lang": self.bertscore_lang,
        }


DEFAULT_METRIC_CONFIG = MetricConfig()
