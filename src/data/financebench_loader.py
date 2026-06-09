"""FinanceBench QA dataset loader — fetches from HuggingFace PatronusAI/financebench."""

import datasets
from datasets import Dataset

from core.schemas import DatasetItem, GoldEvidence
from data.base_qa_loader import BaseQALoader


class FinanceBenchLoader(BaseQALoader):
    """Loads the FinanceBench open-source split from the Hugging Face datasets hub.

    Each row is mapped to a :class:`~core.schemas.DatasetItem` with:

    - ``gold_titles``: deduplicated ``doc_name`` values from the ``evidence`` list.
    - ``gold_evidence``: per-evidence ``(doc_name, evidence_page_num)`` pairs, enabling
      page-level retrieval scoring when the index was built with page metadata.

    The ``raw`` field preserves all original columns (``question_type``,
    ``question_reasoning``, ``company``, ``gics_sector``, etc.) for downstream
    filtering or stratified evaluation.
    """

    def __init__(self, name: str, split: str) -> None:
        self.name = name
        self.split = split

    def load(self) -> Dataset:
        return datasets.load_dataset(self.name, split=self.split)

    def get_item(self, dataset: Dataset, index: int) -> DatasetItem:
        raw = dataset[index]

        gold_evidence = [
            GoldEvidence(
                title=e["doc_name"],
                page_num=e.get("evidence_page_num"),
            )
            for e in raw.get("evidence", [])
        ]

        # Deduplicate titles while preserving order.
        seen: set[str] = set()
        gold_titles: list[str] = []
        for ev in gold_evidence:
            if ev.title not in seen:
                seen.add(ev.title)
                gold_titles.append(ev.title)

        return DatasetItem(
            id=str(raw["financebench_id"]),
            question=raw["question"],
            answer=raw["answer"],
            gold_titles=gold_titles,
            gold_evidence=gold_evidence,
            raw=dict(raw),
        )
