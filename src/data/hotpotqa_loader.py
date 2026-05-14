"""HotpotQA dataset loader."""

import datasets
from datasets import Dataset

from core.schemas import DatasetItem
from data.base_loader import BaseLoader


class HotpotQALoader(BaseLoader):
    """Loads a HotpotQA split from the Hugging Face datasets hub."""

    def __init__(self, name: str, config: str, split: str) -> None:
        self.name = name
        self.config = config
        self.split = split

    def load(self) -> Dataset:
        return datasets.load_dataset(self.name, self.config, split=self.split)

    def get_item(self, dataset: Dataset, index: int) -> DatasetItem:
        raw = dataset[index]
        return DatasetItem(
            id=raw["id"],
            question=raw["question"],
            answer=raw["answer"],
            gold_titles=list(raw["supporting_facts"]["title"]),
            raw=dict(raw),
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        titles = raw_item["context"]["title"]
        sentences = raw_item["context"]["sentences"]
        return list(zip(titles, sentences))
