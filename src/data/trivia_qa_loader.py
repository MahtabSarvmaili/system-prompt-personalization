"""TriviaQA dataset loader."""

import datasets
from datasets import Dataset

from core.schemas import DatasetItem
from data.base_loader import BaseLoader


class TriviaQALoader(BaseLoader):
    """Loads a TriviaQA split from the Hugging Face datasets hub."""

    def __init__(self, name: str, config: str, split: str) -> None:
        self.name = name
        self.config = config
        self.split = split

    def load(self) -> Dataset:
        return datasets.load_dataset(self.name, self.config, split=self.split)

    def get_item(self, dataset: Dataset, index: int) -> DatasetItem:
        raw = dataset[index]
        answer = raw["answer"]
        answer_value = answer["value"]
        aliases = [answer_value, *answer.get("aliases", [])]

        return DatasetItem(
            id=raw["question_id"],
            question=raw["question"],
            answer=answer_value,
            gold_titles=list(raw["entity_pages"]["title"]),
            raw=dict(raw),
            gold_answer_aliases=list(dict.fromkeys(aliases)),
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        titles = raw_item["entity_pages"]["title"]
        contexts = raw_item["entity_pages"]["wiki_context"]
        return [(title, [context]) for title, context in zip(titles, contexts)]
