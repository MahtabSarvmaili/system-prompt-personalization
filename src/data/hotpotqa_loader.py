"""HotpotQA dataset loader."""

import datasets
from datasets import Dataset

from data.base_loader import BaseLoader


class HotpotQALoader(BaseLoader):
    """Loads a HotpotQA split from the Hugging Face datasets hub."""

    def __init__(self, name: str, config: str, split: str) -> None:
        self.name = name
        self.config = config
        self.split = split

    def load(self) -> Dataset:
        return datasets.load_dataset(self.name, self.config, split=self.split)
