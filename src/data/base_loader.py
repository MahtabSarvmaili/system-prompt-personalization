"""Abstract base class for dataset loaders."""

from abc import ABC, abstractmethod

from datasets import Dataset

from core.schemas import DatasetItem


class BaseLoader(ABC):
    """Defines the interface for loading and normalizing a dataset split."""

    @abstractmethod
    def load(self) -> Dataset:
        """Load and return the raw dataset."""
        ...

    @abstractmethod
    def get_item(self, dataset: Dataset, index: int) -> DatasetItem:
        """Normalize a single dataset item into the canonical DatasetItem schema."""
        ...

    @abstractmethod
    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return (title, sentences) pairs from a raw dataset row."""
        ...
