"""Abstract base class for QA evaluation dataset loaders."""

from abc import ABC, abstractmethod

from datasets import Dataset

from core.schemas import DatasetItem


class BaseQALoader(ABC):
    """Defines the interface for loading and normalizing a QA benchmark split.

    All concrete subclasses must expose a ``name`` attribute (str) that
    identifies the dataset (e.g. ``"hotpotqa/hotpot_qa"``).
    """

    name: str

    @abstractmethod
    def load(self) -> Dataset:
        """Load and return the raw dataset."""
        ...

    @abstractmethod
    def get_item(self, dataset: Dataset, index: int) -> DatasetItem:
        """Normalize a single dataset row into the canonical DatasetItem schema."""
        ...
