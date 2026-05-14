"""Abstract base class for dataset loaders."""

from abc import ABC, abstractmethod

from datasets import Dataset


class BaseLoader(ABC):
    """Defines the interface for loading a dataset split."""

    @abstractmethod
    def load(self) -> Dataset:
        """Load and return a Hugging Face Dataset."""
