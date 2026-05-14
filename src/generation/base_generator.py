"""Abstract base class for text generation."""

from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    """Defines the interface for LLM text generation."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Send a prompt and return the model's text response."""
