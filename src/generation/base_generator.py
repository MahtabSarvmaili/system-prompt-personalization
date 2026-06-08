"""Abstract base class for text generation."""

from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    """Defines the interface for LLM text generation."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Send a prompt and return the model's text response.

        Args:
            prompt: The user-facing prompt / query text.
            system_prompt: Optional system-level instruction. When provided,
                backends that support system messages (e.g. ChatOllama) will
                deliver it as a system message preceding the user prompt.
        """
