"""Abstract base class for text generation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class InvokeResult:
    content: str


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

    def invoke(self, prompt: str) -> InvokeResult:
        """Single-turn completion with no system message (LangChain-style API)."""
        return InvokeResult(content=self.generate(prompt))
