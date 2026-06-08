"""Ollama chat model for text generation."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from generation.base_generator import BaseGenerator

logger = logging.getLogger(__name__)


class OllamaGenerator(BaseGenerator):
    """Wraps ChatOllama for RAG answer generation.

    Args:
        model_name: Ollama model tag (e.g. ``"qwen3.5"``).
        think: Controls the reasoning/thinking mode passed to ChatOllama.
            ``True`` enables extended chain-of-thought, ``False`` disables it,
            ``None`` leaves the model at its default. Models that do not
            support reasoning will have this flag silently ignored on the
            first failed invocation (one automatic retry without the flag).
    """

    def __init__(self, model_name: str, think: bool | None = None) -> None:
        self._model_name = model_name
        self._think = think
        self._model = self._make_client(think)

    def _make_client(self, think: bool | None) -> ChatOllama:
        kwargs: dict = {"model": self._model_name}
        if think is not None:
            kwargs["reasoning"] = think
        return ChatOllama(**kwargs)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: list = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        logger.debug("Sending %d message(s) to %s.", len(messages), self._model_name)

        try:
            response = self._model.invoke(messages)
        except Exception as exc:
            if self._think is not None and _is_reasoning_error(exc):
                logger.warning(
                    "Model %r does not support reasoning mode; retrying without it.",
                    self._model_name,
                )
                self._model = self._make_client(think=None)
                self._think = None
                response = self._model.invoke(messages)
            else:
                raise

        return response.content


def _is_reasoning_error(exc: Exception) -> bool:
    """Heuristic: detect errors that indicate the model rejects reasoning mode."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ("reasoning", "thinking", "unsupported", "unknown field"))
