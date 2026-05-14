"""Ollama chat model for text generation."""

import logging

from langchain_ollama import ChatOllama

from generation.base_generator import BaseGenerator

logger = logging.getLogger(__name__)


class OllamaGenerator(BaseGenerator):
    """Wraps ChatOllama for RAG answer generation."""

    def __init__(self, model_name: str) -> None:
        self._model = ChatOllama(model=model_name)

    def generate(self, prompt: str) -> str:
        logger.debug("Sending prompt to model:\n%s", prompt)
        response = self._model.invoke(prompt)
        return response.content
