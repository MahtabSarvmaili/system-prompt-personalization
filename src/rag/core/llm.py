"""
core/llm.py

Wraps all interaction with the language model:
  - initialising the embedding and chat clients
  - building the retrieval-augmented prompt
  - invoking the model and returning a plain string

Keeping model calls here means the prompt template can be updated
in one place, and swapping model backends only requires changes here.
"""

import logging

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

logger = logging.getLogger(__name__)


def get_embeddings(model_name: str) -> OllamaEmbeddings:
    """Initialise an Ollama embedding client."""
    return OllamaEmbeddings(model=model_name)


def get_chat_model(model_name: str) -> ChatOllama:
    """Initialise an Ollama chat client."""
    return ChatOllama(model=model_name)


def query(model: ChatOllama, prompt: str) -> str:
    """
    Send a prompt to the chat model and return the response as a plain string.

    Args:
        model:  An initialised ChatOllama instance.
        prompt: The fully-assembled prompt string.

    Returns:
        The model's text response.
    """
    logger.debug("Sending prompt to model:\n%s", prompt)
    response = model.invoke(prompt)
    return response.content

