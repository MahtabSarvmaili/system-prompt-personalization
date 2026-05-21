"""Factory for selecting a text generation backend by type."""

from omegaconf import DictConfig

from generation.base_generator import BaseGenerator
from generation.ollama_generator import OllamaGenerator


def get_generator(cfg_chat: DictConfig) -> BaseGenerator:
    generators = {
        "ollama": lambda: OllamaGenerator(cfg_chat.model),
    }
    if cfg_chat.type not in generators:
        raise ValueError(
            f"Unknown generator type: {cfg_chat.type!r}. "
            f"Choose from {list(generators)}."
        )
    return generators[cfg_chat.type]()
