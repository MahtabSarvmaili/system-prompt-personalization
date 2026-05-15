"""Factory for selecting a knowledge-source loader by type."""

from omegaconf import DictConfig

from data.base_knowledge_loader import BaseKnowledgeLoader
from data.kilt_loader import KiltLoader


def get_knowledge_loader(cfg_knowledge_source: DictConfig) -> BaseKnowledgeLoader:
    loaders = {
        "kilt": lambda: KiltLoader(),
    }
    source_type = cfg_knowledge_source.type
    if source_type not in loaders:
        raise ValueError(
            f"Unknown knowledge source type: {source_type!r}. "
            f"Choose from {list(loaders)}."
        )
    return loaders[source_type]()
