"""Factory for selecting a knowledge-source loader by type."""

from omegaconf import DictConfig

from data.base_knowledge_loader import BaseKnowledgeLoader
from data.hotpotqa_knowledge_loader import HotpotQAKnowledgeLoader
from data.kilt_knowledge_loader import KiltKnowledgeLoader
from data.triviaqa_knowledge_loader import TriviaQAKnowledgeLoader


def get_knowledge_loader(cfg_knowledge_source: DictConfig) -> BaseKnowledgeLoader:
    source_type = cfg_knowledge_source.type

    if source_type == "kilt":
        return KiltKnowledgeLoader(path=cfg_knowledge_source.path)

    if source_type == "hotpotqa":
        return HotpotQAKnowledgeLoader(
            name=cfg_knowledge_source.name,
            config=cfg_knowledge_source.config,
            split=cfg_knowledge_source.split,
            dedupe_by_title=cfg_knowledge_source.get("dedupe_by_title", True),
        )

    if source_type == "triviaqa":
        return TriviaQAKnowledgeLoader(
            name=cfg_knowledge_source.name,
            config=cfg_knowledge_source.config,
            split=cfg_knowledge_source.split,
            dedupe_by_title=cfg_knowledge_source.get("dedupe_by_title", True),
        )

    raise ValueError(
        f"Unknown knowledge source type: {source_type!r}. "
        f"Choose from ['kilt', 'hotpotqa', 'triviaqa']."
    )
