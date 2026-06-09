"""Factory for selecting a knowledge-source loader by type."""

from omegaconf import DictConfig

from data.base_knowledge_loader import BaseKnowledgeLoader
from data.financebench_knowledge_loader import FinanceBenchKnowledgeLoader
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

    if source_type == "financebench":
        return FinanceBenchKnowledgeLoader(
            path=cfg_knowledge_source.path,
            filtered=cfg_knowledge_source.get("filtered", False),
            hf_name=cfg_knowledge_source.get("hf_name", "PatronusAI/financebench"),
            hf_split=cfg_knowledge_source.get("hf_split", "train"),
        )

    raise ValueError(
        f"Unknown knowledge source type: {source_type!r}. "
        f"Choose from ['kilt', 'hotpotqa', 'triviaqa', 'financebench']."
    )
