"""Factory for selecting a QA evaluation dataset loader by type."""

from omegaconf import DictConfig

from data.base_qa_loader import BaseQALoader
from data.financebench_loader import FinanceBenchLoader
from data.hotpotqa_loader import HotpotQALoader
from data.trivia_qa_loader import TriviaQALoader


def get_loader(cfg_dataset: DictConfig) -> BaseQALoader:
    loaders = {
        "hotpotqa": lambda: HotpotQALoader(
            cfg_dataset.name, cfg_dataset.config, cfg_dataset.split
        ),
        "triviaqa": lambda: TriviaQALoader(
            cfg_dataset.name, cfg_dataset.config, cfg_dataset.split
        ),
        "financebench": lambda: FinanceBenchLoader(
            cfg_dataset.name, cfg_dataset.split
        ),
    }
    if cfg_dataset.type not in loaders:
        raise ValueError(
            f"Unknown dataset type: {cfg_dataset.type!r}. "
            f"Choose from {list(loaders)}."
        )
    return loaders[cfg_dataset.type]()
