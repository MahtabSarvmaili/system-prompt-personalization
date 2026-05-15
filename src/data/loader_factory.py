"""Factory for selecting a dataset loader by type."""

from omegaconf import DictConfig

from data.base_loader import BaseLoader
from data.hotpotqa_loader import HotpotQALoader
from data.trivia_qa_loader import TriviaQALoader


def get_loader(cfg_dataset: DictConfig) -> BaseLoader:
    loaders = {
        "hotpotqa": lambda: HotpotQALoader(
            cfg_dataset.name, cfg_dataset.config, cfg_dataset.split
        ),
        "triviaqa": lambda: TriviaQALoader(
            cfg_dataset.name, cfg_dataset.config, cfg_dataset.split
        ),
    }
    if cfg_dataset.type not in loaders:
        raise ValueError(
            f"Unknown dataset type: {cfg_dataset.type!r}. "
            f"Choose from {list(loaders)}."
        )
    return loaders[cfg_dataset.type]()
