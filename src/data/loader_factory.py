"""Factory for selecting a dataset loader by type."""

from omegaconf import DictConfig

from data.base_loader import BaseLoader
from data.hotpotqa_loader import HotpotQALoader


def get_loader(cfg_dataset: DictConfig) -> BaseLoader:
    loaders = {
        "hotpotqa": lambda: HotpotQALoader(
            cfg_dataset.name, cfg_dataset.config, cfg_dataset.split
        ),
    }
    if cfg_dataset.type not in loaders:
        raise ValueError(
            f"Unknown dataset type: {cfg_dataset.type!r}. "
            f"Choose from {list(loaders)}."
        )
    return loaders[cfg_dataset.type]()
