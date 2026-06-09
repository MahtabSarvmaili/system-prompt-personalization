"""Entry point for running any configured RAG strategy."""

import argparse

import hydra
from omegaconf import DictConfig

from core.logging_utils import configure_logging
from rag.rag_factory import get_rag

_original_check_help = argparse.ArgumentParser._check_help


def _patched_check_help(self, action):
    try:
        _original_check_help(self, action)
    except ValueError as exc:
        if "badly formed help string" not in str(exc):
            raise


argparse.ArgumentParser._check_help = _patched_check_help


@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging()
    get_rag(cfg.rag.name, cfg).run(cfg)


if __name__ == "__main__":
    main()
