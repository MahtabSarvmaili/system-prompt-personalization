"""Build and persist a vector index from the configured knowledge source.

Run once per RAG type before using run_rag.py:

    python scripts/build_index.py rag=base_rag
    python scripts/build_index.py rag=meta_rag
    python scripts/build_index.py knowledge_source=kilt
    python scripts/build_index.py knowledge_source.path=data/raw/kilt/kilt_knowledgesource.json
"""

import argparse

import hydra
from omegaconf import DictConfig

# Python 3.14: Hydra's LazyCompletionHelp breaks argparse._check_help (% membership test).
_original_check_help = argparse.ArgumentParser._check_help


def _patched_check_help(self, action):
    try:
        _original_check_help(self, action)
    except ValueError as exc:
        if "badly formed help string" not in str(exc):
            raise


argparse.ArgumentParser._check_help = _patched_check_help

from indexing.index_builder import build_index_from_config


@hydra.main(config_path="../conf", config_name="build_index", version_base=None)
def main(cfg: DictConfig) -> None:
    build_index_from_config(cfg)


if __name__ == "__main__":
    main()
