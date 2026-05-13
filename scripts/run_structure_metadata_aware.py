"""
scripts/run_structure_metadata_aware.py

Entry point for the structure and metadata aware RAG.

This file contains only the Hydra boilerplate and the argparse
compatibility patch. All logic lives in the pipeline module.
"""

import argparse

import hydra
from omegaconf import DictConfig

from rag.implementations.structure_metadata_aware import pipeline


# ---------------------------------------------------------------------------
# Hydra 1.3 / Python 3.14 compatibility shim.
# Hydra passes non-string values to argparse help internally, which raises
# in Python 3.14. This patch silences that specific error until Hydra fixes it.
# ---------------------------------------------------------------------------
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
    pipeline.run(cfg)


if __name__ == "__main__":
    main()
