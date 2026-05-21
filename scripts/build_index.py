"""Build and persist a vector index from the configured knowledge source.

Run once per knowledge source / RAG type combination before using run_rag.py.
Interrupted builds resume automatically (vector_store.rebuild=false, the default).

KILT (default):
    python scripts/build_index.py rag=base_rag
    python scripts/build_index.py rag=meta_rag
    python scripts/build_index.py knowledge_source.path=data/raw/kilt/kilt_knowledgesource.json

HotpotQA (streams from Hugging Face):
    python scripts/build_index.py knowledge_source=hotpotqa rag=base_rag
    python scripts/build_index.py knowledge_source=hotpotqa rag=meta_rag

TriviaQA (streams from Hugging Face):
    python scripts/build_index.py knowledge_source=triviaqa rag=base_rag
    python scripts/build_index.py knowledge_source=triviaqa rag=meta_rag

Override split or batch size:
    python scripts/build_index.py knowledge_source=hotpotqa "knowledge_source.split='train[:100]'"
    python scripts/build_index.py knowledge_source.batch_size=500

Note: HF split slices like train[:100] contain brackets that are special in Hydra's
override grammar. Wrap the value in Hydra single-quotes (inner) and shell double-quotes
(outer): "knowledge_source.split='train[:100]'"

Force a clean rebuild (wipes index directory):
    python scripts/build_index.py vector_store.rebuild=true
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

from core.logging_utils import configure_logging
from indexing.index_builder import build_index_from_config


@hydra.main(config_path="../conf", config_name="build_index", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging()
    build_index_from_config(cfg)


if __name__ == "__main__":
    main()
