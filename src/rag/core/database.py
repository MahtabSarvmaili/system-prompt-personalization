"""
core/database.py

Responsible for fetching raw data from the source dataset.
No chunking, no embedding — just raw retrieval.

All RAG implementations call this the same way; only the chunker
that processes the returned items differs per implementation.
"""

import datasets
from datasets import Dataset


def load_hotpotqa(name: str, config: str, split: str) -> Dataset:
    """
    Load a HotpotQA split from the Hugging Face datasets hub.

    Args:
        name:   Dataset name, e.g. "hotpot_qa".
        config: Dataset config, e.g. "distractor" or "fullwiki".
        split:  Split name, e.g. "train", "validation".

    Returns:
        A Hugging Face Dataset object.
    """
    return datasets.load_dataset(name, config, split=split)