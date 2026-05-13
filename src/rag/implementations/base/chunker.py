"""
implementations/base/chunker.py

Strategy: concatenates all HotpotQA passages for an item into a single
Document and splits without per-passage metadata.
"""

import logging

from datasets import Dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def build_documents(dataset: Dataset, cfg: DictConfig) -> list[Document]:
    """
    Iterate over every item in the dataset and produce a flat list of
    text-split Document chunks.

    Args:
        dataset: The full HotpotQA Dataset loaded by core.database.
        cfg:     Hydra DictConfig carrying retrieval and dataset settings.

    Returns:
        A flat list of Document chunks ready to be added to the vector store.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
    )

    all_chunks: list[str] = []

    for item in dataset:
        context_titles = item["context"]["title"]
        context_sentences = item["context"]["sentences"]

        # Join all passages for this item into a single string, preserving
        # passage and sentence-level structure as newlines.
        full_text = ""
        for title, sentences in zip(context_titles, context_sentences):
            full_text += f"Title: {title}\nContent: {'\n'.join(sentences)}\n\n"

        if full_text:
            all_chunks += text_splitter.split_text(full_text)

    logger.info(
        "Built %d chunks from %d dataset items.", len(all_chunks), len(dataset)
    )
    return [Document(page_content=chunk) for chunk in all_chunks]