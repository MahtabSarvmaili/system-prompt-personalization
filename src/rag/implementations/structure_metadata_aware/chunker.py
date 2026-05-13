"""
implementations/structure_metadata_aware/chunker.py

Strategy: each HotpotQA context passage is converted into a Document
with its title and sample_id preserved as metadata *before* text
splitting occurs. This means every chunk produced by the splitter
inherits the passage's identity, enabling title-based relevance
judgements in evaluation.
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
    text-split Document chunks, each carrying structured metadata.

    Metadata per chunk:
        sample_id   — the HotpotQA item ID the chunk originated from
        title       — the Wikipedia passage title (used for relevance scoring)
        dataset     — the dataset name from config (useful for provenance)
        chunk_index — a globally unique, incrementing index across all chunks

    Args:
        dataset: The full HotpotQA Dataset loaded by core.database.
        cfg:     Hydra DictConfig carrying retrieval and dataset settings.

    Returns:
        A flat list of Documents ready to be added to the vector store.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
    )

    all_chunks: list[Document] = []
    chunk_counter = 0  # Global counter — never reset between items.

    for item in dataset:
        context_titles = item["context"]["title"]
        context_sentences = item["context"]["sentences"]

        for title, sentences in zip(context_titles, context_sentences):
            # Join the sentences for this passage into a single page_content
            # string, preserving sentence-level structure as newlines.
            passage_doc = Document(
                page_content="\n".join(sentences) + "\n\n",
                metadata={
                    "sample_id": item["id"],
                    "title": title,
                    "dataset": cfg.dataset.name,
                },
            )

            # Each passage is split individually so that title metadata
            # stays correctly associated with its own chunks — not leaked
            # across passage boundaries.
            passage_chunks = text_splitter.split_documents([passage_doc])

            for chunk in passage_chunks:
                chunk.metadata["chunk_index"] = chunk_counter
                chunk_counter += 1
                all_chunks.append(chunk)

    logger.info(
        "Built %d chunks from %d dataset items.", len(all_chunks), len(dataset)
    )
    return all_chunks
