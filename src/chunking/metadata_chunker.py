"""Metadata-preserving chunking that splits each passage individually."""

import logging

from datasets import Dataset
from langchain_core.documents import Document
from omegaconf import DictConfig

from chunking.base_chunker import BaseChunker

logger = logging.getLogger(__name__)


class MetadataChunker(BaseChunker):
    """Splits each passage separately so title metadata stays with its chunks."""

    def build_documents(self, dataset: Dataset, cfg: DictConfig) -> list[Document]:
        text_splitter = self.make_splitter(cfg)
        all_chunks: list[Document] = []
        chunk_counter = 0

        for item in dataset:
            context_titles = item["context"]["title"]
            context_sentences = item["context"]["sentences"]

            for title, sentences in zip(context_titles, context_sentences):
                passage_doc = Document(
                    page_content="\n".join(sentences) + "\n\n",
                    metadata={
                        "sample_id": item["id"],
                        "title": title,
                        "dataset": cfg.dataset.name,
                    },
                )

                passage_chunks = text_splitter.split_documents([passage_doc])

                for chunk in passage_chunks:
                    chunk.metadata["chunk_index"] = chunk_counter
                    chunk_counter += 1
                    all_chunks.append(chunk)

        logger.info(
            "Built %d chunks from %d dataset items.", len(all_chunks), len(dataset)
        )
        return all_chunks
