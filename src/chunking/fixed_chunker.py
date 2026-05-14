"""Fixed-size chunking without per-passage metadata."""

import logging

from datasets import Dataset
from langchain_core.documents import Document
from omegaconf import DictConfig

from chunking.base_chunker import BaseChunker
from data.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class FixedChunker(BaseChunker):
    """Concatenates all passages per item and splits without metadata."""

    def build_documents(
        self, dataset: Dataset, cfg: DictConfig, loader: BaseLoader
    ) -> list[Document]:
        text_splitter = self.make_splitter(cfg)
        all_chunks: list[str] = []

        for i in range(len(dataset)):
            raw = dataset[i]
            full_text = ""
            for title, sentences in loader.extract_passages(raw):
                full_text += f"Title: {title}\nContent: {'\n'.join(sentences)}\n\n"

            if full_text:
                all_chunks += text_splitter.split_text(full_text)

        logger.info(
            "Built %d chunks from %d dataset items.", len(all_chunks), len(dataset)
        )
        return [Document(page_content=chunk) for chunk in all_chunks]
