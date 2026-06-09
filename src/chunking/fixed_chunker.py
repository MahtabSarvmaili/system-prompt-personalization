"""Fixed-size chunking without per-passage metadata."""

import logging

from langchain_core.documents import Document
from omegaconf import DictConfig

from chunking.base_chunker import BaseChunker
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


class FixedChunker(BaseChunker):
    """Concatenates all passages per article and splits without metadata."""

    def build_documents(
        self,
        corpus: list[dict],
        cfg: DictConfig,
        loader: BaseKnowledgeLoader,
        *,
        chunk_start_index: int = 0,
    ) -> list[Document]:
        text_splitter = self.make_splitter(cfg)
        all_chunks: list[str] = []

        for raw in corpus:
            full_text = ""
            for i, (title, sentences) in enumerate(loader.extract_passages(raw)):
                extra = loader.passage_metadata(raw, i)
                page_line = f"Page: {extra['page_num']}\n" if "page_num" in extra else ""
                full_text += f"Title: {title}\n{page_line}Content: {'\n'.join(sentences)}\n\n"

            if full_text:
                all_chunks += text_splitter.split_text(full_text)

        logger.info(
            "Built %d chunks from %d corpus entries.", len(all_chunks), len(corpus)
        )
        return [Document(page_content=chunk) for chunk in all_chunks]
