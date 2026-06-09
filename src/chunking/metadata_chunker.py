"""Metadata-preserving chunking that splits each passage individually."""

import logging

from langchain_core.documents import Document
from omegaconf import DictConfig

from chunking.base_chunker import BaseChunker
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


class MetadataChunker(BaseChunker):
    """Splits each passage separately so article metadata stays with its chunks."""

    def build_documents(
        self,
        corpus: list[dict],
        cfg: DictConfig,
        loader: BaseKnowledgeLoader,
        *,
        chunk_start_index: int = 0,
    ) -> list[Document]:
        text_splitter = self.make_splitter(cfg)
        all_chunks: list[Document] = []
        chunk_counter = chunk_start_index

        for raw in corpus:
            article = loader.get_article(raw)

            for i, (title, sentences) in enumerate(loader.extract_passages(raw)):
                extra = loader.passage_metadata(raw, i)
                passage_doc = Document(
                    page_content="\n".join(sentences) + "\n\n",
                    metadata={
                        "sample_id": article.id,
                        "title": title,
                        "dataset": loader.name,
                        **extra,
                    },
                )

                passage_chunks = text_splitter.split_documents([passage_doc])

                for chunk in passage_chunks:
                    chunk.metadata["chunk_index"] = chunk_counter
                    chunk_counter += 1
                    all_chunks.append(chunk)

        logger.info(
            "Built %d chunks from %d corpus entries.", len(all_chunks), len(corpus)
        )
        return all_chunks
