"""Abstract base class for document chunking strategies."""

from abc import ABC, abstractmethod

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from omegaconf import DictConfig

from data.base_knowledge_loader import BaseKnowledgeLoader


class BaseChunker(ABC):
    """Defines the interface for building chunked Documents from a knowledge corpus."""

    @abstractmethod
    def build_documents(
        self,
        corpus: list[dict],
        cfg: DictConfig,
        loader: BaseKnowledgeLoader,
    ) -> list[Document]:
        """Produce a flat list of text-split Document chunks from a knowledge corpus."""

    @staticmethod
    def make_splitter(cfg: DictConfig) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=cfg.retrieval.chunk_size,
            chunk_overlap=cfg.retrieval.chunk_overlap,
        )
