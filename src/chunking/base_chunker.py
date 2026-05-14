"""Abstract base class for document chunking strategies."""

from abc import ABC, abstractmethod

from datasets import Dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from omegaconf import DictConfig

from data.base_loader import BaseLoader


class BaseChunker(ABC):
    """Defines the interface for building chunked Documents from a dataset."""

    @abstractmethod
    def build_documents(
        self, dataset: Dataset, cfg: DictConfig, loader: BaseLoader
    ) -> list[Document]:
        """Produce a flat list of text-split Document chunks."""

    @staticmethod
    def make_splitter(cfg: DictConfig) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=cfg.retrieval.chunk_size,
            chunk_overlap=cfg.retrieval.chunk_overlap,
        )
