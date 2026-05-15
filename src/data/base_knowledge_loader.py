"""Abstract base class for knowledge-source loaders used during index build."""

from abc import ABC, abstractmethod

from core.schemas import KnowledgeArticle


class BaseKnowledgeLoader(ABC):
    """Defines the interface for loading a knowledge corpus for indexing.

    All concrete subclasses must expose a ``name`` attribute (str) that
    identifies the knowledge source (e.g. ``"kilt_knowledge_source"``).
    This is used by chunkers to tag chunk metadata with the originating source.
    """

    name: str

    @abstractmethod
    def load(self, path: str) -> list[dict]:
        """Load all entries from the knowledge source at ``path``."""
        ...

    @abstractmethod
    def get_article(self, corpus: list[dict], index: int) -> KnowledgeArticle:
        """Return a :class:`~core.schemas.KnowledgeArticle` for one corpus entry."""
        ...

    @abstractmethod
    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return ``(title, sentences)`` pairs from a raw corpus entry."""
        ...
