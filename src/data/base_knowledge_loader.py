"""Abstract base class for knowledge-source loaders used during index build."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from core.schemas import KnowledgeArticle


class BaseKnowledgeLoader(ABC):
    """Defines the interface for loading a knowledge corpus for indexing.

    All concrete subclasses must expose a ``name`` attribute (str) that
    identifies the knowledge source (e.g. ``"kilt_knowledge_source"``).
    This is used by chunkers to tag chunk metadata with the originating source.
    """

    name: str

    @abstractmethod
    def iter_batches(self, batch_size: int) -> Iterator[list[dict]]:
        """Yield successive batches of raw entries from this knowledge source.

        Each yielded list contains at most ``batch_size`` entries.  The final
        batch may be shorter if the source is not evenly divisible.  Source
        connection details (file path, HF dataset id, etc.) are supplied at
        construction time via ``__init__``.
        """
        ...

    @abstractmethod
    def get_article(self, raw_item: dict) -> KnowledgeArticle:
        """Return a :class:`~core.schemas.KnowledgeArticle` for a single raw entry."""
        ...

    @abstractmethod
    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return ``(title, sentences)`` pairs from a raw corpus entry."""
        ...

    def passage_metadata(self, raw_item: dict, passage_index: int) -> dict:
        """Return extra chunk metadata for the passage at ``passage_index``.

        The default implementation returns an empty dict so existing loaders
        need not override this method.  Subclasses may add keys such as
        ``page_num`` that chunkers will forward into stored chunk metadata.
        """
        return {}
