"""Loader for the KILT knowledge source (Wikipedia-scale JSONL)."""

import json
import logging
from collections.abc import Iterator

from core.schemas import KnowledgeArticle
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


class KiltKnowledgeLoader(BaseKnowledgeLoader):
    """Loads the KILT knowledge source from a local JSONL file.

    Each line in the file is a JSON object with at minimum:
      - wikipedia_title (str)
      - wikipedia_id (int)
      - text (list[str])  — one string per paragraph
    """

    name = "kilt_knowledge_source"

    def __init__(self, path: str) -> None:
        self._path = path

    def iter_batches(self, batch_size: int) -> Iterator[list[dict]]:
        """Yield successive batches of entries from the KILT JSONL file.

        Streams the file line-by-line so only one batch occupies memory at
        a time.  Each batch contains at most ``batch_size`` entries.
        """
        batch: list[dict] = []
        with open(self._path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                batch.append(json.loads(line))
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    def get_article(self, raw_item: dict) -> KnowledgeArticle:
        """Return a :class:`~core.schemas.KnowledgeArticle` for a single KILT entry."""
        return KnowledgeArticle(
            id=str(raw_item["wikipedia_id"]),
            title=raw_item["wikipedia_title"],
            raw=raw_item,
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return the article title paired with its paragraph list."""
        title = raw_item["wikipedia_title"]
        paragraphs: list[str] = raw_item.get("text", [])
        return [(title, paragraphs)]
