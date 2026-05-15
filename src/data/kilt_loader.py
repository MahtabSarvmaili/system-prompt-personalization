"""Loader for the KILT knowledge source (Wikipedia-scale JSONL)."""

import json
import logging

from core.schemas import KnowledgeArticle
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


class KiltLoader(BaseKnowledgeLoader):
    """Loads the KILT knowledge source from a local JSONL file.

    Each line in the file is a JSON object with at minimum:
      - wikipedia_title (str)
      - wikipedia_id (int)
      - text (list[str])  — one string per paragraph
    """

    name = "kilt_knowledge_source"

    def load(self, path: str) -> list[dict]:
        """Read all entries from a KILT JSONL file into a list of dicts."""
        entries: list[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        logger.info("Loaded %d entries from '%s'.", len(entries), path)
        return entries

    def get_article(self, corpus: list[dict], index: int) -> KnowledgeArticle:
        """Return a :class:`~core.schemas.KnowledgeArticle` for one KILT entry."""
        entry = corpus[index]
        return KnowledgeArticle(
            id=str(entry["wikipedia_id"]),
            title=entry["wikipedia_title"],
            raw=entry,
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return the article title paired with its paragraph list."""
        title = raw_item["wikipedia_title"]
        paragraphs: list[str] = raw_item.get("text", [])
        return [(title, paragraphs)]
