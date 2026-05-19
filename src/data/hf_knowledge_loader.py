"""Abstract base for knowledge loaders backed by a Hugging Face dataset."""

import hashlib
import json
import logging
import time
from abc import abstractmethod
from collections.abc import Iterator

import datasets
from datasets import Dataset

from core.schemas import KnowledgeArticle
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


# #region agent log
def _dbg(msg: str, data: dict, hyp: str) -> None:
    try:
        with open("debug-90f54d.log", "a", encoding="utf-8") as _f:
            _f.write(json.dumps({"sessionId": "90f54d", "timestamp": int(time.time() * 1000), "location": "hf_knowledge_loader.py", "message": msg, "data": data, "hypothesisId": hyp}) + "\n")
    except Exception:
        pass
# #endregion agent log


def _stable_id(title: str) -> str:
    """Return a short, stable hex id derived from an article title."""
    return hashlib.sha256(title.encode()).hexdigest()[:16]


class HFKnowledgeLoader(BaseKnowledgeLoader):
    """Streams a Hugging Face dataset split as knowledge-base articles.

    Subclasses implement :meth:`_articles_from_row` to extract normalized
    article dicts (``{"id", "title", "text"}`` keys) from each dataset row.

    When ``dedupe_by_title=True`` (the default), each unique article title is
    yielded only once across the entire split, keeping the index compact and
    avoiding duplicate embeddings for articles that appear in many QA rows.
    """

    def __init__(
        self,
        name: str,
        config: str,
        split: str,
        *,
        dedupe_by_title: bool = True,
    ) -> None:
        self._hf_name = name
        self._hf_config = config
        self._hf_split = split
        self._dedupe = dedupe_by_title
        self._dataset: Dataset | None = None

    def _load(self) -> Dataset:
        if self._dataset is None:
            # #region agent log
            _dbg("HFKnowledgeLoader._load called", {"name": self._hf_name, "config": self._hf_config, "split": self._hf_split, "dedupe": self._dedupe}, "H-C")
            # #endregion agent log
            logger.info(
                "Loading HF dataset '%s' config='%s' split='%s' (dedupe=%s).",
                self._hf_name,
                self._hf_config,
                self._hf_split,
                self._dedupe,
            )
            self._dataset = datasets.load_dataset(
                self._hf_name, self._hf_config, split=self._hf_split
            )
        return self._dataset

    @abstractmethod
    def _articles_from_row(self, row: dict) -> Iterator[dict]:
        """Yield normalized article dicts from a single dataset row.

        Each dict must have keys:
          - ``id``    (str) — stable identifier, typically from :func:`_stable_id`
          - ``title`` (str) — article title used for deduplication
          - ``text``  (list[str]) — paragraph / sentence strings
        """
        ...

    def iter_batches(self, batch_size: int) -> Iterator[list[dict]]:
        """Yield batches of unique (when deduping) knowledge articles."""
        dataset = self._load()
        seen_titles: set[str] = set()
        batch: list[dict] = []

        for row in dataset:
            for article in self._articles_from_row(row):
                title = article.get("title", "")
                if not title:
                    continue
                if self._dedupe:
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)

                batch.append(article)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []

        if batch:
            yield batch

        if self._dedupe:
            logger.info(
                "iter_batches complete: %d unique articles from '%s' split '%s'.",
                len(seen_titles),
                self._hf_name,
                self._hf_split,
            )

    def get_article(self, raw_item: dict) -> KnowledgeArticle:
        """Return a :class:`~core.schemas.KnowledgeArticle` for a single normalized entry."""
        return KnowledgeArticle(
            id=raw_item["id"],
            title=raw_item["title"],
            raw=raw_item,
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return the article title paired with its text passages."""
        return [(raw_item["title"], raw_item["text"])]
