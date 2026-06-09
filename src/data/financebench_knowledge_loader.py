"""Knowledge loader for FinanceBench — parses local PDFs with PyMuPDFLoader."""

import hashlib
import logging
import os
from collections.abc import Iterator

from core.schemas import KnowledgeArticle
from data.base_knowledge_loader import BaseKnowledgeLoader

logger = logging.getLogger(__name__)


def _stable_id(doc_name: str) -> str:
    return hashlib.sha256(doc_name.encode()).hexdigest()[:16]


def _doc_name_from_path(pdf_path: str) -> str:
    """Return the document name (stem) from a PDF file path."""
    return os.path.splitext(os.path.basename(pdf_path))[0]


def _parse_pdf(pdf_path: str) -> list[dict]:
    """Load a PDF with PyMuPDFLoader and return a list of per-page dicts."""
    from langchain_community.document_loaders import PyMuPDFLoader

    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load()
    return [
        {
            "page_num": doc.metadata.get("page", i),
            "text": doc.page_content,
        }
        for i, doc in enumerate(pages)
    ]


class FinanceBenchKnowledgeLoader(BaseKnowledgeLoader):
    """Streams FinanceBench PDFs from a local directory as per-page knowledge articles.

    Each PDF becomes one raw item containing all of its pages.  The chunkers
    then split those pages into index chunks.  One PDF is processed per batch
    by default (``batch_size=1``) to keep memory usage low for long filings.

    When ``filtered=True``, only PDFs whose stem matches a ``doc_name`` value
    present in the HuggingFace FinanceBench dataset are indexed.  This is
    useful during development to build a small, targeted index quickly.
    """

    name = "financebench_knowledge_source"

    def __init__(
        self,
        path: str,
        *,
        filtered: bool = False,
        hf_name: str = "PatronusAI/financebench",
        hf_split: str = "train",
    ) -> None:
        self._path = path
        self._filtered = filtered
        self._hf_name = hf_name
        self._hf_split = hf_split
        self._allowed_doc_names: set[str] | None = None

    # ------------------------------------------------------------------
    # Filtered doc set (lazy)
    # ------------------------------------------------------------------

    def _get_allowed_doc_names(self) -> set[str]:
        if self._allowed_doc_names is None:
            import datasets as hf_datasets

            logger.info(
                "filtered=true: loading doc names from '%s' split '%s'.",
                self._hf_name,
                self._hf_split,
            )
            dataset = hf_datasets.load_dataset(
                self._hf_name, split=self._hf_split
            )
            self._allowed_doc_names = {row["doc_name"] for row in dataset}
            logger.info(
                "filtered=true: %d unique doc names loaded.",
                len(self._allowed_doc_names),
            )
        return self._allowed_doc_names

    # ------------------------------------------------------------------
    # PDF enumeration
    # ------------------------------------------------------------------

    def _pdf_paths(self) -> list[str]:
        """Return sorted PDF paths, optionally restricted to the filtered set."""
        all_pdfs = sorted(
            os.path.join(self._path, f)
            for f in os.listdir(self._path)
            if f.lower().endswith(".pdf")
        )
        if not self._filtered:
            return all_pdfs

        allowed = self._get_allowed_doc_names()
        filtered = [p for p in all_pdfs if _doc_name_from_path(p) in allowed]
        logger.info(
            "filtered=true: %d of %d PDFs match HF doc names.",
            len(filtered),
            len(all_pdfs),
        )
        return filtered

    # ------------------------------------------------------------------
    # BaseKnowledgeLoader interface
    # ------------------------------------------------------------------

    def iter_batches(self, batch_size: int) -> Iterator[list[dict]]:
        """Yield batches of parsed PDF items (default one PDF per batch)."""
        pdf_paths = self._pdf_paths()
        logger.info(
            "FinanceBenchKnowledgeLoader: %d PDFs to index (filtered=%s, batch_size=%d).",
            len(pdf_paths),
            self._filtered,
            batch_size,
        )
        batch: list[dict] = []
        for pdf_path in pdf_paths:
            doc_name = _doc_name_from_path(pdf_path)
            logger.debug("Parsing PDF: %s", pdf_path)
            try:
                pages = _parse_pdf(pdf_path)
            except Exception:
                logger.exception("Failed to parse PDF '%s'; skipping.", pdf_path)
                continue

            if not pages:
                logger.warning("PDF '%s' produced no pages; skipping.", pdf_path)
                continue

            batch.append(
                {
                    "id": _stable_id(doc_name),
                    "title": doc_name,
                    "file_path": pdf_path,
                    "pages": pages,
                }
            )
            if len(batch) >= batch_size:
                yield batch
                batch = []

        if batch:
            yield batch

    def get_article(self, raw_item: dict) -> KnowledgeArticle:
        return KnowledgeArticle(
            id=raw_item["id"],
            title=raw_item["title"],
            raw=raw_item,
        )

    def extract_passages(self, raw_item: dict) -> list[tuple[str, list[str]]]:
        """Return one (title, [page_text]) pair per non-empty page."""
        title = raw_item["title"]
        return [
            (title, [page["text"]])
            for page in raw_item["pages"]
            if page["text"].strip()
        ]

    def passage_metadata(self, raw_item: dict, passage_index: int) -> dict:
        """Return ``page_num`` for the passage at ``passage_index``.

        The passage list is filtered to non-empty pages by :meth:`extract_passages`,
        so we rebuild the same filter here to keep indices consistent.
        """
        non_empty = [p for p in raw_item["pages"] if p["text"].strip()]
        if passage_index < len(non_empty):
            return {"page_num": non_empty[passage_index]["page_num"]}
        return {}
