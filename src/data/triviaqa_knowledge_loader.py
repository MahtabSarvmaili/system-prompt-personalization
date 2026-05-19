"""Knowledge loader for TriviaQA — uses the ``entity_pages`` column as the corpus."""

from collections.abc import Iterator

from data.hf_knowledge_loader import HFKnowledgeLoader, _stable_id


class TriviaQAKnowledgeLoader(HFKnowledgeLoader):
    """Builds knowledge-base articles from TriviaQA ``entity_pages`` Wikipedia passages.

    Each TriviaQA row contains an ``entity_pages`` field with parallel lists:
      - ``entity_pages["title"]``        — list of article titles
      - ``entity_pages["wiki_context"]`` — list of full article text strings

    Each (title, wiki_context) pair becomes one normalized article dict.
    The ``wiki_context`` string is split on newlines to produce the ``text``
    paragraph list; empty lines are discarded.
    """

    name = "triviaqa_knowledge_source"

    def _articles_from_row(self, row: dict) -> Iterator[dict]:
        entity_pages = row.get("entity_pages", {})
        titles: list[str] = entity_pages.get("title", [])
        wiki_contexts: list[str] = entity_pages.get("wiki_context", [])

        for title, wiki_context in zip(titles, wiki_contexts):
            if not title:
                continue
            # Split full article text into non-empty paragraph lines.
            text = [p for p in wiki_context.splitlines() if p.strip()]
            if not text:
                continue
            yield {
                "id": _stable_id(title),
                "title": title,
                "text": text,
            }
