"""Knowledge loader for HotpotQA — uses the ``context`` column as the corpus."""

from collections.abc import Iterator

from data.hf_knowledge_loader import HFKnowledgeLoader, _stable_id


class HotpotQAKnowledgeLoader(HFKnowledgeLoader):
    """Builds knowledge-base articles from HotpotQA ``context`` passages.

    Each HotpotQA row contains a ``context`` field with parallel lists:
      - ``context["title"]``     — list of article titles
      - ``context["sentences"]`` — list of sentence lists (one per title)

    Each (title, sentences) pair becomes one normalized article dict.
    """

    name = "hotpotqa_knowledge_source"

    def _articles_from_row(self, row: dict) -> Iterator[dict]:
        context = row.get("context", {})
        titles: list[str] = context.get("title", [])
        all_sentences: list[list[str]] = context.get("sentences", [])

        for title, sentences in zip(titles, all_sentences):
            if not title:
                continue
            # Flatten to a clean list of non-empty strings.
            text = [s for s in sentences if isinstance(s, str) and s.strip()]
            if not text:
                continue
            yield {
                "id": _stable_id(title),
                "title": title,
                "text": text,
            }
