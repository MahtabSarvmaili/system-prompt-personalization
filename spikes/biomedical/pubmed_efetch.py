"""Fetch complete PubMed abstracts via NCBI E-utilities efetch."""

from __future__ import annotations

import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

logger = logging.getLogger(__name__)

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_PMID_RE = re.compile(r"/pubmed/(\d+)", re.IGNORECASE)
_DEFAULT_TOOL = "rag_biomedical_poc"
_DEFAULT_BATCH_SIZE = 20
_DEFAULT_REQUEST_DELAY_S = 0.35
_DEFAULT_TIMEOUT_S = 30.0


def extract_pmids(
    snippets: list[dict[str, Any]] | None = None,
    *,
    documents: list[str] | None = None,
    contexts: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Return unique PubMed IDs referenced by snippets, documents, or contexts."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add_pmid(raw: str) -> None:
        value = raw.strip()
        if not value:
            return
        match = _PMID_RE.search(value)
        pmid = match.group(1) if match else ""
        if not pmid and value.startswith("pmid-"):
            pmid = value.removeprefix("pmid-").strip()
        if pmid and pmid not in seen:
            seen.add(pmid)
            ordered.append(pmid)

    for snippet in snippets or []:
        add_pmid(str(snippet.get("document", "") or ""))

    for document in documents or []:
        add_pmid(str(document))

    for context in contexts or []:
        add_pmid(str(context.get("document_id", "") or ""))
        add_pmid(str(context.get("title", "") or ""))

    return ordered


def _extract_abstract_text(article: ET.Element) -> str:
    abstract = article.find(".//Abstract")
    if abstract is None:
        return ""
    parts: list[str] = []
    for node in abstract.findall("AbstractText"):
        text = "".join(node.itertext()).strip()
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts)


def _extract_title(article: ET.Element) -> str:
    title = article.find(".//ArticleTitle")
    if title is None:
        return ""
    return "".join(title.itertext()).strip()


def parse_pubmed_efetch_xml(xml_text: str) -> dict[str, dict[str, str]]:
    """Parse an efetch XML response into ``{pmid: {title, abstract}}``."""
    root = ET.fromstring(xml_text)
    results: dict[str, dict[str, str]] = {}

    for article in root.findall(".//PubmedArticle"):
        pmid_node = article.find(".//PMID")
        if pmid_node is None or not (pmid_node.text or "").strip():
            continue
        pmid = pmid_node.text.strip()
        title = _extract_title(article)
        abstract = _extract_abstract_text(article)
        results[pmid] = {"title": title, "abstract": abstract}

    return results


def _efetch_batch(
    pmids: list[str],
    *,
    timeout: float = _DEFAULT_TIMEOUT_S,
) -> dict[str, dict[str, str]]:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": os.environ.get("NCBI_TOOL", _DEFAULT_TOOL),
    }
    email = os.environ.get("NCBI_EMAIL")
    if email:
        params["email"] = email
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key

    url = f"{EFETCH_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_TOOL})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        xml_text = response.read().decode("utf-8", errors="replace")
    return parse_pubmed_efetch_xml(xml_text)


def fetch_pubmed_abstracts(
    pmids: list[str],
    *,
    cache: dict[str, dict[str, str]] | None = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    request_delay_s: float = _DEFAULT_REQUEST_DELAY_S,
) -> dict[str, dict[str, str]]:
    """Fetch PubMed title/abstract pairs for the given PMIDs.

    Uses an optional in-memory ``cache`` keyed by PMID. Missing or empty
    abstracts are omitted from the returned mapping.
    """
    if cache is None:
        cache = {}

    to_fetch = [pmid for pmid in pmids if pmid not in cache]
    fetched: dict[str, dict[str, str]] = {}

    for start in range(0, len(to_fetch), batch_size):
        batch = to_fetch[start:start + batch_size]
        if not batch:
            continue
        try:
            fetched.update(_efetch_batch(batch))
        except (urllib.error.URLError, ET.ParseError, TimeoutError) as exc:
            logger.warning("PubMed efetch failed for PMIDs %s: %s", batch, exc)
        if start + batch_size < len(to_fetch):
            time.sleep(request_delay_s)

    cache.update(fetched)
    return {pmid: cache[pmid] for pmid in pmids if pmid in cache and cache[pmid].get("abstract")}


def abstract_records_to_contexts(
    abstracts: dict[str, dict[str, str]],
    *,
    pmids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert fetched abstracts into pipeline context dicts."""
    order = pmids or list(abstracts.keys())
    contexts: list[dict[str, Any]] = []
    for pmid in order:
        record = abstracts.get(pmid)
        if not record:
            continue
        title = record.get("title", "").strip()
        abstract = record.get("abstract", "").strip()
        if not abstract:
            continue
        text = f"{title}\n\n{abstract}" if title else abstract
        contexts.append({
            "document_id": f"pmid-{pmid}",
            "text": text,
            "title": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return contexts


def fetch_abstract_contexts(
    pmids: list[str],
    *,
    cache: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Fetch and format complete PubMed abstracts as context dicts."""
    if not pmids:
        return []
    abstracts = fetch_pubmed_abstracts(pmids, cache=cache)
    return abstract_records_to_contexts(abstracts, pmids=pmids)
