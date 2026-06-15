"""vLLM OpenAI-compatible REST client for text embeddings."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from langchain_core.embeddings import Embeddings

from embeddings.base_embedder import BaseEmbedder

_DEFAULT_BASE_URL = "http://localhost:8001"
_DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
_DEFAULT_TIMEOUT = 300.0


class _VllmEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str,
        *,
        base_url: str,
        timeout: float,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return _request_embeddings(
            self._base_url,
            self._model_name,
            texts,
            timeout=self._timeout,
        )

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class VllmEmbedder(BaseEmbedder):
    """Calls a vLLM server via its OpenAI-compatible ``/v1/embeddings`` API."""

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        *,
        base_url: str = _DEFAULT_BASE_URL,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self._client = _VllmEmbeddings(
            model_name,
            base_url=base_url,
            timeout=timeout,
        )

    @property
    def client(self) -> Embeddings:
        return self._client

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)


def _request_embeddings(
    base_url: str,
    model_name: str,
    texts: list[str],
    *,
    timeout: float,
) -> list[list[float]]:
    payload = json.dumps({
        "model": model_name,
        "input": texts,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"vLLM embeddings request failed ({exc.code}): {detail}"
        ) from exc

    try:
        items = data["data"]
        ordered = sorted(items, key=lambda item: item["index"])
        return [item["embedding"] for item in ordered]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected vLLM embeddings response shape: {data!r}") from exc
