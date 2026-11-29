"""vLLM OpenAI-compatible REST client for text generation."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from generation.base_generator import BaseGenerator

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://localhost:8000"
_DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
_DEFAULT_TIMEOUT = 300.0


class VllmGenerator(BaseGenerator):
    """Calls a vLLM server via its OpenAI-compatible ``/v1/chat/completions`` API.

    Args:
        model_name: Model id as registered with the vLLM server.
        base_url: vLLM server root URL (without ``/v1``).
        think: When set, passes ``chat_template_kwargs.enable_thinking`` so
            Qwen3-style models can enable or disable chain-of-thought. ``None``
            omits the flag and uses the server default.
        temperature: Sampling temperature passed to the model. ``None`` omits
            the parameter and uses the server default. Set to ``0.0`` for
            fully deterministic (greedy) decoding.
        timeout: HTTP request timeout in seconds.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        *,
        base_url: str = _DEFAULT_BASE_URL,
        think: bool | None = None,
        temperature: float | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._think = think
        self._temperature = temperature
        self._timeout = timeout

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            return self._chat_completion(messages, think=self._think)
        except Exception as exc:
            if self._think is not None and _is_thinking_error(exc):
                logger.warning(
                    "vLLM model %r rejected thinking mode; retrying without it.",
                    self._model_name,
                )
                return self._chat_completion(messages, think=None)
            raise

    def _chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        think: bool | None,
    ) -> str:
        body: dict[str, object] = {
            "model": self._model_name,
            "messages": messages,
        }
        if think is not None:
            body["chat_template_kwargs"] = {"enable_thinking": think}
        if self._temperature is not None:
            body["temperature"] = self._temperature

        payload = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"vLLM request failed ({exc.code}): {detail}"
            ) from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected vLLM response shape: {data!r}") from exc

        if content is None:
            return ""
        return _extract_answer(str(content))


_REDACTED_THINKING_END = "</" + "redacted_thinking>"
_THINK_END = "</" + "think>"


def _extract_answer(content: str) -> str:
    """Drop chain-of-thought; keep only text after the thinking close tag."""
    for tag in (_REDACTED_THINKING_END, _THINK_END):
        if tag in content:
            return content.split(tag, 1)[1].strip()
    return content.strip()


def _is_thinking_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in ("chat_template_kwargs", "enable_thinking", "thinking", "unsupported")
    )


def _is_context_length_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in (
            "exceed_context_size_error",
            "available context size",
            "exceeds the available context size",
            "maximum context length",
            "context_length_exceeded",
            "context length exceeded",
            "input too long",
            "exceeds the model",
            "exceeds model",
            "token limit",
            "too many tokens",
        )
    )
