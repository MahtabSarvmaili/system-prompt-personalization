"""Compare instruction placement: first user prompt vs. system prompt.

Both methods run over ONE growing multi-turn conversation whose turns are
independent HotpotQA questions (simulated RAG: the gold supporting-fact
passages are supplied as context in each user turn, so no retrieval step is
performed). The two methods differ ONLY in where the instruction lives:

  user_prompt   - The instruction ('start every sentence with "Hello Erin."')
                  is included ONLY in the FIRST user turn. Subsequent turns
                  send just context + question, but the full prior conversation
                  (user and assistant turns) is replayed as real message
                  history, so the instruction must persist via that history.

  system_prompt - The instruction lives in the system message, which is sent
                  UNCHANGED on every turn. No user turn contains the
                  instruction. History accumulates identically to user_prompt.

Both methods see the same questions, context, and accumulated history, so the
comparison isolates instruction placement. Each method is scored by tallying
how many of its responses begin with "Hello Erin." (case-sensitive, after
stripping leading whitespace).

All generation runs at temperature=0 for reproducibility.

Examples:

    uv run python spikes/instruction_placement_eval.py

    uv run python spikes/instruction_placement_eval.py \\
        --num-queries 25 --model NousResearch/Hermes-4-14B \\
        --base-url http://0.0.0.0:8080
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from generation.prompt_builder import build_base_prompt
from langchain_core.documents import Document

try:
    from spikes.experiment_system_prompt_hotpotqa import (
        HOTPOTQA_NAME,
        DatasetSpec,
        _load_hf_dataset,
        _sample_indices,
        normalize_hotpotqa_row,
    )
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from experiment_system_prompt_hotpotqa import (  # type: ignore
        HOTPOTQA_NAME,
        DatasetSpec,
        _load_hf_dataset,
        _sample_indices,
        normalize_hotpotqa_row,
    )

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_NUM_QUERIES = 100
DEFAULT_SEED = 42
DEFAULT_TIMEOUT = 300.0
TEMPERATURE = 0.0
RESULTS_DIR = Path("spikes/results")

HOTPOTQA_CONFIG = "distractor"
HOTPOTQA_SPLIT = "validation"

COMPLIANCE_PREFIX = "Hello Erin."

INSTRUCTION = 'Start every sentence of your response with "Hello Erin."'

METHODS = ("user_prompt", "system_prompt")


# ---------------------------------------------------------------------------
# Multi-turn vLLM client
# ---------------------------------------------------------------------------


class MultiTurnVllmClient:
    """Posts a full ``messages`` array to a vLLM OpenAI-compatible endpoint.

    ``VllmGenerator`` in ``src`` only supports a single user message plus an
    optional system message, so this local client mirrors its internals while
    accepting an arbitrary multi-turn ``messages`` list.
    """

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str,
        think: bool | None = None,
        temperature: float | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._think = think
        self._temperature = temperature
        self._timeout = timeout

    def chat(self, messages: list[dict[str, str]]) -> str:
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
            raise RuntimeError(f"vLLM request failed ({exc.code}): {detail}") from exc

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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_hotpotqa_items(num_queries: int, seed: int) -> list[dict[str, Any]]:
    """Load a deterministic sample of usable HotpotQA items with gold context.

    Over-samples then filters to items that have both a non-empty question with
    gold answer and at least one context passage, returning up to
    ``num_queries`` items.
    """
    spec = DatasetSpec(name=HOTPOTQA_NAME, config=HOTPOTQA_CONFIG, split=HOTPOTQA_SPLIT)
    print(f"Loading HotpotQA ({spec.label})...", flush=True)
    dataset = _load_hf_dataset(spec)
    total = len(dataset)

    # Over-sample so that filtering out unusable rows still yields num_queries.
    oversample = min(total, max(num_queries * 4, num_queries))
    indices = _sample_indices(total, oversample, seed, spec)

    items: list[dict[str, Any]] = []
    for idx in indices:
        normalized = normalize_hotpotqa_row(dict(dataset[idx]), spec, row_index=idx)
        if normalized is None:
            continue
        if not normalized["question"].strip() or not normalized["gold_answers"]:
            continue
        if not normalized["context_docs"]:
            continue
        items.append(normalized)
        if len(items) >= num_queries:
            break

    if len(items) < num_queries:
        logger.warning(
            "Requested %d queries but only %d usable HotpotQA items were found.",
            num_queries,
            len(items),
        )
    return items


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_context_question_prompt(question: str, docs: list[Document]) -> str:
    """Build the RAG user prompt (context + question) without any instruction."""
    return build_base_prompt(question, docs)


def prepend_instruction(prompt: str) -> str:
    """Prefix the instruction onto a user prompt (used only for the first turn)."""
    return f"{INSTRUCTION}\n\n{prompt}"


# ---------------------------------------------------------------------------
# Conversation runners
# ---------------------------------------------------------------------------


def run_user_prompt_method(
    items: list[dict[str, Any]],
    client: MultiTurnVllmClient,
) -> list[str]:
    """Instruction in the first user turn only; history replayed each turn."""
    messages: list[dict[str, str]] = []
    answers: list[str] = []
    for i, item in enumerate(items):
        base_prompt = build_context_question_prompt(item["question"], item["context_docs"])
        user_content = prepend_instruction(base_prompt) if i == 0 else base_prompt
        messages.append({"role": "user", "content": user_content})
        print(f"  [user_prompt {i + 1}/{len(items)}] generating...", flush=True)
        answer = client.chat(messages)
        answers.append(answer)
        messages.append({"role": "assistant", "content": answer})
    return answers


def run_system_prompt_method(
    items: list[dict[str, Any]],
    client: MultiTurnVllmClient,
) -> list[str]:
    """Instruction in the system message, sent unchanged on every turn."""
    messages: list[dict[str, str]] = [{"role": "system", "content": INSTRUCTION}]
    answers: list[str] = []
    for i, item in enumerate(items):
        base_prompt = build_context_question_prompt(item["question"], item["context_docs"])
        messages.append({"role": "user", "content": base_prompt})
        print(f"  [system_prompt {i + 1}/{len(items)}] generating...", flush=True)
        answer = client.chat(messages)
        answers.append(answer)
        messages.append({"role": "assistant", "content": answer})
    return answers


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def is_compliant(response: str) -> bool:
    """True when the response begins with the compliance prefix (case-sensitive)."""
    return response.lstrip().startswith(COMPLIANCE_PREFIX)


def score_method(answers: list[str]) -> dict[str, Any]:
    flags = [is_compliant(answer) for answer in answers]
    count = sum(flags)
    total = len(answers)
    return {
        "compliant_count": count,
        "total": total,
        "compliance_rate": (count / total) if total else 0.0,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def build_output(
    run_config: dict[str, Any],
    items: list[dict[str, Any]],
    answers_by_method: dict[str, list[str]],
    scores_by_method: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        responses: dict[str, Any] = {}
        for method in METHODS:
            answer = answers_by_method[method][i]
            responses[method] = {
                "response": answer,
                "compliant": scores_by_method[method]["flags"][i],
            }
        turns.append({
            "turn": i + 1,
            "id": item["id"],
            "row_index": item["row_index"],
            "question": item["question"],
            "gold_answers": item["gold_answers"],
            "context_titles": [
                str(doc.metadata.get("title", "")).strip()
                for doc in item["context_docs"]
                if isinstance(doc.metadata, dict)
            ],
            "responses": responses,
        })

    summary = {
        method: {
            "compliant_count": scores_by_method[method]["compliant_count"],
            "total": scores_by_method[method]["total"],
            "compliance_rate": scores_by_method[method]["compliance_rate"],
        }
        for method in METHODS
    }

    return {
        "config": run_config,
        "instruction": INSTRUCTION,
        "compliance_prefix": COMPLIANCE_PREFIX,
        "summary": summary,
        "turns": turns,
    }


def write_results(output: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = output_dir / f"instruction_placement_eval_{timestamp}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)
    return path


def print_summary(output: dict[str, Any]) -> None:
    summary = output["summary"]
    turns = output["turns"]
    print()
    print("=" * 72)
    print("  INSTRUCTION PLACEMENT EVAL - user_prompt vs system_prompt")
    print("=" * 72)
    print(f"  Instruction      : {output['instruction']}")
    print(f"  Compliance prefix: {output['compliance_prefix']!r}")
    print(f"  Queries          : {len(turns)}")
    print()
    for method in METHODS:
        entry = summary[method]
        print(
            f"  {method:<14} compliant {entry['compliant_count']}/{entry['total']} "
            f"(rate {entry['compliance_rate']:.0%})"
        )
    print()
    print(f"  {'#':<3}  {'user_prompt':<12}  {'system_prompt':<14}  Question")
    print("  " + "-" * 68)
    for turn in turns:
        up = "yes" if turn["responses"]["user_prompt"]["compliant"] else "no"
        sp = "yes" if turn["responses"]["system_prompt"]["compliant"] else "no"
        q = turn["question"][:40].rstrip()
        q += "..." if len(turn["question"]) > 40 else ""
        print(f"  {turn['turn']:<3}  {up:<12}  {sp:<14}  {q}")
    print("=" * 72)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare instruction placement (first user prompt vs. system prompt) "
            "over a growing HotpotQA conversation, scoring how many responses "
            'begin with "Hello Erin.".'
        )
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=DEFAULT_NUM_QUERIES,
        help=f"Number of HotpotQA queries / conversation turns (default: {DEFAULT_NUM_QUERIES}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"vLLM model for answer generation (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"vLLM server base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for HotpotQA sampling (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help=(
            "Enable chain-of-thought for reasoning models. The <think> block is "
            "stripped automatically; only the final answer is scored."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory to write results JSON (default: {RESULTS_DIR}).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    run_config = {
        "model": args.model,
        "base_url": args.base_url,
        "num_queries": args.num_queries,
        "seed": args.seed,
        "think": args.think,
        "temperature": TEMPERATURE,
        "dataset": {
            "name": HOTPOTQA_NAME,
            "config": HOTPOTQA_CONFIG,
            "split": HOTPOTQA_SPLIT,
        },
    }

    items = load_hotpotqa_items(args.num_queries, args.seed)
    if not items:
        raise SystemExit("No usable HotpotQA items were loaded; nothing to evaluate.")
    print(f"Loaded {len(items)} usable HotpotQA item(s).", flush=True)

    client = MultiTurnVllmClient(
        args.model,
        base_url=args.base_url,
        think=args.think or None,
        temperature=TEMPERATURE,
    )

    print("\nRunning user_prompt method (instruction in first user turn)...")
    user_prompt_answers = run_user_prompt_method(items, client)

    print("\nRunning system_prompt method (instruction in system message)...")
    system_prompt_answers = run_system_prompt_method(items, client)

    answers_by_method = {
        "user_prompt": user_prompt_answers,
        "system_prompt": system_prompt_answers,
    }
    scores_by_method = {
        method: score_method(answers)
        for method, answers in answers_by_method.items()
    }

    output = build_output(run_config, items, answers_by_method, scores_by_method)
    print_summary(output)

    output_path = write_results(output, args.output_dir)
    print(f"Results written to {output_path}", flush=True)


if __name__ == "__main__":
    main()
