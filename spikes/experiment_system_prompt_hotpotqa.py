"""Run a brief-vs-verbose system-prompt experiment on three HF datasets.

The pipeline loads these exact Hugging Face datasets directly:

- mandarjoshi/trivia_qa
- chujiezheng/wizard_of_wikipedia
- hotpotqa/hotpot_qa

It samples items from each selected dataset, generates answers under two fixed
system prompts, scores the answers with an LLM judge, and writes aggregate and
per-item JSON results.

Examples:

    uv run python spikes/experiment_system_prompt_hotpotqa.py

    uv run python spikes/experiment_system_prompt_hotpotqa.py \
        --datasets hotpotqa/hotpot_qa --num-items 5 --seed 0

    uv run python spikes/experiment_system_prompt_hotpotqa.py \
        --write-default-config /tmp/system_prompt_pipeline_config.json

    uv run python spikes/experiment_system_prompt_hotpotqa.py \
        --config-file /tmp/system_prompt_pipeline_config.json --validate-config
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from langchain_core.documents import Document

try:
    from spikes.answer_similarity import (
        _add_judge_reasons,
        _format_indexed_candidate_answers,
        _parse_judge_scores,
        _rank_candidates_from_scores,
    )
    from spikes.system_prompt_generator import static_system_prompt
except ModuleNotFoundError:
    from answer_similarity import (  # type: ignore
        _add_judge_reasons,
        _format_indexed_candidate_answers,
        _parse_judge_scores,
        _rank_candidates_from_scores,
    )
    from system_prompt_generator import static_system_prompt  # type: ignore


# ---------------------------------------------------------------------------
# System prompts - the only variable between the two prompt conditions.
# ---------------------------------------------------------------------------

BRIEF_SYSTEM_PROMPT = static_system_prompt()

VERBOSE_SYSTEM_PROMPT = """\
You are a precise and formal research assistant. When answering questions, follow
these rules strictly:

1. Base every claim exclusively on the provided context passages. Do not draw on
   outside knowledge under any circumstances.
2. Keep responses concise: one to three sentences unless the question requires more.
3. Use a formal, neutral tone. Avoid colloquialisms, hedging filler ("I think",
   "it seems"), and conversational phrasing.
4. If the answer can be stated as a single entity, date, or short phrase, prefer
   that form over a longer explanation.
5. If the context does not contain enough information to answer, state explicitly:
   "The provided context does not contain sufficient information to answer this question."
6. Do not repeat the question or restate the context before giving the answer.
"""

PROMPT_NAMES = ["brief", "verbose"]


# ---------------------------------------------------------------------------
# LLM-as-a-judge prompts.
# ---------------------------------------------------------------------------

_JUDGE_SCORE_PROMPT = """\
You are an impartial evaluator scoring candidate answers to a factual question.

## Question
{question}

## Acceptable Golden Answers
{golden_answer}

## Candidate Answers
{candidate_answers}

## Task
For each candidate index, assign a real-valued score between 0 and 1 indicating how
well the candidate answers the question using the acceptable golden answers as the
factual reference. A candidate may match any listed golden answer or alias.

Evaluation criteria (in order):
1. Factual agreement with at least one golden answer.
2. Completeness: includes the important information needed to answer the question.
3. Directness: answers the user's question without irrelevant or evasive content.
4. Clarity: is understandable and appropriately specific.

Rules:
- Return ONLY a JSON object.
- Output JSON schema exactly:
{{
  "scores": [
    {{"index": 0, "score": 0.85}},
    {{"index": 1, "score": 0.30}}
  ]
}}
- The scores array must contain exactly {candidate_count} entries.
- Each entry's `index` must be an integer from 0 to candidate_count - 1 and appear exactly once.
- Do not include any keys other than `index` and `score`.
- Do not use markdown fences.
- Do not use smart quotes or any extra formatting.
"""


# ---------------------------------------------------------------------------
# Defaults / config.
# ---------------------------------------------------------------------------

TRIVIA_QA_NAME = "mandarjoshi/trivia_qa"
WIZARD_OF_WIKIPEDIA_NAME = "chujiezheng/wizard_of_wikipedia"
HOTPOTQA_NAME = "hotpotqa/hotpot_qa"
SUPPORTED_DATASET_NAMES = {
    TRIVIA_QA_NAME,
    WIZARD_OF_WIKIPEDIA_NAME,
    HOTPOTQA_NAME,
}

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_NUM_ITEMS = 100
DEFAULT_SEED = 42
DEFAULT_MAX_CONTEXT_DOCS = 8
TIE_THRESHOLD = 0.01
RESULTS_DIR = Path("spikes/results")

DEFAULT_PIPELINE_CONFIG: dict[str, Any] = {
    "model": {
        "backend": "vllm",
        "name": DEFAULT_MODEL,
        "base_url": DEFAULT_BASE_URL,
        "think": False,
    },
    "sampling": {
        "num_items": DEFAULT_NUM_ITEMS,
        "seed": DEFAULT_SEED,
    },
    "datasets": [
        {
            "name": TRIVIA_QA_NAME,
            "config": "rc",
            "split": "validation",
        },
        {
            "name": WIZARD_OF_WIKIPEDIA_NAME,
            "config": "default",
            "split": "validation",
        },
        {
            "name": HOTPOTQA_NAME,
            "config": "distractor",
            "split": "validation",
        },
    ],
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    config: str | None
    split: str

    @property
    def label(self) -> str:
        if self.config:
            return f"{self.name}/{self.config}/{self.split}"
        return f"{self.name}/{self.split}"


# ---------------------------------------------------------------------------
# Config helpers.
# ---------------------------------------------------------------------------


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_PIPELINE_CONFIG)


def load_pipeline_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        config = default_config()
    else:
        with path.open(encoding="utf-8") as fh:
            config = json.load(fh)
    validate_pipeline_config(config)
    return config


def validate_pipeline_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must be a JSON object.")

    model = config.get("model")
    if not isinstance(model, dict):
        raise ValueError("Config must contain a 'model' object.")
    backend = str(model.get("backend", "")).strip()
    if backend not in {"vllm", "ollama"}:
        raise ValueError("model.backend must be either 'vllm' or 'ollama'.")
    if not str(model.get("name", "")).strip():
        raise ValueError("model.name must be a non-empty string.")
    if backend == "vllm" and not str(model.get("base_url", "")).strip():
        raise ValueError("model.base_url is required when model.backend is 'vllm'.")

    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Config must contain a non-empty 'datasets' list.")

    seen: set[tuple[str, str | None, str]] = set()
    for index, raw_spec in enumerate(datasets):
        if not isinstance(raw_spec, dict):
            raise ValueError(f"datasets[{index}] must be an object.")
        name = str(raw_spec.get("name", "")).strip()
        if not name:
            raise ValueError(f"datasets[{index}].name must be non-empty.")
        if name == "facebook/kilt_tasks" or "kilt" in name.lower():
            raise ValueError(
                f"datasets[{index}].name={name!r} is not allowed; use direct HF datasets only."
            )
        if name not in SUPPORTED_DATASET_NAMES:
            raise ValueError(
                f"datasets[{index}].name={name!r} is not supported by this pipeline. "
                f"Supported names: {sorted(SUPPORTED_DATASET_NAMES)}"
            )
        split = str(raw_spec.get("split", "")).strip()
        if not split:
            raise ValueError(f"datasets[{index}].split must be non-empty.")
        config_name = raw_spec.get("config")
        if config_name is not None:
            config_name = str(config_name).strip() or None
        key = (name, config_name, split)
        if key in seen:
            raise ValueError(f"Duplicate dataset spec: {key!r}.")
        seen.add(key)


def write_default_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(default_config(), fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def dataset_specs_from_config(config: dict[str, Any]) -> list[DatasetSpec]:
    specs = []
    for raw_spec in config["datasets"]:
        config_name = raw_spec.get("config")
        if config_name is not None:
            config_name = str(config_name).strip() or None
        specs.append(
            DatasetSpec(
                name=str(raw_spec["name"]).strip(),
                config=config_name,
                split=str(raw_spec["split"]).strip(),
            )
        )
    return specs


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = copy.deepcopy(config)
    model = config.setdefault("model", {})
    sampling = config.setdefault("sampling", {})

    if args.model:
        model["name"] = args.model
    if args.base_url:
        model["base_url"] = args.base_url
    if args.backend:
        model["backend"] = args.backend
    if args.think is not None:
        model["think"] = args.think
    if args.num_items is not None:
        sampling["num_items"] = args.num_items
    if args.seed is not None:
        sampling["seed"] = args.seed

    validate_pipeline_config(config)
    return config


def filter_dataset_specs(
    specs: list[DatasetSpec],
    dataset_filter: str | None,
) -> list[DatasetSpec]:
    if not dataset_filter:
        return specs

    requested = [name.strip() for name in dataset_filter.split(",") if name.strip()]
    if not requested:
        return specs

    unknown = sorted(set(requested) - {spec.name for spec in specs})
    if unknown:
        raise ValueError(
            "Requested dataset(s) are not present in config: "
            + ", ".join(unknown)
        )

    requested_set = set(requested)
    return [spec for spec in specs if spec.name in requested_set]


# ---------------------------------------------------------------------------
# Data loading and normalization.
# ---------------------------------------------------------------------------


def load_dataset_items(
    specs: list[DatasetSpec],
    *,
    num_items: int,
    seed: int,
    max_context_docs: int = DEFAULT_MAX_CONTEXT_DOCS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and normalize a deterministic sample from each dataset spec."""
    items: list[dict[str, Any]] = []
    load_summary: dict[str, Any] = {
        "requested_num_items_per_dataset": num_items,
        "datasets": {},
    }

    for spec in specs:
        print(f"Loading {num_items} item(s) from {spec.label}...", flush=True)
        dataset = _load_hf_dataset(spec)
        total = len(dataset)
        indices = _sample_indices(total, num_items, seed, spec)

        dataset_items: list[dict[str, Any]] = []
        skipped = 0
        for idx in indices:
            normalized = normalize_row(
                dict(dataset[idx]),
                spec,
                row_index=idx,
                max_context_docs=max_context_docs,
            )
            if normalized is None:
                skipped += 1
                continue
            dataset_items.append(normalized)

        items.extend(dataset_items)
        load_summary["datasets"][spec.name] = {
            "config": spec.config,
            "split": spec.split,
            "total_rows": total,
            "sampled_rows": len(indices),
            "normalized_items": len(dataset_items),
            "skipped_items": skipped,
        }
        print(
            f"  Loaded {len(dataset_items)} normalized item(s) from {spec.name}; "
            f"skipped {skipped}.",
            flush=True,
        )

    return items, load_summary


def _load_hf_dataset(spec: DatasetSpec) -> Any:
    import datasets

    if spec.config:
        return datasets.load_dataset(spec.name, spec.config, split=spec.split)
    return datasets.load_dataset(spec.name, split=spec.split)


def _sample_indices(total: int, num_items: int, seed: int, spec: DatasetSpec) -> list[int]:
    if total <= 0 or num_items <= 0:
        return []
    rng = random.Random(f"{seed}:{spec.name}:{spec.config}:{spec.split}")
    sample_size = min(num_items, total)
    return sorted(rng.sample(range(total), sample_size))


def normalize_row(
    raw: dict[str, Any],
    spec: DatasetSpec,
    *,
    row_index: int,
    max_context_docs: int,
) -> dict[str, Any] | None:
    if spec.name == HOTPOTQA_NAME:
        item = normalize_hotpotqa_row(raw, spec, row_index=row_index)
    elif spec.name == TRIVIA_QA_NAME:
        item = normalize_triviaqa_row(
            raw,
            spec,
            row_index=row_index,
            max_context_docs=max_context_docs,
        )
    elif spec.name == WIZARD_OF_WIKIPEDIA_NAME:
        item = normalize_wizard_row(
            raw,
            spec,
            row_index=row_index,
            max_context_docs=max_context_docs,
        )
    else:
        raise ValueError(f"Unsupported dataset: {spec.name!r}")

    if item is None:
        return None
    if not item["question"].strip() or not item["gold_answers"]:
        return None

    docs = item["context_docs"]
    item["context_mode"] = "provided_context" if docs else "question_only"
    item["context_titles"] = _unique_nonempty(
        str(doc.metadata.get("title", "")).strip()
        for doc in docs
        if isinstance(doc.metadata, dict)
    )
    return item


def normalize_hotpotqa_row(
    raw: dict[str, Any],
    spec: DatasetSpec,
    *,
    row_index: int,
) -> dict[str, Any] | None:
    answer = _clean_text(raw.get("answer"))
    docs = hotpotqa_context_docs(raw)
    return {
        "dataset_name": spec.name,
        "dataset_config": spec.config,
        "dataset_split": spec.split,
        "row_index": row_index,
        "id": _clean_text(raw.get("id")) or f"{spec.name}:{row_index}",
        "question": _clean_text(raw.get("question")),
        "gold_answers": _unique_nonempty([answer]),
        "context_docs": docs,
        "raw": raw,
    }


def hotpotqa_context_docs(raw: dict[str, Any]) -> list[Document]:
    support_titles = set(_string_list(raw.get("supporting_facts", {}).get("title")))
    context = raw.get("context", {})
    titles = _string_list(context.get("title") if isinstance(context, dict) else [])
    sentence_groups = context.get("sentences", []) if isinstance(context, dict) else []
    if not isinstance(sentence_groups, list):
        sentence_groups = []

    docs = []
    seen: set[str] = set()
    for title, sentences in zip(titles, sentence_groups):
        if support_titles and title not in support_titles:
            continue
        if title in seen:
            continue
        text = "\n".join(_string_list(sentences))
        if not text.strip():
            continue
        seen.add(title)
        docs.append(
            Document(
                page_content=f"Title: {title}\n{text}".strip(),
                metadata={"title": title, "source": "hotpotqa_context"},
            )
        )

    if docs:
        return docs

    # Fullwiki/test rows may not expose usable supporting facts. Fall back to
    # all provided context passages rather than dropping context entirely.
    for title, sentences in zip(titles, sentence_groups):
        if title in seen:
            continue
        text = "\n".join(_string_list(sentences))
        if not text.strip():
            continue
        seen.add(title)
        docs.append(
            Document(
                page_content=f"Title: {title}\n{text}".strip(),
                metadata={"title": title, "source": "hotpotqa_context_fallback"},
            )
        )
    return docs


def normalize_triviaqa_row(
    raw: dict[str, Any],
    spec: DatasetSpec,
    *,
    row_index: int,
    max_context_docs: int,
) -> dict[str, Any] | None:
    answer = raw.get("answer")
    gold_answers: list[str] = []
    if isinstance(answer, dict):
        gold_answers.extend(_string_list(answer.get("value")))
        gold_answers.extend(_string_list(answer.get("aliases")))
        gold_answers.extend(_string_list(answer.get("normalized_aliases")))
    else:
        gold_answers.extend(_string_list(answer))

    docs = []
    docs.extend(
        docs_from_parallel_block(
            raw.get("entity_pages"),
            source="triviaqa_entity_pages",
            title_keys=("title", "filename"),
            text_keys=("wiki_context",),
            max_docs=max_context_docs,
        )
    )
    if len(docs) < max_context_docs:
        docs.extend(
            docs_from_parallel_block(
                raw.get("search_results"),
                source="triviaqa_search_results",
                title_keys=("title", "url", "filename"),
                text_keys=("search_context", "description"),
                max_docs=max_context_docs - len(docs),
            )
        )

    return {
        "dataset_name": spec.name,
        "dataset_config": spec.config,
        "dataset_split": spec.split,
        "row_index": row_index,
        "id": _clean_text(raw.get("question_id")) or f"{spec.name}:{row_index}",
        "question": _clean_text(raw.get("question")),
        "gold_answers": _unique_nonempty(gold_answers),
        "context_docs": dedupe_docs(docs)[:max_context_docs],
        "raw": raw,
    }


def normalize_wizard_row(
    raw: dict[str, Any],
    spec: DatasetSpec,
    *,
    row_index: int,
    max_context_docs: int,
) -> dict[str, Any] | None:
    posts = _string_list(raw.get("post"))
    responses = _string_list(raw.get("response"))
    if not posts or not responses:
        return None

    turn_index = min(len(posts), len(responses)) - 1
    question = posts[turn_index]
    gold_answer = responses[turn_index]
    topics = _string_list(raw.get("topics"))
    topic = topics[turn_index] if turn_index < len(topics) else ""

    knowledge = raw.get("knowledge")
    aligned_knowledge: Any = []
    if isinstance(knowledge, list) and turn_index < len(knowledge):
        aligned_knowledge = knowledge[turn_index]
    else:
        aligned_knowledge = knowledge

    docs = wizard_knowledge_docs(
        aligned_knowledge,
        topic=topic,
        max_docs=max_context_docs,
    )

    return {
        "dataset_name": spec.name,
        "dataset_config": spec.config,
        "dataset_split": spec.split,
        "row_index": row_index,
        "id": f"{spec.name}:{spec.config}:{spec.split}:{row_index}:{turn_index}",
        "question": question,
        "gold_answers": _unique_nonempty([gold_answer]),
        "context_docs": docs,
        "raw": raw,
    }


def wizard_knowledge_docs(
    knowledge: Any,
    *,
    topic: str,
    max_docs: int,
) -> list[Document]:
    docs: list[Document] = []
    for raw_entry in _flatten_strings(knowledge):
        entry = raw_entry.strip()
        if not entry or "no_passages_used" in entry:
            continue
        title = topic
        text = entry
        if "__knowledge__" in entry:
            left, right = entry.split("__knowledge__", 1)
            title = left.strip() or topic
            text = right.strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=f"Title: {title}\n{text}".strip(),
                metadata={"title": title, "source": "wizard_knowledge"},
            )
        )
        if len(docs) >= max_docs:
            break
    return dedupe_docs(docs)


def docs_from_parallel_block(
    block: Any,
    *,
    source: str,
    title_keys: tuple[str, ...],
    text_keys: tuple[str, ...],
    max_docs: int,
) -> list[Document]:
    if max_docs <= 0 or block is None:
        return []
    if isinstance(block, list):
        return docs_from_dict_rows(block, source=source, max_docs=max_docs)
    if not isinstance(block, dict):
        return []

    row_count = max(
        (
            len(value)
            for value in block.values()
            if isinstance(value, list)
        ),
        default=0,
    )
    docs: list[Document] = []
    for idx in range(row_count):
        title = _first_parallel_value(block, title_keys, idx)
        text_parts = [
            _first_parallel_value(block, (key,), idx)
            for key in text_keys
        ]
        text = "\n".join(part for part in text_parts if part)
        if not text.strip():
            continue
        display_title = title or f"{source}:{idx}"
        docs.append(
            Document(
                page_content=f"Title: {display_title}\n{text}".strip(),
                metadata={"title": display_title, "source": source},
            )
        )
        if len(docs) >= max_docs:
            break
    return dedupe_docs(docs)


def docs_from_dict_rows(
    rows: list[Any],
    *,
    source: str,
    max_docs: int,
) -> list[Document]:
    docs = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        title = _clean_text(row.get("title") or row.get("url") or row.get("filename"))
        text = _clean_text(
            row.get("wiki_context")
            or row.get("search_context")
            or row.get("description")
            or row.get("text")
        )
        if not text:
            continue
        display_title = title or f"{source}:{idx}"
        docs.append(
            Document(
                page_content=f"Title: {display_title}\n{text}".strip(),
                metadata={"title": display_title, "source": source},
            )
        )
        if len(docs) >= max_docs:
            break
    return dedupe_docs(docs)


def dedupe_docs(docs: list[Document]) -> list[Document]:
    seen: set[tuple[str, str]] = set()
    unique = []
    for doc in docs:
        title = str(doc.metadata.get("title", "")) if isinstance(doc.metadata, dict) else ""
        key = (title, doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique


def _first_parallel_value(
    block: dict[str, Any],
    keys: tuple[str, ...],
    idx: int,
) -> str:
    for key in keys:
        values = block.get(key)
        if isinstance(values, list) and idx < len(values):
            text = _clean_text(values[idx])
            if text:
                return text
        text = _clean_text(values)
        if text:
            return text
    return ""


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _string_list(value: Any) -> list[str]:
    return [text for text in _flatten_strings(value) if text]


def _flatten_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = _clean_text(value)
        return [cleaned] if cleaned else []
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, dict):
        flattened: list[str] = []
        for nested in value.values():
            flattened.extend(_flatten_strings(nested))
        return flattened
    if isinstance(value, list):
        flattened = []
        for item in value:
            flattened.extend(_flatten_strings(item))
        return flattened
    return []


def _unique_nonempty(values: Any) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        text = _clean_text(value)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(text)
    return output


# ---------------------------------------------------------------------------
# Prompt construction.
# ---------------------------------------------------------------------------


def build_experiment_prompt(question: str, docs: list[Document]) -> str:
    """Build the shared user prompt for a context-grounded or question-only item."""
    if not docs:
        return (
            "Answer the following question directly and concisely.\n\n"
            f"Question:\n{question}"
        )

    from generation.prompt_builder import build_base_prompt

    grounding_header = (
        "Answer using ONLY the provided context. "
        "Do not use outside knowledge. "
        "If the context is insufficient, say so.\n\n"
    )
    return grounding_header + build_base_prompt(question, docs)


# ---------------------------------------------------------------------------
# Answer generation.
# ---------------------------------------------------------------------------


def generate_answers(
    items: list[dict[str, Any]],
    system_prompts: dict[str, str],
    generator: Any,
) -> list[dict[str, Any]]:
    """For each item, generate one answer per system prompt."""
    results = []
    for i, item in enumerate(items, start=1):
        docs = item["context_docs"]
        user_prompt = build_experiment_prompt(item["question"], docs)
        answers: dict[str, str] = {}
        for prompt_name, system_prompt in system_prompts.items():
            print(
                f"  [{i}/{len(items)}] {item['dataset_name']} {prompt_name}: "
                "generating answer...",
                flush=True,
            )
            answers[prompt_name] = generator.generate(
                user_prompt,
                system_prompt=system_prompt,
            ).strip()
        results.append({
            **item,
            "user_prompt": user_prompt,
            "answers": answers,
        })
    return results


# ---------------------------------------------------------------------------
# LLM judge.
# ---------------------------------------------------------------------------


def judge_two_candidates(
    question: str,
    gold_answers: list[str],
    candidates: list[str],
    generator: Any,
) -> dict[str, Any]:
    """Score two candidate answers and return ranked results with reasons."""
    candidate_block = _format_indexed_candidate_answers(candidates)
    golden_answer = format_gold_answers(gold_answers)
    prompt = _JUDGE_SCORE_PROMPT.format(
        question=question,
        golden_answer=golden_answer,
        candidate_answers=candidate_block,
        candidate_count=len(candidates),
    )
    raw_response = generator.generate(prompt).strip()
    parsed = _parse_judge_scores(
        raw_response,
        candidate_count=len(candidates),
        generator=generator,
        question=question,
        golden_answer=golden_answer,
        candidate_answers=candidate_block,
    )
    score_items, reason_metadata = _add_judge_reasons(
        parsed["scores"],
        candidates,
        generator,
        question=question,
        golden_answer=golden_answer,
    )
    rankings = _rank_candidates_from_scores(PROMPT_NAMES, score_items)
    return {
        "raw_response": raw_response,
        "score_items": score_items,
        "rankings": rankings,
        **reason_metadata,
        **({"parse_error": parsed["parse_error"]} if parsed.get("parse_error") else {}),
        **(
            {"original_parse_error": parsed["original_parse_error"]}
            if parsed.get("original_parse_error")
            else {}
        ),
        **(
            {"repair_error": parsed["repair_error"]}
            if parsed.get("repair_error")
            else {}
        ),
    }


def format_gold_answers(gold_answers: list[str]) -> str:
    unique = _unique_nonempty(gold_answers)
    if not unique:
        return "(no golden answer provided)"
    if len(unique) == 1:
        return unique[0]
    return "\n".join(f"- {answer}" for answer in unique)


def score_by_name(judge_result: dict[str, Any]) -> dict[str, float]:
    """Return {prompt_name: score} from a judge result."""
    return {r["name"]: r["score"] for r in judge_result["rankings"]}


# ---------------------------------------------------------------------------
# Scoring and aggregation.
# ---------------------------------------------------------------------------


def determine_winner(
    scores: dict[str, float],
    *,
    threshold: float = TIE_THRESHOLD,
) -> str:
    brief = scores.get("brief", 0.0)
    verbose = scores.get("verbose", 0.0)
    diff = brief - verbose
    if abs(diff) < threshold:
        return "tie"
    return "brief" if diff > 0 else "verbose"


def run_judge_pass(
    item_results: list[dict[str, Any]],
    generator: Any,
) -> list[dict[str, Any]]:
    """Attach judge scores and winner to each item result in place."""
    for i, item in enumerate(item_results, start=1):
        print(
            f"  [{i}/{len(item_results)}] {item['dataset_name']}: judging...",
            flush=True,
        )
        candidates = [item["answers"]["brief"], item["answers"]["verbose"]]
        judge = judge_two_candidates(
            item["question"],
            item["gold_answers"],
            candidates,
            generator,
        )
        item["judge"] = judge
        item["scores"] = score_by_name(judge)
        item["winner"] = determine_winner(item["scores"])
    return item_results


def aggregate_results(item_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-dataset win counts and average judge scores."""
    overall = aggregate_subset(item_results)
    by_dataset: dict[str, dict[str, Any]] = {}
    for dataset_name in sorted({item["dataset_name"] for item in item_results}):
        dataset_items = [
            item for item in item_results
            if item["dataset_name"] == dataset_name
        ]
        by_dataset[dataset_name] = aggregate_subset(dataset_items)
    return {
        **overall,
        "by_dataset": by_dataset,
    }


def aggregate_subset(item_results: list[dict[str, Any]]) -> dict[str, Any]:
    brief_wins = sum(1 for r in item_results if r["winner"] == "brief")
    verbose_wins = sum(1 for r in item_results if r["winner"] == "verbose")
    ties = sum(1 for r in item_results if r["winner"] == "tie")

    scores_brief = [r["scores"].get("brief", 0.0) for r in item_results]
    scores_verbose = [r["scores"].get("verbose", 0.0) for r in item_results]
    context_modes = Counter(r.get("context_mode", "unknown") for r in item_results)
    n = len(item_results)

    return {
        "num_items": n,
        "brief_wins": brief_wins,
        "verbose_wins": verbose_wins,
        "ties": ties,
        "brief_win_rate": brief_wins / n if n else 0.0,
        "verbose_win_rate": verbose_wins / n if n else 0.0,
        "brief_avg_score": sum(scores_brief) / n if n else 0.0,
        "verbose_avg_score": sum(scores_verbose) / n if n else 0.0,
        "context_modes": dict(context_modes),
    }


# ---------------------------------------------------------------------------
# Output.
# ---------------------------------------------------------------------------


def print_summary(summary: dict[str, Any], item_results: list[dict[str, Any]]) -> None:
    """Print aggregate summary and a per-item score table to stdout."""
    n = summary["num_items"]
    print()
    print("=" * 72)
    print("  SYSTEM PROMPT EXPERIMENT - HUGGING FACE PIPELINE")
    print("=" * 72)
    print(f"  Items evaluated  : {n}")
    print(
        f"  Brief wins       : {summary['brief_wins']}  "
        f"(win rate {summary['brief_win_rate']:.0%})"
    )
    print(
        f"  Verbose wins     : {summary['verbose_wins']}  "
        f"(win rate {summary['verbose_win_rate']:.0%})"
    )
    print(f"  Ties             : {summary['ties']}")
    print(f"  Avg score brief  : {summary['brief_avg_score']:.3f}")
    print(f"  Avg score verbose: {summary['verbose_avg_score']:.3f}")
    print(f"  Context modes    : {summary['context_modes']}")

    print()
    print("  Per-dataset summary")
    print("  " + "-" * 68)
    for dataset_name, dataset_summary in summary["by_dataset"].items():
        print(
            f"  {dataset_name:<36} "
            f"n={dataset_summary['num_items']:<4} "
            f"B={dataset_summary['brief_wins']:<4} "
            f"V={dataset_summary['verbose_wins']:<4} "
            f"T={dataset_summary['ties']:<4} "
            f"B_avg={dataset_summary['brief_avg_score']:.3f} "
            f"V_avg={dataset_summary['verbose_avg_score']:.3f}"
        )

    print()
    print(f"  {'#':<3}  {'Dataset':<28}  {'B':>5}  {'V':>5}  {'Winner':<8}  Question")
    print("  " + "-" * 68)
    for i, item in enumerate(item_results, start=1):
        b = item["scores"].get("brief", 0.0)
        v = item["scores"].get("verbose", 0.0)
        w = item["winner"]
        q = item["question"][:44].rstrip() + ("..." if len(item["question"]) > 44 else "")
        print(
            f"  {i:<3}  {item['dataset_name']:<28}  "
            f"{b:>5.3f}  {v:>5.3f}  {w:<8}  {q}"
        )
    print("=" * 72)
    print()


def build_output(
    config: dict[str, Any],
    load_summary: dict[str, Any],
    summary: dict[str, Any],
    item_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the JSON-serializable output record."""
    items_out = []
    for item in item_results:
        judge = item.get("judge", {})
        reasons_by_name: dict[str, str] = {}
        for ranking in judge.get("rankings", []):
            reasons_by_name[ranking["name"]] = ranking.get("reason", "")

        item_out = {
            "dataset_name": item["dataset_name"],
            "dataset_config": item["dataset_config"],
            "dataset_split": item["dataset_split"],
            "row_index": item["row_index"],
            "id": item["id"],
            "question": item["question"],
            "gold_answers": item["gold_answers"],
            "context_titles": item["context_titles"],
            "context_mode": item["context_mode"],
            "answers": item["answers"],
            "scores": item["scores"],
            "winner": item["winner"],
            "judge_reasons": reasons_by_name,
        }
        if judge.get("parse_error"):
            item_out["judge_parse_error"] = judge["parse_error"]
        if judge.get("original_parse_error"):
            item_out["judge_original_parse_error"] = judge["original_parse_error"]
        if judge.get("repair_error"):
            item_out["judge_repair_error"] = judge["repair_error"]
        items_out.append(item_out)

    return {
        "config": config,
        "load_summary": load_summary,
        "summary": summary,
        "items": items_out,
    }


def write_results(output: dict[str, Any], output_dir: Path) -> Path:
    """Write results to a timestamped file and a stable latest file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    timestamped = output_dir / f"system_prompt_pipeline_{timestamp}.json"
    latest = output_dir / "system_prompt_pipeline_latest.json"
    for path in (timestamped, latest):
        with path.open("w", encoding="utf-8") as fh:
            json.dump(output, fh, indent=2, ensure_ascii=False)
    print(f"Results written to {timestamped}")
    return timestamped


# ---------------------------------------------------------------------------
# Generator factory.
# ---------------------------------------------------------------------------


def build_generator_from_config(model_config: dict[str, Any]) -> Any:
    """Create a text generator from the model config."""
    backend = str(model_config.get("backend", "vllm")).strip()
    model = str(model_config.get("name", DEFAULT_MODEL)).strip()
    think = model_config.get("think")
    if think is not None:
        think = bool(think)

    if backend == "vllm":
        from generation.vllm_generator import VllmGenerator

        base_url = str(model_config.get("base_url", DEFAULT_BASE_URL)).strip()
        return VllmGenerator(model, base_url=base_url, think=think)

    if backend == "ollama":
        from generation.ollama_generator import OllamaGenerator

        return OllamaGenerator(model, think=think)

    raise ValueError(f"Unsupported generator backend: {backend!r}")


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare brief vs verbose system prompts on three direct Hugging Face "
            "datasets using optional context and LLM-as-a-judge scoring."
        )
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        default=None,
        help="JSON pipeline config to load. Defaults to the embedded config.",
    )
    parser.add_argument(
        "--write-default-config",
        type=Path,
        default=None,
        help="Write the embedded default config to this path and exit.",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        default=False,
        help="Validate the selected config and exit without loading datasets.",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help=(
            "Comma-separated exact HF dataset names to run, e.g. "
            "'hotpotqa/hotpot_qa' or "
            "'mandarjoshi/trivia_qa,chujiezheng/wizard_of_wikipedia'."
        ),
    )
    parser.add_argument(
        "--num-items",
        type=int,
        default=None,
        help=f"Number of items per selected dataset (default: {DEFAULT_NUM_ITEMS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Random seed for item selection (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--backend",
        choices=["vllm", "ollama"],
        default=None,
        help="Override model backend from config.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Override model name from config (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"Override vLLM server root URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=None,
        help="Enable chain-of-thought support for reasoning models.",
    )
    parser.add_argument(
        "--load-only",
        action="store_true",
        default=False,
        help="Load and normalize selected datasets, then exit before generation.",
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

    if args.write_default_config is not None:
        write_default_config(args.write_default_config)
        print(f"Default config written to {args.write_default_config}")
        return

    config = load_pipeline_config(args.config_file)
    config = apply_cli_overrides(config, args)

    if args.validate_config:
        print("Config is valid.")
        return

    specs = filter_dataset_specs(dataset_specs_from_config(config), args.datasets)
    sampling = config.get("sampling", {})
    num_items = int(sampling.get("num_items", DEFAULT_NUM_ITEMS))
    seed = int(sampling.get("seed", DEFAULT_SEED))

    system_prompts = {
        "brief": BRIEF_SYSTEM_PROMPT,
        "verbose": VERBOSE_SYSTEM_PROMPT,
    }
    run_config: dict[str, Any] = {
        **config,
        "selected_datasets": [
            {
                "name": spec.name,
                "config": spec.config,
                "split": spec.split,
            }
            for spec in specs
        ],
        "system_prompts": {name: sp for name, sp in system_prompts.items()},
    }

    items, load_summary = load_dataset_items(
        specs,
        num_items=num_items,
        seed=seed,
    )
    print(f"Loaded {len(items)} normalized item(s) total.")

    if args.load_only:
        output = {
            "config": run_config,
            "load_summary": load_summary,
            "items": [
                {
                    "dataset_name": item["dataset_name"],
                    "dataset_config": item["dataset_config"],
                    "dataset_split": item["dataset_split"],
                    "row_index": item["row_index"],
                    "id": item["id"],
                    "question": item["question"],
                    "gold_answers": item["gold_answers"],
                    "context_titles": item["context_titles"],
                    "context_mode": item["context_mode"],
                }
                for item in items
            ],
        }
        write_results(output, args.output_dir)
        return

    generator = build_generator_from_config(config["model"])

    print("\nGenerating answers...")
    item_results = generate_answers(items, system_prompts, generator)

    print("\nRunning LLM judge...")
    item_results = run_judge_pass(item_results, generator)

    summary = aggregate_results(item_results)
    print_summary(summary, item_results)

    output = build_output(run_config, load_summary, summary, item_results)
    write_results(output, args.output_dir)


if __name__ == "__main__":
    main()
