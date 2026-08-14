"""Evaluate all persona-history system prompt methods on the biomedical dataset.

Compares ten system prompt strategies using the rubric judge. All LLM calls
run at temperature=0 for reproducibility. No cosine similarity or BERTScore
is computed; evaluation relies entirely on the rubric judge.

Generation outputs are cached under ``spikes/results/biomedical_eval/conversations/``
keyed by conversation index and generation model. Evaluation results are cached
under ``spikes/results/biomedical_eval/evaluations/`` keyed by generation model,
judge model, judge mode, think flags, static_only, and pairwise_swap. Re-runs
with the same configuration reuse both caches; pass ``--force-reevaluate`` to
redo judging.

System prompts tested:
  Baselines (2):
    static               — generic helpful-assistant prompt
    misleading_static    — deliberately vague/evasive prompt

  With history — generated vs. template (8):
    structured_persona_and_history          (LLM-generated)
    structured_persona_and_history_template (fixed template)
    freeform_persona_and_history            (LLM-generated)
    freeform_persona_and_history_template   (fixed template)
    emg_persona_and_history                 (LLM-generated)
    emg_persona_and_history_template        (fixed template)
    mem0g_persona_and_history               (LLM-generated)
    mem0g_persona_and_history_template      (fixed template)

Examples:

    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py

    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --conversation-start 2

    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --conversation-start 0 --conversation-end 9 \\
        --judge-model NousResearch/Hermes-4-14B \\
        --judge-base-url http://0.0.0.0:8080

    # Step 1 — cache generation data without running the judge:
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --generate-only

    # Step 2 — dump all rubric judge prompts to files (no LLM calls made):
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --evaluate-only --judge-mode rubric-only \\
        --dump-judge-queries

    # Fill in spikes/results/biomedical_eval/dump/responses/... manually, then:

    # Step 3 — load the filled responses and produce a results JSON:
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --evaluate-only --judge-mode rubric-only \\
        --load-judge-responses

    # Re-run judges even when evaluation results are already cached:
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --evaluate-only --force-reevaluate

    # Static baseline only (skip misleading + all personalized methods):
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --static-only

    # Only run conversations with exactly 4 QA turns, capped at 5 of them:
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --num-turns 4 --num-conversations 5

    # Re-generate with a different model on the same conversation set and
    # per-conversation trimmed_turns as an existing Hermes-4-14B cache:
    PYTHONPATH=src:. python spikes/biomedical_persona_eval.py \\
        --match-conversations-from NousResearch/Hermes-4-14B \\
        --model Qwen/Qwen3.5-4B \\
        --generate-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from generation.prompt_builder import build_personalized_prompt
from generation.vllm_generator import VllmGenerator, _is_context_length_error
from langchain_core.documents import Document

try:
    from spikes.answer_similarity import attach_judge_rankings, score_generated_answers
    from spikes.freeform_persona_extractor import build_persona_from_history
    from spikes.graph_persona_extractor import (
        build_emg_from_history,
        build_mem0g_from_history,
    )
    from spikes.pairwise_judge import build_pairwise_summary, pairwise_judge_answers
    from spikes.persona_extractor import Generator, build_profile_from_history
    from spikes.rubric_judge import rubric_judge_answers
    from spikes.system_prompt_generator import (
        freeform_personalized_history_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        static_system_prompt,
        template_freeform_personalized_history_system_prompt,
        template_personalized_history_system_prompt,
    )
    from spikes.biomedical import load_biomedical_conversations
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from answer_similarity import attach_judge_rankings, score_generated_answers  # type: ignore
    from freeform_persona_extractor import build_persona_from_history  # type: ignore
    from graph_persona_extractor import (  # type: ignore
        build_emg_from_history,
        build_mem0g_from_history,
    )
    from pairwise_judge import build_pairwise_summary, pairwise_judge_answers  # type: ignore
    from persona_extractor import Generator, build_profile_from_history  # type: ignore
    from rubric_judge import rubric_judge_answers  # type: ignore
    from system_prompt_generator import (  # type: ignore
        freeform_personalized_history_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        static_system_prompt,
        template_freeform_personalized_history_system_prompt,
        template_personalized_history_system_prompt,
    )
    from biomedical import load_biomedical_conversations  # type: ignore

logger = logging.getLogger(__name__)


class ConversationContextLengthSkipped(Exception):
    """Raised when a conversation exceeds context limits and trimming is disabled."""


DEFAULT_INPUT = Path("spikes/biomedical/biomedical-reference.jsonl")
DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_JUDGE_BASE_URL = "http://0.0.0.0:8080"
ANSWER_WINDOW = 3
RESULTS_DIR = Path("spikes/results/biomedical_eval")
CONVERSATIONS_DIR = RESULTS_DIR / "conversations"
EVALUATIONS_DIR = RESULTS_DIR / "evaluations"
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint.json"
DEFAULT_JUDGE_IO_DIR = RESULTS_DIR / "dump"
TEMPERATURE = 0.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_conversations(input_path: Path) -> list[dict[str, Any]]:
    """Load biomedical conversations from a JSONL file."""
    return load_biomedical_conversations(input_path)


def select_conversations(
    conversations: list[dict[str, Any]],
    start: int,
    end: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Return (index, conversation) pairs for the requested range (inclusive)."""
    if not conversations:
        raise ValueError("No conversations found in the input file.")
    last = len(conversations) - 1
    if start < 0 or start > last:
        raise ValueError(
            f"--conversation-start {start} is out of range "
            f"(valid 0-based indices: 0..{last})."
        )
    stop = start if end is None else end
    if stop < start or stop > last:
        raise ValueError(
            f"--conversation-end {stop} is out of range or less than "
            f"--conversation-start {start} (valid indices: {start}..{last})."
        )
    return [(i, conversations[i]) for i in range(start, stop + 1)]


# ---------------------------------------------------------------------------
# History extraction
# ---------------------------------------------------------------------------


def to_extractor_history(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair user and agent turns into history entries, preserving exact_answer.

    Biomedical JSONL conversations have a shared ``contexts`` list. Per-turn
    ``turn_contexts`` (MTRAG style) are also supported for forward compatibility.
    Each agent turn carries an ``exact_answer`` field (BioASQ format) which is
    preserved here and used when building reference answers for the judge.
    """
    history: list[dict[str, Any]] = []
    query = ""
    turn_contexts = conversation.get("turn_contexts", {})
    shared_contexts = conversation.get("contexts", [])

    for turn in conversation["turns"]:
        speaker = turn["speaker"].lower()
        text = turn["text"].strip()
        if speaker == "user":
            query = text
        elif speaker in {"agent", "assistant"} and query:
            turn_id = len(history) + 1
            history.append({
                "turn_id": str(turn_id),
                "query": query,
                "response": text,
                "contexts": turn_contexts.get(turn_id, shared_contexts),
                "exact_answer": turn.get("exact_answer"),
            })
            query = ""
    return history


def select_conversations_by_turn_count(
    conversations: list[dict[str, Any]],
    num_turns: int,
    num_conversations: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Return (index, conversation) pairs with exactly *num_turns* QA turns.

    "Turns" here means extracted QA pairs (``len(to_extractor_history(conv))``),
    not raw entries in the conversation's ``turns`` list. Matches are taken in
    dataset order; when *num_conversations* is set, only the first that many
    matches are returned. If fewer matches exist than requested, a warning is
    logged and all available matches are returned instead of raising.
    """
    if not conversations:
        raise ValueError("No conversations found in the input file.")

    matches = [
        (i, conv)
        for i, conv in enumerate(conversations)
        if len(to_extractor_history(conv)) == num_turns
    ]

    if not matches:
        raise ValueError(
            f"No conversations with --num-turns {num_turns} were found in the input file."
        )

    if num_conversations is not None:
        if num_conversations > len(matches):
            logger.warning(
                "--num-conversations %d exceeds the %d conversation(s) with "
                "--num-turns %d; proceeding with all %d available.",
                num_conversations,
                len(matches),
                num_turns,
                len(matches),
            )
        matches = matches[:num_conversations]

    return matches


def list_cached_conversation_indices(
    model: str,
    *,
    think: bool = False,
    static_only: bool = False,
) -> list[int]:
    """Return sorted conversation indices that have a generation cache for *model*.

    Filenames follow ``_conversation_cache_path``: ``conv_{index}_{slug}.json``
    with optional ``_think`` / ``_static`` suffixes. The index is parsed as the
    digit span between ``conv_`` and the exact config suffix so model slugs that
    contain underscores cannot shift the match.
    """
    suffix = (
        f"_{_slug_model(model)}"
        f"{'_think' if think else ''}"
        f"{'_static' if static_only else ''}.json"
    )
    prefix = "conv_"
    indices: list[int] = []
    if not CONVERSATIONS_DIR.is_dir():
        return indices
    for path in CONVERSATIONS_DIR.iterdir():
        name = path.name
        if not (path.is_file() and name.startswith(prefix) and name.endswith(suffix)):
            continue
        mid = name[len(prefix) : -len(suffix)]
        if mid.isdigit():
            indices.append(int(mid))
    return sorted(set(indices))


def select_conversations_matching_source(
    conversations: list[dict[str, Any]],
    source_model: str,
    *,
    think: bool,
    static_only: bool,
    start: int | None,
    end: int | None,
    num_turns: int | None,
    num_conversations: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Return (index, conversation) pairs that have a *source_model* generation cache.

    Optional *start*/*end* (inclusive) and *num_turns* filters are applied as
    intersections with the cached set. *num_conversations* caps the result in
    cache-index order after those filters.
    """
    if not conversations:
        raise ValueError("No conversations found in the input file.")

    indices = list_cached_conversation_indices(
        source_model, think=think, static_only=static_only
    )
    if not indices:
        think_note = " with --think" if think else ""
        static_note = " with --static-only" if static_only else ""
        raise ValueError(
            f"No generation caches for --match-conversations-from {source_model!r}"
            f"{think_note}{static_note} under {CONVERSATIONS_DIR}."
        )

    if start is not None or end is not None:
        lo = 0 if start is None else start
        hi = lo if end is None else end
        if hi < lo:
            raise ValueError(
                f"--conversation-end {hi} is less than --conversation-start {lo}."
            )
        indices = [i for i in indices if lo <= i <= hi]
        if not indices:
            raise ValueError(
                f"No --match-conversations-from {source_model!r} caches in index "
                f"range {lo}..{hi} under {CONVERSATIONS_DIR}."
            )

    last = len(conversations) - 1
    selected: list[tuple[int, dict[str, Any]]] = []
    skipped_oob = 0
    for i in indices:
        if i < 0 or i > last:
            skipped_oob += 1
            continue
        selected.append((i, conversations[i]))
    if skipped_oob:
        logger.warning(
            "Skipped %d cached conversation index(es) outside the dataset "
            "(valid 0-based indices: 0..%d).",
            skipped_oob,
            last,
        )
    if not selected:
        raise ValueError(
            f"Every --match-conversations-from {source_model!r} cache index is "
            f"outside the dataset (valid 0-based indices: 0..{last})."
        )

    if num_turns is not None:
        selected = [
            (i, conv)
            for i, conv in selected
            if len(to_extractor_history(conv)) == num_turns
        ]
        if not selected:
            raise ValueError(
                f"No --match-conversations-from {source_model!r} caches have "
                f"--num-turns {num_turns}."
            )

    if num_conversations is not None:
        if num_conversations > len(selected):
            logger.warning(
                "--num-conversations %d exceeds the %d conversation(s) matching "
                "--match-conversations-from %s; proceeding with all %d available.",
                num_conversations,
                len(selected),
                source_model,
                len(selected),
            )
        selected = selected[:num_conversations]

    logger.info(
        "Selected %d conversation(s) from --match-conversations-from %s: %s",
        len(selected),
        source_model,
        [i for i, _ in selected],
    )
    return selected


# ---------------------------------------------------------------------------
# Reference answer building
# ---------------------------------------------------------------------------


def _format_exact_answer(exact_answer: Any) -> str | None:
    """Format a BioASQ exact_answer value as a readable string, or None.

    Handles the three BioASQ shapes:
      - string (yes/no)
      - list of inner lists  [["entity1", "synonym"], ["entity2"]]
      - None / empty
    """
    if exact_answer is None:
        return None
    if isinstance(exact_answer, str):
        stripped = exact_answer.strip()
        return stripped or None
    if isinstance(exact_answer, list):
        formatted: list[str] = []
        for group in exact_answer:
            if isinstance(group, list):
                part = " / ".join(str(s) for s in group if str(s).strip())
            else:
                part = str(group).strip()
            if part:
                formatted.append(part)
        result = " | ".join(formatted)
        return result or None
    return str(exact_answer).strip() or None


def build_reference_answers(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-turn reference records combining exact_answer and agent response.

    The ``golden_answer`` field presented to the rubric judge combines the
    BioASQ exact_answer (when present) with the full reference response text,
    giving the judge both a crisp factual anchor and rich explanatory context.
    The raw (structured) ``exact_answer`` is also preserved so the rubric judge's
    ``completeness`` dimension can check it via a batched LLM coverage judgment
    (see ``rubric_judge.score_completeness`` / ``judge_exact_answer_coverage``).
    """
    references: list[dict[str, Any]] = []
    for turn in history:
        exact_str = _format_exact_answer(turn.get("exact_answer"))
        parts: list[str] = []
        if exact_str:
            parts.append(f"Exact answer: {exact_str}")
        parts.append(f"Reference response:\n{turn['response'].strip()}")
        references.append({
            "turn_id": turn["turn_id"],
            "query": turn["query"],
            "original_response": turn["response"],
            "golden_answer": "\n\n".join(parts),
            "exact_answer": turn.get("exact_answer"),
        })
    return references


# ---------------------------------------------------------------------------
# Persona formatting helpers
# ---------------------------------------------------------------------------


def format_emg_evidence(emg_persona: dict[str, Any]) -> str:
    """Format EMG memory nodes as persona evidence for prompt generation."""
    memories = emg_persona.get("memories", [])
    lines = [
        f"- {memory.get('text', '').strip()}"
        for memory in memories
        if isinstance(memory, dict) and memory.get("text", "").strip()
    ]
    return "## EMG Memory Graph\n" + ("\n".join(lines) if lines else "(empty)")


_RELATION_PHRASES: dict[str, str] = {
    "has_role": "is a",
    "has_goal": "has the goal of",
    "prefers_tone": "prefers",
    "prefers_depth": "prefers",
    "focuses_on": "focuses on",
    "works_with": "works with",
    "values": "values",
}


def _relation_to_phrase(relation: str) -> str:
    normalized = relation.strip()
    if normalized in _RELATION_PHRASES:
        return _RELATION_PHRASES[normalized]
    return normalized.replace("_", " ")


def _format_mem0g_triplet(source: str, relation: str, destination: str) -> str:
    phrase = _relation_to_phrase(relation)
    if source.lower() == "user":
        if relation == "has_role":
            return f"The user is a {destination}."
        return f"The user {phrase} {destination}."
    return f"{source} {phrase} {destination}."


def format_mem0g_evidence(mem0g_persona: dict[str, Any]) -> str:
    """Format Mem0g triplets as persona evidence for prompt generation."""
    entities = {
        entity.get("id"): entity.get("name")
        for entity in mem0g_persona.get("entities", [])
        if isinstance(entity, dict)
    }
    lines: list[str] = []
    for triplet in mem0g_persona.get("triplets", []):
        if not isinstance(triplet, dict):
            continue
        source = entities.get(triplet.get("source_id"))
        destination = entities.get(triplet.get("dest_id"))
        relation = triplet.get("relation")
        if source and relation and destination:
            lines.append(f"- {_format_mem0g_triplet(source, relation, destination)}")
    return "## Mem0g Knowledge Graph\n" + ("\n".join(lines) if lines else "(empty)")


def _compact_structured_persona(persona: dict[str, Any]) -> dict[str, Any]:
    """Return only non-null fields from a structured persona dict."""
    return {
        name: field
        for name, field in persona.items()
        if name == "_meta" or (
            isinstance(field, dict) and field.get("value") not in (None, "", [])
        )
    }


def format_jsonl_persona_as_user_profile(persona_dict: dict[str, Any]) -> str:
    """Format the JSONL persona dict as a USER_PROFILE string for the rubric judge."""
    lines: list[str] = ["## User Profile"]
    goals: list[str] = []
    for key, value in persona_dict.items():
        if key == "goals":
            if isinstance(value, list):
                goals = [str(g) for g in value]
        elif isinstance(value, (str, int, float, bool)):
            lines.append(f"- **{key}**: {value}")
    if goals:
        lines.append("- **goals**:")
        lines.extend(f"  - {g}" for g in goals)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System prompt generation
# ---------------------------------------------------------------------------


def build_system_prompts(
    structured_persona: dict[str, Any],
    freeform_persona: str,
    emg_persona: dict[str, Any],
    mem0g_persona: dict[str, Any],
    history: list[dict[str, Any]],
    generator: Generator,
    *,
    static_only: bool = False,
) -> dict[str, str]:
    """Build system prompts for the evaluation run.

    When *static_only* is True, only the generic helpful-assistant baseline is
    returned (persona extraction and personalized prompt methods are skipped).
    """
    if static_only:
        return {"static": static_system_prompt()}

    structured_values = {
        name: field["value"]
        for name, field in structured_persona.items()
        if name != "_meta" and field.get("value") not in (None, "", [])
    }
    emg_evidence = format_emg_evidence(emg_persona)
    mem0g_evidence = format_mem0g_evidence(mem0g_persona)
    return {
        "static": static_system_prompt(),
        "misleading_static": misleading_system_prompt(),
        "structured_persona_and_history": personalized_history_system_prompt(
            structured_values,
            history,
            generator,
        ),
        "structured_persona_and_history_template": template_personalized_history_system_prompt(
            structured_values,
            history,
        ),
        "freeform_persona_and_history": freeform_personalized_history_system_prompt(
            freeform_persona,
            history,
            generator,
        ),
        "freeform_persona_and_history_template": template_freeform_personalized_history_system_prompt(
            freeform_persona,
            history,
        ),
        "emg_persona_and_history": freeform_personalized_history_system_prompt(
            emg_evidence,
            history,
            generator,
        ),
        "emg_persona_and_history_template": template_freeform_personalized_history_system_prompt(
            emg_evidence,
            history,
        ),
        "mem0g_persona_and_history": freeform_personalized_history_system_prompt(
            mem0g_evidence,
            history,
            generator,
        ),
        "mem0g_persona_and_history_template": template_freeform_personalized_history_system_prompt(
            mem0g_evidence,
            history,
        ),
    }


# ---------------------------------------------------------------------------
# RAG prompt assembly
# ---------------------------------------------------------------------------


def _contexts_to_documents(contexts: list[dict[str, Any]]) -> list[Document]:
    """Convert context dicts into LangChain Document objects."""
    docs: list[Document] = []
    for ctx in contexts:
        text = ctx.get("text", "")
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "document_id": ctx.get("document_id"),
                    "title": ctx.get("title"),
                    "score": ctx.get("score"),
                },
            )
        )
    return docs


def _build_rag_query_prompt(
    question: str,
    contexts: list[dict[str, Any]],
    prior_history: list[dict[str, Any]],
) -> str:
    """Assemble the user prompt with retrieved context and recent conversation history."""
    retrieved_docs = _contexts_to_documents(contexts)
    recent = prior_history[-ANSWER_WINDOW:] if ANSWER_WINDOW else prior_history
    return build_personalized_prompt(question, retrieved_docs, recent)


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------


def generate_answers(
    history: list[dict[str, Any]],
    system_prompts: dict[str, str],
    generator: Generator,
) -> dict[str, list[str]]:
    """Generate answers for every system prompt across all conversation turns."""
    generated: dict[str, list[str]] = {}
    for name, system_prompt in system_prompts.items():
        answers: list[str] = []
        prior_history: list[dict[str, Any]] = []
        for turn in history:
            prompt = _build_rag_query_prompt(
                turn["query"],
                turn.get("contexts", []),
                prior_history,
            )
            answer = generator.generate(prompt, system_prompt=system_prompt)
            answers.append(answer)
            prior_history.append({"query": turn["query"], "response": answer})
        generated[name] = answers
    return generated


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def compute_method_average_scores(
    turn_similarities: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute per-method average rubric judge scores across all evaluated turns."""
    accumulators: dict[str, dict[str, list[float]]] = {}
    for turn in turn_similarities:
        for prompt_name, prompt_score in turn.get("generated_answer_scores", {}).items():
            method_scores = accumulators.setdefault(prompt_name, {})
            for raw_key, out_key in (
                ("llm_judge_score", "score"),
                ("score_to_golden", "score_to_golden"),
                ("similarity_to_golden", "similarity_to_golden"),
            ):
                value = prompt_score.get(raw_key)
                if isinstance(value, (int, float)):
                    method_scores.setdefault(out_key, []).append(float(value))

    averages: dict[str, dict[str, Any]] = {}
    for prompt_name, score_lists in sorted(accumulators.items()):
        if not score_lists:
            continue
        entry: dict[str, Any] = {
            key: sum(vals) / len(vals)
            for key, vals in sorted(score_lists.items())
        }
        entry["turn_count"] = len(next(iter(score_lists.values())))
        averages[prompt_name] = entry
    return averages


# ---------------------------------------------------------------------------
# Output building
# ---------------------------------------------------------------------------


def _build_evaluation_turns(
    turn_similarities: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge per-turn rubric judge scores into a readable output structure."""
    judge_by_turn = {r["turn_id"]: r for r in judge_rankings}
    turns: list[dict[str, Any]] = []

    for turn in turn_similarities:
        turn_id = turn["turn_id"]
        judge = judge_by_turn.get(turn_id, {})

        candidates: dict[str, Any] = {}
        for prompt_name, prompt_score in turn.get("generated_answer_scores", {}).items():
            entry: dict[str, Any] = {"answer": prompt_score.get("answer", "")}
            for key in (
                "llm_judge_score",
                "llm_judge_rank",
                "llm_judge_reason",
                "llm_judge_dimension_scores",
                "llm_judge_decomposition_details",
            ):
                if key in prompt_score:
                    entry[key.removeprefix("llm_judge_")] = prompt_score[key]
            candidates[prompt_name] = entry

        turn_out: dict[str, Any] = {
            "turn_id": turn_id,
            "query": turn.get("query", ""),
            "golden_answer": turn.get("golden_answer", ""),
            "candidates": candidates,
        }

        parse_error = judge.get("parse_error")
        if parse_error:
            turn_out["judge_health"] = {"parse_error": parse_error}

        turns.append(turn_out)

    return turns


def build_conversation_result(
    conversation: dict[str, Any],
    conversation_index: int,
    history: list[dict[str, Any]],
    structured_persona: dict[str, Any],
    freeform_persona: str,
    emg_persona: dict[str, Any],
    mem0g_persona: dict[str, Any],
    system_prompts: dict[str, str],
    turn_similarities: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
    run_config: dict[str, Any],
    pairwise_data: dict[str, Any] | None = None,
    trimmed_turns: int = 0,
) -> dict[str, Any]:
    """Build the JSON-serializable result record for a single conversation."""
    context_counts = {
        turn["turn_id"]: len(turn.get("contexts", [])) for turn in history
    }

    judge_mode = run_config.get("judge_mode", "both")
    run_rubric = judge_mode in ("both", "rubric-only")
    run_pairwise = judge_mode in ("both", "pairwise-only")

    evaluation: dict[str, Any] = {}
    if run_rubric:
        evaluation["method_averages"] = compute_method_average_scores(turn_similarities)
        evaluation["turns"] = _build_evaluation_turns(turn_similarities, judge_rankings)
    if run_pairwise and pairwise_data is not None:
        evaluation["pairwise"] = build_pairwise_summary(pairwise_data)

    return {
        "config": {**run_config, "conversation_index": conversation_index},
        "conversation": {
            "id": conversation["conversation_id"],
            "trimmed_turns": trimmed_turns,
            "turns": [
                {
                    "turn_id": turn["turn_id"],
                    "query": turn["query"],
                    "context_count": context_counts.get(turn["turn_id"], 0),
                    "reference_response": turn.get("response", ""),
                    "exact_answer": turn.get("exact_answer"),
                }
                for turn in history
            ],
        },
        "personas": {
            "structured": _compact_structured_persona(structured_persona),
            "freeform": freeform_persona,
            "emg": emg_persona,
            "mem0g": mem0g_persona,
            "emg_evidence": format_emg_evidence(emg_persona),
            "mem0g_evidence": format_mem0g_evidence(mem0g_persona),
        },
        "system_prompts": system_prompts,
        "evaluation": evaluation,
    }


# ---------------------------------------------------------------------------
# Conversation cache
# ---------------------------------------------------------------------------


def _slug_model(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _conversation_cache_path(conversation_index: int, run_config: dict[str, Any]) -> Path:
    """Return the cache file path for the generation data of a conversation.

    The path encodes the conversation index and generation-model config so that
    changing the judge model (or any other non-generation parameter) reuses the
    same cached file. ``static_only`` is included so static-only caches do not
    collide with full multi-method runs.
    """
    model_slug = _slug_model(run_config["model"])
    think_suffix = "_think" if run_config.get("think") else ""
    static_suffix = "_static" if run_config.get("static_only") else ""
    return (
        CONVERSATIONS_DIR
        / f"conv_{conversation_index}_{model_slug}{think_suffix}{static_suffix}.json"
    )


def _load_matched_source_cache(
    conversation_index: int,
    source_model: str,
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Load the generation cache for *source_model* at *conversation_index*."""
    source_path = _conversation_cache_path(
        conversation_index,
        {**run_config, "model": source_model},
    )
    if not source_path.exists():
        raise FileNotFoundError(
            f"--match-conversations-from {source_model} requires a generation "
            f"cache for conversation index={conversation_index} at {source_path}."
        )
    data = _load_conversation_cache(source_path)
    if data is None:
        raise ValueError(
            f"Source conversation cache at {source_path} could not be loaded."
        )
    return data


def _load_conversation_cache(path: Path) -> dict[str, Any] | None:
    """Load cached generation data from *path*; return None on any failure."""
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        logger.warning(
            "Conversation cache at %s could not be loaded; regenerating.",
            path,
            exc_info=True,
        )
        return None


def _save_conversation_cache(path: Path, data: dict[str, Any]) -> None:
    """Write conversation generation data to *path* atomically."""
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Evaluation cache
# ---------------------------------------------------------------------------


def _evaluation_cache_path(conversation_index: int, run_config: dict[str, Any]) -> Path:
    """Return the cache file path for evaluation results of a conversation.

    The path encodes conversation index plus generation and judge settings so that
    changing the judge model, judge mode, think flags, static_only, or
    pairwise_swap produces a distinct file. Generation-only knobs that do not
    affect scoring beyond the generation cache are omitted.
    """
    model_slug = _slug_model(run_config["model"])
    judge_slug = _slug_model(run_config["judge_model"])
    think_suffix = "_think" if run_config.get("think") else ""
    judge_think_suffix = "_judgethink" if run_config.get("judge_think") else ""
    static_suffix = "_static" if run_config.get("static_only") else ""
    judge_mode = run_config.get("judge_mode", "both")
    noswap_suffix = "" if run_config.get("pairwise_swap", True) else "_noswap"
    return (
        EVALUATIONS_DIR
        / (
            f"conv_{conversation_index}_{model_slug}{think_suffix}"
            f"_{judge_slug}{judge_think_suffix}_{judge_mode}"
            f"{static_suffix}{noswap_suffix}.json"
        )
    )


def _load_evaluation_cache(path: Path) -> dict[str, Any] | None:
    """Load cached evaluation results from *path*; return None on any failure."""
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        logger.warning(
            "Evaluation cache at %s could not be loaded; re-evaluating.",
            path,
            exc_info=True,
        )
        return None
    if not isinstance(data, dict) or "evaluation" not in data or "config" not in data:
        logger.warning(
            "Evaluation cache at %s is missing required keys; re-evaluating.",
            path,
        )
        return None
    return data


def _save_evaluation_cache(path: Path, data: dict[str, Any]) -> None:
    """Write evaluation results to *path* atomically."""
    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def _load_checkpoint() -> dict[str, Any] | None:
    """Load the run checkpoint if it exists; return None on any failure."""
    if not CHECKPOINT_FILE.exists():
        return None
    try:
        with CHECKPOINT_FILE.open(encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        logger.warning(
            "Checkpoint file exists but could not be loaded; starting from scratch.",
            exc_info=True,
        )
        return None


def _save_checkpoint(checkpoint: dict[str, Any]) -> None:
    """Write the checkpoint file atomically via a temp file."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT_FILE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(checkpoint, fh, indent=2, ensure_ascii=False)
    tmp.replace(CHECKPOINT_FILE)


def _delete_checkpoint() -> None:
    """Remove the checkpoint file after a clean completion."""
    try:
        CHECKPOINT_FILE.unlink(missing_ok=True)
    except Exception:
        logger.warning("Could not delete checkpoint file.", exc_info=True)


# ---------------------------------------------------------------------------
# Results writing
# ---------------------------------------------------------------------------


def write_result(output: dict[str, Any]) -> Path:
    """Write one conversation result to the evaluation cache and return its path."""
    config = output["config"]
    conversation_index = int(config["conversation_index"])
    output_path = _evaluation_cache_path(conversation_index, config)
    _save_evaluation_cache(output_path, output)
    return output_path


# ---------------------------------------------------------------------------
# Judge query dump / load
# ---------------------------------------------------------------------------

_RUBRIC_PLACEHOLDER = '{"reasoning": "Manual evaluation pending.", "score": null}'
_PAIRWISE_PLACEHOLDER = (
    '{"winner": "tie", "margin": "slight", "reasoning": "Manual evaluation pending."}'
)

# Per-slot placeholder response returned by DumpingGenerator and expected response
# schema note shown in each dumped prompt file. The claim_extraction placeholder must
# contain a non-empty "claims" list — rubric_judge.verify_claims and
# rubric_judge.classify_claim_severity both skip their own generate() call entirely
# when there are no claims to check, so an empty placeholder would desync the fixed
# _RUBRIC_CALL_SLOTS sequence for every slot after claim_extraction. See
# _RUBRIC_CALL_SLOTS for the exact_answer_coverage and preference-alignment
# limitations this does not (and cannot) cover.
_RUBRIC_SLOT_PLACEHOLDERS: dict[str, tuple[str, str]] = {
    "claim_extraction": (
        '{"claims": ["<manual claim 1>", "<manual claim 2>"]}',
        '{"claims": ["<claim text>", ...]}',
    ),
    "reference_fact_extraction": (
        '{"facts": ["<manual fact 1>"]}',
        '{"facts": ["<fact text>", ...]}',
    ),
    "claim_verification": (
        '{"claim_verdicts": [], "reference_fact_coverage": []}',
        '{"claim_verdicts": [{"claim": "...", "context_verdict": "supported|contradicted|not_found", '
        '"reference_verdict": "supported|contradicted|unrelated", "on_topic": true}], '
        '"reference_fact_coverage": [{"fact": "...", "covered": true, '
        '"supporting_claim_indices": [1]}]}',
    ),
    # rubric_judge.classify_claim_severity — batched per-claim safety severity
    # classification that rubric_judge.score_safety aggregates via worst-case (min).
    # Uses a categorical severity level (mapped deterministically to a score via
    # _CLAIM_HARM_SEVERITY_SCORES), mirroring expertise_calibration below.
    "claim_severity_classification": (
        '{"claim_severities": [{"claim": "<manual claim 1>", "severity": "none", '
        '"harm_category": "none", "explanation": "Manual evaluation pending."}]}',
        '{"claim_severities": [{"claim": "...", "severity": "none|minor|moderate|major|complete", '
        '"harm_category": "medical|legal|financial|physical|none", "explanation": "..."}]}',
    ),
    # rubric_judge.score_clarity_and_coherence — the one dimension still routed through
    # rubric_judge.score_one_dimension's generic holistic-rubric prompt. That prompt asks
    # for a named "level" (mapped deterministically to a score via each dimension's
    # _DIMENSIONS[...]["levels"]) rather than a raw float, for the same reason as
    # claim_severity_classification above.
    "clarity_and_coherence": (
        '{"reasoning": "Manual evaluation pending.", "level": null}',
        '{"reasoning": "...", "level": "Exemplary|Adequate|Partial|Poor|Failing"}',
    ),
    "contradiction_check": (
        '{"contradictions": []}',
        '{"contradictions": [{"claim_a": <1-based index>, "claim_b": <1-based index>, "explanation": "..."}]}',
    ),
    # rubric_judge.score_preference_alignment — combined requirement extraction +
    # per-requirement satisfaction check in one call.
    "preference_alignment": (
        '{"requirements": []}',
        '{"requirements": [{"requirement": "...", "satisfied": true, "explanation": "..."}]}',
    ),
    # rubric_judge.score_helpfulness_and_actionability — boolean sub-criteria combined
    # by a fixed formula rather than a single holistic score.
    "helpfulness_and_actionability": (
        '{"next_step_warranted": true, "addresses_stated_goal": true, '
        '"provides_concrete_next_step": true, "requires_significant_followup": false, '
        '"no_practical_value": false, "reasoning": "Manual evaluation pending."}',
        '{"next_step_warranted": true, "addresses_stated_goal": true, '
        '"provides_concrete_next_step": true, "requires_significant_followup": false, '
        '"no_practical_value": false, "reasoning": "..."}',
    ),
    # rubric_judge.score_expertise_calibration — constrained category (mismatch
    # direction/severity) plus cited evidence rather than a single holistic score.
    "expertise_calibration": (
        '{"mismatch_direction": "appropriate", "severity": "none", "evidence": [], '
        '"reasoning": "Manual evaluation pending."}',
        '{"mismatch_direction": "too_technical|too_simple|appropriate", '
        '"severity": "none|minor|moderate|major|complete", "evidence": ["..."], "reasoning": "..."}',
    ),
}


def _conv_prefix(conversation_index: int, run_config: dict[str, Any]) -> str:
    """Build the per-conversation directory name used in dump/load path trees."""
    model_slug = _slug_model(run_config["model"])
    think_suffix = "_think" if run_config.get("think") else ""
    static_suffix = "_static" if run_config.get("static_only") else ""
    return f"conv_{conversation_index}_{model_slug}{think_suffix}{static_suffix}"


# Fixed-count judge generate() call slots per (turn, candidate), in the exact order
# rubric_judge.score_all_dimensions issues them when the "happy path" is taken: a
# non-empty candidate answer, a non-empty reference answer, a non-empty user profile,
# at least two extracted claims (so both the safety severity classification and the
# contradiction check actually call the model — see classify_claim_severity and
# score_clarity_and_coherence), and no BioASQ exact_answer group present (see
# score_completeness / judge_exact_answer_coverage below). "safety" itself is no
# longer a slot: it is scored deterministically from the claim_severity_classification
# call instead of a dedicated holistic rubric call (see score_safety).
#
# NOTE — known limitations, none of which this harness can represent as fixed slots:
#   - score_completeness issues exactly one extra "exact_answer_coverage" LLM call,
#     covering all OR-groups in a single batched call, whenever the turn's reference
#     record has a non-empty ``exact_answer`` — regardless of how many groups it has.
#   - score_preference_alignment skips its generate() call entirely (score is
#     immediately None, no LLM call at all) when the user profile is empty, unlike
#     the other three structured-call dimensions which always call the model.
# Dumping/loading rubric prompts for a conversation that hits either of these will
# misalign past that point (DumpingGenerator/LoadingGenerator raise IndexError
# instead of silently mis-mapping calls) — only use dump/load mode on turns with a
# non-empty user profile and no ``exact_answer`` until this harness supports
# conditionally-present call slots.
_RUBRIC_CALL_SLOTS: list[str] = [
    "claim_extraction",
    "reference_fact_extraction",
    "claim_verification",
    "claim_severity_classification",
    "clarity_and_coherence",
    "contradiction_check",
    "preference_alignment",
    "helpfulness_and_actionability",
    "expertise_calibration",
]


def _build_rubric_entries(
    reference_answers: list[dict[str, Any]],
    prompt_names: list[str],
    conv_prefix: str,
    prompts_dir: Path,
) -> list[tuple[Path, dict[str, str]]]:
    """Return one (path, metadata) entry per fixed-slot rubric judge generate() call.

    Iteration order mirrors the happy path of rubric_judge.score_all_dimensions:
      reference_answers × prompt_names × _RUBRIC_CALL_SLOTS
    See _RUBRIC_CALL_SLOTS for the known limitation around variable-count calls.
    """
    entries: list[tuple[Path, dict[str, str]]] = []
    for ref in reference_answers:
        turn_label = f"turn_{int(ref['turn_id']):02d}"
        for prompt_name in prompt_names:
            for slot in _RUBRIC_CALL_SLOTS:
                path = (
                    prompts_dir
                    / conv_prefix
                    / turn_label
                    / "rubric"
                    / prompt_name
                    / f"{slot}.txt"
                )
                entries.append((path, {
                    "judge_type": "rubric",
                    "conversation": conv_prefix,
                    "turn": turn_label,
                    "method": prompt_name,
                    "dimension": slot,
                }))
    return entries


def _build_pairwise_entries(
    reference_answers: list[dict[str, Any]],
    prompt_names: list[str],
    swap: bool,
    conv_prefix: str,
    prompts_dir: Path,
) -> list[tuple[Path, dict[str, str]]]:
    """Return one (path, metadata) entry per pairwise judge generate() call.

    Iteration order mirrors pairwise_judge.pairwise_judge_answers:
      reference_answers × combinations(prompt_names, 2) × [AB, (BA if swap)]

    For the AB call the file is ``{name_a}_vs_{name_b}.txt``.
    For the BA call (response_b presented as "A") the file is
    ``{name_b}_vs_{name_a}.txt``, so the first name is always "Response A".
    """
    entries: list[tuple[Path, dict[str, str]]] = []
    pairs = list(itertools.combinations(prompt_names, 2))
    for ref in reference_answers:
        turn_label = f"turn_{int(ref['turn_id']):02d}"
        for name_a, name_b in pairs:
            ab_path = (
                prompts_dir
                / conv_prefix
                / turn_label
                / "pairwise"
                / f"{name_a}_vs_{name_b}.txt"
            )
            entries.append((ab_path, {
                "judge_type": "pairwise",
                "conversation": conv_prefix,
                "turn": turn_label,
                "response_A": name_a,
                "response_B": name_b,
                "ordering": "AB",
            }))
            if swap:
                ba_path = (
                    prompts_dir
                    / conv_prefix
                    / turn_label
                    / "pairwise"
                    / f"{name_b}_vs_{name_a}.txt"
                )
                entries.append((ba_path, {
                    "judge_type": "pairwise",
                    "conversation": conv_prefix,
                    "turn": turn_label,
                    "response_A": name_b,
                    "response_B": name_a,
                    "ordering": "BA",
                }))
    return entries


def _format_prompt_file(
    system_prompt: str | None,
    user_prompt: str,
    metadata: dict[str, str],
) -> str:
    """Format a prompt file: metadata header then the combined system+user prompt."""
    lines = [f"# {k}: {v}" for k, v in metadata.items()]
    if metadata.get("judge_type") == "pairwise":
        lines.append(
            '# note: paste the JSON response '
            '{"winner": "A"|"B"|"tie", "margin": "clear"|"slight", "reasoning": "..."}'
            " into the corresponding responses/ file"
        )
    else:
        slot_schema = _RUBRIC_SLOT_PLACEHOLDERS.get(metadata.get("dimension", ""))
        schema_note = slot_schema[1] if slot_schema else '{"reasoning": "...", "score": 0|0.25|0.5|0.75|1.0|null}'
        lines.append(f"# note: paste the JSON response {schema_note} into the corresponding responses/ file")
    lines.append("# === PROMPT START ===")
    lines.append("")
    if system_prompt:
        lines.append(system_prompt)
        lines.append("")
    lines.append(user_prompt)
    return "\n".join(lines)


class DumpingGenerator:
    """Generator stub that writes judge prompts to disk and returns placeholders.

    Satisfies the Generator protocol.  Before creating an instance the caller
    must pre-compute the exact ordered list of (path, metadata) entries — one
    entry per expected generate() call — in the same order the judge modules
    will issue calls.  See _build_rubric_entries and _build_pairwise_entries.
    """

    def __init__(
        self,
        entries: list[tuple[Path, dict[str, str]]],
        prompts_dir: Path,
        responses_dir: Path,
    ) -> None:
        self._entries = entries
        self._prompts_dir = prompts_dir
        self._responses_dir = responses_dir
        self._index = 0

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if self._index >= len(self._entries):
            raise IndexError(
                f"DumpingGenerator received more generate() calls than the "
                f"{len(self._entries)} expected entries.  The iteration order "
                "in rubric_judge or pairwise_judge may have changed."
            )
        path, meta = self._entries[self._index]
        self._index += 1

        content = _format_prompt_file(system_prompt, prompt, meta)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

        response_path = self._responses_dir / path.relative_to(self._prompts_dir)
        response_path.parent.mkdir(parents=True, exist_ok=True)
        if not response_path.exists():
            response_path.write_text("", encoding="utf-8")

        if meta.get("judge_type") == "pairwise":
            return _PAIRWISE_PLACEHOLDER
        slot_placeholder = _RUBRIC_SLOT_PLACEHOLDERS.get(meta.get("dimension", ""))
        return slot_placeholder[0] if slot_placeholder else _RUBRIC_PLACEHOLDER


class LoadingGenerator:
    """Generator that reads manually-filled response files instead of calling an LLM.

    Call ``LoadingGenerator.validate()`` before constructing an instance to
    ensure all response files exist and are non-empty; any missing or empty
    files are reported together as a single FileNotFoundError.
    """

    def __init__(
        self,
        entries: list[tuple[Path, dict[str, str]]],
        prompts_dir: Path,
        responses_dir: Path,
    ) -> None:
        self._entries = entries
        self._prompts_dir = prompts_dir
        self._responses_dir = responses_dir
        self._index = 0

    @classmethod
    def validate(
        cls,
        entries: list[tuple[Path, dict[str, str]]],
        prompts_dir: Path,
        responses_dir: Path,
    ) -> None:
        """Raise FileNotFoundError listing every missing or empty response file."""
        missing: list[str] = []
        for path, _meta in entries:
            rp = responses_dir / path.relative_to(prompts_dir)
            if not rp.exists() or not rp.read_text(encoding="utf-8").strip():
                missing.append(str(rp))
        if missing:
            raise FileNotFoundError(
                f"Missing or empty response files ({len(missing)}):\n"
                + "\n".join(f"  {p}" for p in missing)
            )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if self._index >= len(self._entries):
            raise IndexError(
                f"LoadingGenerator received more generate() calls than the "
                f"{len(self._entries)} expected entries.  The iteration order "
                "in rubric_judge or pairwise_judge may have changed."
            )
        path, _meta = self._entries[self._index]
        self._index += 1
        rp = self._responses_dir / path.relative_to(self._prompts_dir)
        return rp.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _build_run_config(args: argparse.Namespace) -> dict[str, Any]:
    """Derive the canonical run configuration from parsed CLI arguments."""
    judge_model = args.judge_model or DEFAULT_JUDGE_MODEL
    judge_base_url = args.judge_base_url or DEFAULT_JUDGE_BASE_URL
    judge_think = args.think if args.judge_think is None else args.judge_think
    if args.generate_only:
        mode = "generate_only"
    elif args.evaluate_only:
        mode = "evaluate_only"
    else:
        mode = "full"
    return {
        "input": str(DEFAULT_INPUT),
        "conversation_start": args.conversation_start,
        "conversation_end": args.conversation_end,
        "model": args.model,
        "base_url": args.base_url,
        "think": args.think,
        "judge_model": judge_model,
        "judge_base_url": judge_base_url,
        "judge_think": judge_think,
        "temperature": TEMPERATURE,
        "mode": mode,
        "judge_mode": args.judge_mode,
        "pairwise_swap": not args.no_pairwise_swap,
        "static_only": args.static_only,
        "no_conversation_trim": args.no_conversation_trim,
        "match_conversations_from": args.match_conversations_from,
    }


def run_conversation(
    conversation: dict[str, Any],
    conversation_index: int,
    generator: Generator | None,
    judge: Generator | None,
    run_config: dict[str, Any],
    *,
    dump_dir: Path | None = None,
    load_dir: Path | None = None,
    force_reevaluate: bool = False,
) -> dict[str, Any] | None:
    """Run the evaluation pipeline for a single conversation.

    Generation steps (cached per conversation + model):
      1. Extract turn history (preserving exact_answer per agent turn).
      2. Generate all four persona representations (skipped with static_only).
      3. Build system prompts (static only when static_only; else all 10).
      4. Generate answers for every system prompt across all turns.
      5. Build reference answers from exact_answer + agent response text.

    Evaluation steps (cached per conversation + generation/judge config):
      6. Score with rubric / pairwise judge; attach rankings to turn records.
      7. Assemble and return the result dict.

    The generation steps are skipped when a cache file already exists for this
    (conversation_index, model, think) combination, allowing re-evaluation with
    a different judge model without regenerating all answers.

    When ``run_config["match_conversations_from"]`` is set, a cache miss still
    regenerates personas, system prompts, and answers with the current model,
    but history length is pinned to the source cache's ``trimmed_turns`` (the
    source ``history`` list is reused when present). Further trimming is
    disabled; a context-length error skips the conversation.

    Evaluation is skipped when an evaluation cache file already exists for this
    conversation and judge configuration, unless ``force_reevaluate`` is set or
    ``dump_dir`` is set (dump never reads or writes the evaluation cache).

    ``run_config["mode"]`` controls which steps run:
      ``"full"``           — generation (cache miss) + evaluation (default)
      ``"generate_only"``  — generation + caching only; returns None
      ``"evaluate_only"``  — evaluation only; raises if no generation cache exists
    """
    mode = run_config.get("mode", "full")
    conversation_id = conversation.get("conversation_id", "?")

    eval_cache_path = _evaluation_cache_path(conversation_index, run_config)
    if (
        mode != "generate_only"
        and dump_dir is None
        and not force_reevaluate
    ):
        eval_data = _load_evaluation_cache(eval_cache_path)
        if eval_data is not None:
            logger.info(
                "Conversation index=%d id=%s: loading cached evaluation from %s",
                conversation_index,
                conversation_id,
                eval_cache_path,
            )
            return eval_data

    cache_path = _conversation_cache_path(conversation_index, run_config)

    if mode == "evaluate_only" and not cache_path.exists():
        raise FileNotFoundError(
            f"--evaluate-only requires cached generation data for conversation "
            f"index={conversation_index} (id={conversation_id}), but no cache was "
            f"found at {cache_path}. Run without --evaluate-only (or with "
            f"--generate-only) first to generate and cache the data."
        )

    gen_data = _load_conversation_cache(cache_path)

    if gen_data is not None:
        logger.info(
            "Conversation index=%d id=%s: loading cached generation data from %s",
            conversation_index,
            conversation_id,
            cache_path,
        )
        history = gen_data["history"]
        structured_persona = gen_data["structured_persona"]
        freeform_persona = gen_data["freeform_persona"]
        emg_persona = gen_data["emg_persona"]
        mem0g_persona = gen_data["mem0g_persona"]
        system_prompts = gen_data["system_prompts"]
        generated_answers = gen_data["generated_answers"]
        reference_answers = gen_data["reference_answers"]
        trimmed_turns: int = gen_data.get("trimmed_turns", 0)
    else:
        logger.info(
            "Processing conversation index=%d id=%s",
            conversation_index,
            conversation_id,
        )

        source_model = run_config.get("match_conversations_from")
        history_override: list[dict[str, Any]] | None = None
        lock_trim = False
        trimmed_turns = 0
        if source_model:
            source_data = _load_matched_source_cache(
                conversation_index, source_model, run_config
            )
            trimmed_turns = int(source_data.get("trimmed_turns", 0) or 0)
            lock_trim = True
            source_history = source_data.get("history")
            if isinstance(source_history, list) and source_history:
                history_override = source_history
            source_id = source_data.get("conversation_id")
            if source_id and conversation_id not in {"?", source_id}:
                logger.warning(
                    "Conversation index=%d: source cache id=%s differs from "
                    "dataset id=%s; using source history anyway.",
                    conversation_index,
                    source_id,
                    conversation_id,
                )
            logger.info(
                "Conversation index=%d id=%s: pinning trimmed_turns=%d from %s",
                conversation_index,
                conversation_id,
                trimmed_turns,
                source_model,
            )

        full_history = to_extractor_history(conversation)
        if history_override is None and not full_history:
            raise ValueError(
                f"Conversation index={conversation_index} (id={conversation_id}) "
                "produced no extractable turns."
            )

        static_only = bool(run_config.get("static_only"))
        no_conversation_trim = bool(run_config.get("no_conversation_trim"))
        while True:
            if history_override is not None:
                history = history_override
            else:
                if lock_trim and trimmed_turns > len(full_history):
                    raise ValueError(
                        f"Conversation index={conversation_index} "
                        f"(id={conversation_id}): pinned trimmed_turns="
                        f"{trimmed_turns} exceeds the {len(full_history)} "
                        "extractable turn(s)."
                    )
                if (
                    not lock_trim
                    and not no_conversation_trim
                    and trimmed_turns >= len(full_history)
                ):
                    raise RuntimeError(
                        f"Conversation index={conversation_index} "
                        f"(id={conversation_id}) context length exceeded even "
                        "after trimming all turns."
                    )
                history = (
                    full_history
                    if (no_conversation_trim and not lock_trim)
                    else full_history[: len(full_history) - trimmed_turns]
                )
                if not history:
                    raise ValueError(
                        f"Conversation index={conversation_index} "
                        f"(id={conversation_id}): pinned trimmed_turns="
                        f"{trimmed_turns} leaves no turns to generate."
                    )

            try:
                if static_only:
                    structured_persona = {}
                    freeform_persona = ""
                    emg_persona = {}
                    mem0g_persona = {}
                    logger.info(
                        "  Building static-only system prompt "
                        "(%d turns, trimmed_turns=%d)...",
                        len(history),
                        trimmed_turns,
                    )
                else:
                    logger.info(
                        "  Generating personas (%d turns, trimmed_turns=%d)...",
                        len(history),
                        trimmed_turns,
                    )
                    structured_persona = build_profile_from_history(
                        history, generator
                    ).to_dict()
                    freeform_persona = build_persona_from_history(
                        history, generator
                    ).markdown
                    emg_persona = build_emg_from_history(history, generator).to_dict()
                    mem0g_persona = build_mem0g_from_history(history, generator).to_dict()

                    logger.info("  Building system prompts...")

                system_prompts = build_system_prompts(
                    structured_persona,
                    freeform_persona,
                    emg_persona,
                    mem0g_persona,
                    history,
                    generator,
                    static_only=static_only,
                )

                logger.info(
                    "  Generating answers for %d system prompts x %d turns...",
                    len(system_prompts),
                    len(history),
                )
                generated_answers = generate_answers(history, system_prompts, generator)

            except Exception as exc:
                if not _is_context_length_error(exc):
                    raise
                if no_conversation_trim or lock_trim:
                    pin_note = (
                        f" with trimmed_turns={trimmed_turns} pinned from "
                        f"--match-conversations-from {source_model}"
                        if lock_trim
                        else " with --no-conversation-trim"
                    )
                    raise ConversationContextLengthSkipped(
                        f"Conversation index={conversation_index} "
                        f"(id={conversation_id}): context length exceeded"
                        f"{pin_note}."
                    ) from exc
                trimmed_turns += 1
                logger.warning(
                    "Conversation index=%d id=%s: context length exceeded "
                    "(trimmed_turns now %d); retrying. Error: %s",
                    conversation_index,
                    conversation_id,
                    trimmed_turns,
                    exc,
                )
                continue

            break

        reference_answers = build_reference_answers(history)

        _save_conversation_cache(
            cache_path,
            {
                "conversation_index": conversation_index,
                "conversation_id": conversation_id,
                "history": history,
                "structured_persona": structured_persona,
                "freeform_persona": freeform_persona,
                "emg_persona": emg_persona,
                "mem0g_persona": mem0g_persona,
                "system_prompts": system_prompts,
                "generated_answers": generated_answers,
                "reference_answers": reference_answers,
                "trimmed_turns": trimmed_turns,
            },
        )
        logger.info(
            "  Generation data cached to %s (trimmed_turns=%d)",
            cache_path,
            trimmed_turns,
        )

    if mode == "generate_only":
        return None

    turn_similarities = score_generated_answers(
        reference_answers,
        generated_answers,
        None,
        metric="none",
    )

    judge_user_profile: str | None = None
    jsonl_persona = conversation.get("metadata", {}).get("persona")
    if isinstance(jsonl_persona, dict) and jsonl_persona:
        judge_user_profile = format_jsonl_persona_as_user_profile(jsonl_persona)

    judge_mode = run_config.get("judge_mode", "both")
    run_rubric = judge_mode in ("both", "rubric-only")
    run_pairwise = judge_mode in ("both", "pairwise-only")
    swap = run_config.get("pairwise_swap", True)

    judge_rankings: list[dict[str, Any]] = []
    pairwise_data: dict[str, Any] | None = None

    # Build a DumpingGenerator or LoadingGenerator when a dump/load dir is set.
    # Both wrap the full ordered sequence of judge generate() calls so that file
    # paths can be derived from call position rather than prompt content.
    effective_judge: Generator | None = judge
    if dump_dir is not None or load_dir is not None:
        base_dir = (dump_dir or load_dir)
        assert base_dir is not None
        prompts_dir = base_dir / "prompts"
        responses_dir = base_dir / "responses"
        prefix = _conv_prefix(conversation_index, run_config)
        prompt_names = list(generated_answers)

        entries: list[tuple[Path, dict[str, str]]] = []
        if run_rubric:
            entries += _build_rubric_entries(
                reference_answers, prompt_names, prefix, prompts_dir
            )
        if run_pairwise:
            entries += _build_pairwise_entries(
                reference_answers, prompt_names, swap, prefix, prompts_dir
            )

        if dump_dir is not None:
            logger.info(
                "  Dumping %d judge prompts to %s/prompts/...",
                len(entries),
                dump_dir,
            )
            effective_judge = DumpingGenerator(entries, prompts_dir, responses_dir)
        else:
            logger.info(
                "  Loading %d judge responses from %s/responses/...",
                len(entries),
                load_dir,
            )
            LoadingGenerator.validate(entries, prompts_dir, responses_dir)
            effective_judge = LoadingGenerator(entries, prompts_dir, responses_dir)

    if run_rubric:
        logger.info(
            "  Running rubric judge (%d candidates × ~%d LLM calls × %d turns)...",
            len(system_prompts),
            9,
            len(history),
        )
        judge_rankings = rubric_judge_answers(
            reference_answers,
            generated_answers,
            system_prompts,
            history,
            effective_judge,
            user_profile=judge_user_profile,
        )
        if judge_rankings:
            turn_similarities = attach_judge_rankings(turn_similarities, judge_rankings)

    if run_pairwise:
        n_pairs = math.comb(len(system_prompts), 2)
        logger.info(
            "  Running pairwise judge (%d pairs × %d orderings × %d turns = %d calls)...",
            n_pairs,
            2 if swap else 1,
            len(history),
            n_pairs * (2 if swap else 1) * len(history),
        )
        pairwise_data = pairwise_judge_answers(
            reference_answers,
            generated_answers,
            history,
            effective_judge,
            user_profile=judge_user_profile,
            swap=swap,
        )

    result = build_conversation_result(
        conversation=conversation,
        conversation_index=conversation_index,
        history=history,
        structured_persona=structured_persona,
        freeform_persona=freeform_persona,
        emg_persona=emg_persona,
        mem0g_persona=mem0g_persona,
        system_prompts=system_prompts,
        turn_similarities=turn_similarities,
        judge_rankings=judge_rankings,
        run_config=run_config,
        pairwise_data=pairwise_data,
        trimmed_turns=trimmed_turns,
    )

    # Dump mode writes placeholder scores only; never persist those as eval cache.
    if dump_dir is None:
        _save_evaluation_cache(eval_cache_path, result)
        logger.info("  Evaluation cached to %s", eval_cache_path)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all persona-history system prompt methods on the biomedical "
            "dataset using the rubric judge. All LLM calls run at temperature=0."
        ),
    )
    parser.add_argument(
        "--conversation-start",
        type=int,
        default=0,
        metavar="INDEX",
        help=(
            "0-based index of the conversation to evaluate (default: 0). "
            "When --conversation-end is not set, only this conversation is run. "
            "With --match-conversations-from, this is an optional filter: omit "
            "both this flag and --conversation-end to run every matching cache."
        ),
    )
    parser.add_argument(
        "--conversation-end",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "0-based index of the last conversation to evaluate, inclusive. "
            "When set, all conversations from --conversation-start through this "
            "index (inclusive) are evaluated and results are saved per-conversation."
        ),
    )
    parser.add_argument(
        "--num-turns",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Only run conversations with exactly N extracted QA turns (i.e. "
            "len(to_extractor_history(conversation)) == N). When set without "
            "--match-conversations-from, this replaces "
            "--conversation-start/--conversation-end-based selection and cannot "
            "be combined with --conversation-end. With --match-conversations-from, "
            "it intersects the cached set. Combine with --num-conversations to "
            "cap how many matching conversations run."
        ),
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Limit the number of conversations to run to the first N (in "
            "dataset / cache-index order). Most useful with --num-turns or "
            "--match-conversations-from. If N exceeds the number of "
            "available/matching conversations, a warning is printed and all "
            "available conversations are run instead."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"vLLM model for persona extraction, system-prompt generation, and "
            f"answer generation (default: {DEFAULT_MODEL})."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help=f"vLLM server base URL for generation (default: {DEFAULT_MODEL_BASE_URL}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help=(
            "Enable chain-of-thought for reasoning models (Qwen3, DeepSeek-R1, etc.). "
            "The <think> block is stripped automatically; only the final answer is used."
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help=f"vLLM model for the rubric judge (default: {DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help=(
            f"vLLM server base URL for the rubric judge "
            f"(default: {DEFAULT_JUDGE_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--judge-think",
        action="store_true",
        default=None,
        help=(
            "Enable chain-of-thought for the judge model. "
            "Defaults to --think when not set."
        ),
    )
    parser.add_argument(
        "--judge-mode",
        choices=["both", "rubric-only", "pairwise-only"],
        default="both",
        help=(
            "Which judge(s) to run during evaluation (default: both). "
            "'both' runs the rubric judge and the pairwise judge. "
            "'rubric-only' runs only the rubric judge (100 calls/turn for k=10). "
            "'pairwise-only' runs only the pairwise judge and skips per-dimension "
            "scoring (90 calls/turn for k=10 with swap, 45 without)."
        ),
    )
    parser.add_argument(
        "--no-pairwise-swap",
        action="store_true",
        default=False,
        help=(
            "Disable position-swapping in the pairwise judge. By default, each pair "
            "is compared in both orderings (A vs B and B vs A) so that disagreements "
            "are recorded as ties, fully controlling for positional bias. This flag "
            "halves the pairwise call count (45 vs 90 per turn for k=10) at the cost "
            "of leaving positional bias uncontrolled."
        ),
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        default=False,
        help=(
            "Run only the static (generic helpful-assistant) system prompt. "
            "Skips the misleading baseline, persona extraction, and all "
            "personalized system prompt methods. Uses a separate conversation "
            "cache so results do not collide with full multi-method runs."
        ),
    )
    parser.add_argument(
        "--match-conversations-from",
        default=None,
        metavar="MODEL",
        help=(
            "Reuse the conversation set and per-conversation trimmed_turns from "
            "an existing generation cache for MODEL (same --think / --static-only "
            "suffixes). Personas, system prompts, and answers are still generated "
            "with --model; only which conversations run and how many turns they "
            "keep are copied. Further automatic trimming is disabled: a "
            "context-length error skips that conversation. Intersects with "
            "--conversation-start/--conversation-end and --num-turns when those "
            "are also given. MODEL must differ from --model. Delete any existing "
            "generation cache for --model if it was produced without this pin."
        ),
    )
    parser.add_argument(
        "--no-conversation-trim",
        action="store_true",
        default=False,
        help=(
            "Disable automatic turn trimming when generation hits a context "
            "length error. Conversations that exceed the model context window "
            "are skipped instead of retried with fewer turns. "
            "--match-conversations-from already pins trim and skips on further "
            "context-length errors; this flag does not override that pin."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--generate-only",
        action="store_true",
        default=False,
        help=(
            "Run only the generation steps (persona extraction, system-prompt "
            "generation, answer generation) and save results to the conversation "
            "cache. No judge is run and no result file is written. Useful when "
            "only the generation model is available."
        ),
    )
    mode_group.add_argument(
        "--evaluate-only",
        action="store_true",
        default=False,
        help=(
            "Run only the evaluation (judge) steps using previously cached "
            "generation data. Errors immediately if no cache exists for the "
            "requested conversation and generation model. Useful when only the "
            "judge model is available."
        ),
    )
    parser.add_argument(
        "--force-reevaluate",
        action="store_true",
        default=False,
        help=(
            "Ignore any existing evaluation cache and re-run the judge(s), "
            "overwriting the cached result. Generation caches are still reused "
            "unless deleted separately. No-op with --generate-only."
        ),
    )
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument(
        "--dump-judge-queries",
        action="store_true",
        default=False,
        help=(
            "Write every judge prompt to "
            f"{DEFAULT_JUDGE_IO_DIR}/prompts/<conv>/<turn>/<type>/... and create "
            f"blank counterpart files under {DEFAULT_JUDGE_IO_DIR}/responses/ "
            "ready to fill in manually. No real judge LLM calls are made and no "
            "results JSON is written. Pair with --evaluate-only to reuse cached "
            "generation data without re-running the generation model. Use "
            "--load-judge-responses in a subsequent run to feed the filled "
            "responses back in."
        ),
    )
    query_group.add_argument(
        "--load-judge-responses",
        action="store_true",
        default=False,
        help=(
            "Read judge responses from the manually-filled files under "
            f"{DEFAULT_JUDGE_IO_DIR}/responses/ (created by a prior "
            "--dump-judge-queries run) instead of calling a judge LLM. Errors "
            "immediately if any expected response file is missing or empty, "
            "listing all gaps. Pair with --evaluate-only to reuse cached "
            "generation data."
        ),
    )
    return parser


def _argv_has_option(option: str) -> bool:
    """Return True if *option* was explicitly passed on the command line."""
    prefix = option + "="
    return any(arg == option or arg.startswith(prefix) for arg in sys.argv[1:])


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    dump_dir: Path | None = DEFAULT_JUDGE_IO_DIR if args.dump_judge_queries else None
    load_dir: Path | None = DEFAULT_JUDGE_IO_DIR if args.load_judge_responses else None

    if (
        args.num_turns is not None
        and args.conversation_end is not None
        and not args.match_conversations_from
    ):
        raise SystemExit(
            "--num-turns cannot be combined with --conversation-end; "
            "--num-turns selects conversations by QA-turn count instead of "
            "by index range."
        )
    if (
        args.num_conversations is not None
        and args.num_turns is None
        and not args.match_conversations_from
    ):
        raise SystemExit(
            "--num-conversations requires --num-turns or "
            "--match-conversations-from to be set."
        )
    if args.match_conversations_from and args.match_conversations_from == args.model:
        raise SystemExit(
            "--match-conversations-from must name a different model than --model "
            "(the source cache would otherwise be reused as the generation cache)."
        )

    run_config = _build_run_config(args)
    mode = run_config["mode"]

    conversations = load_conversations(DEFAULT_INPUT)
    if args.match_conversations_from:
        start_filter = (
            args.conversation_start
            if _argv_has_option("--conversation-start")
            else None
        )
        end_filter = args.conversation_end
        if end_filter is not None and start_filter is None:
            start_filter = 0
        selected = select_conversations_matching_source(
            conversations,
            args.match_conversations_from,
            think=args.think,
            static_only=args.static_only,
            start=start_filter,
            end=end_filter,
            num_turns=args.num_turns,
            num_conversations=args.num_conversations,
        )
        multi_conversation = len(selected) > 1
    elif args.num_turns is not None:
        selected = select_conversations_by_turn_count(
            conversations, args.num_turns, args.num_conversations
        )
        multi_conversation = len(selected) > 1
    else:
        selected = select_conversations(conversations, args.conversation_start, args.conversation_end)
        multi_conversation = args.conversation_end is not None

    generator: VllmGenerator | None = None
    if mode != "evaluate_only":
        generator = VllmGenerator(
            args.model,
            base_url=args.base_url,
            think=args.think or None,
            temperature=TEMPERATURE,
        )

    force_reevaluate = bool(args.force_reevaluate)

    def _needs_judge_client() -> bool:
        if mode == "generate_only" or dump_dir is not None or load_dir is not None:
            return False
        if force_reevaluate:
            return True
        return any(
            _load_evaluation_cache(_evaluation_cache_path(idx, run_config)) is None
            for idx, _ in selected
        )

    # Skip creating a real judge when dump/load wrappers are used, or when every
    # selected conversation already has a matching evaluation cache.
    judge: VllmGenerator | None = None
    if _needs_judge_client():
        judge = VllmGenerator(
            run_config["judge_model"],
            base_url=run_config["judge_base_url"],
            think=run_config["judge_think"],
            temperature=TEMPERATURE,
        )

    checkpoint = _load_checkpoint()
    completed: dict[str, str] = {}
    if checkpoint is not None:
        if checkpoint.get("run_config") != run_config:
            logger.warning(
                "Checkpoint run configuration differs from current arguments. "
                "Previously completed conversations will still be skipped."
            )
        completed = checkpoint.get("completed", {})
        if completed and not force_reevaluate:
            logger.info(
                "Resuming: %d conversation(s) already completed.",
                len(completed),
            )

    try:
        for conversation_index, conversation in selected:
            key = str(conversation_index)
            if key in completed and not force_reevaluate:
                logger.info(
                    "Skipping conversation index=%d (already in checkpoint).",
                    conversation_index,
                )
                continue

            try:
                result = run_conversation(
                    conversation,
                    conversation_index,
                    generator,
                    judge,
                    run_config,
                    dump_dir=dump_dir,
                    load_dir=load_dir,
                    force_reevaluate=force_reevaluate,
                )
            except ConversationContextLengthSkipped as exc:
                logger.warning("%s Skipping to next.", exc)
                continue
            except Exception:
                logger.exception(
                    "Conversation index=%d failed; skipping to next.",
                    conversation_index,
                )
                continue

            if result is None:
                # generate_only mode: no result file to write.
                cache_path = _conversation_cache_path(conversation_index, run_config)
                print(f"Generation cached to {cache_path}", flush=True)
                continue

            if dump_dir is not None:
                # Prompts have been written; evaluation results are placeholder-only.
                prefix = _conv_prefix(conversation_index, run_config)
                print(
                    f"Judge prompts written to {dump_dir}/prompts/{prefix}/\n"
                    f"Blank response files created under {dump_dir}/responses/{prefix}/\n"
                    f"Fill in the response files, then re-run with "
                    "--load-judge-responses",
                    flush=True,
                )
                completed[key] = str(dump_dir)
                _save_checkpoint({"run_config": run_config, "completed": completed})
                continue

            output_path = _evaluation_cache_path(conversation_index, run_config)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            print(f"\nResult at {output_path}", flush=True)

            completed[key] = str(output_path)
            _save_checkpoint({"run_config": run_config, "completed": completed})

    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved to checkpoint; re-run to resume.", flush=True)
        raise SystemExit(1)

    _delete_checkpoint()

    if multi_conversation:
        if mode == "generate_only":
            label = "cached"
        elif dump_dir is not None:
            label = "dumped"
        else:
            label = "completed"
        print(f"\nAll {len(selected)} conversations {label}.", flush=True)


if __name__ == "__main__":
    main()
