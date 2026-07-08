"""Evaluate all persona-history system prompt methods on the biomedical dataset.

Compares ten system prompt strategies using the rubric judge. All LLM calls
run at temperature=0 for reproducibility. No cosine similarity or BERTScore
is computed; evaluation relies entirely on the rubric judge.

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
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime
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

DEFAULT_INPUT = Path("spikes/biomedical/biomedical-reference.jsonl")
DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_JUDGE_BASE_URL = "http://0.0.0.0:8000"
ANSWER_WINDOW = 3
RESULTS_DIR = Path("spikes/results/biomedical_eval")
CONVERSATIONS_DIR = RESULTS_DIR / "conversations"
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint.json"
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
) -> dict[str, str]:
    """Build all 10 system prompts for the evaluation run."""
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


def _conversation_cache_path(conversation_index: int, run_config: dict[str, Any]) -> Path:
    """Return the cache file path for the generation data of a conversation.

    The path encodes the conversation index and generation-model config so that
    changing the judge model (or any other non-generation parameter) reuses the
    same cached file.
    """
    model_slug = run_config["model"].replace("/", "_").replace(":", "_")
    think_suffix = "_think" if run_config.get("think") else ""
    return CONVERSATIONS_DIR / f"conv_{conversation_index}_{model_slug}{think_suffix}.json"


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


def write_result(
    output: dict[str, Any],
    *,
    multi_conversation: bool,
    conversation_index: int,
) -> Path:
    """Write one conversation result to the results directory and return its path."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if multi_conversation:
        filename = f"results_conv_{conversation_index}_{timestamp}.json"
    else:
        filename = f"results_{timestamp}.json"
    output_path = RESULTS_DIR / filename
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)
    return output_path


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
    }


def run_conversation(
    conversation: dict[str, Any],
    conversation_index: int,
    generator: Generator | None,
    judge: Generator | None,
    run_config: dict[str, Any],
) -> dict[str, Any] | None:
    """Run the evaluation pipeline for a single conversation.

    Generation steps (cached per conversation + model):
      1. Extract turn history (preserving exact_answer per agent turn).
      2. Generate all four persona representations.
      3. Build all 10 system prompts (generated + template variants).
      4. Generate answers for every system prompt across all turns.
      5. Build reference answers from exact_answer + agent response text.

    Evaluation steps (always run fresh, judge-model-dependent):
      6. Score with rubric judge; attach rankings to turn records.
      7. Assemble and return the result dict.

    The generation steps are skipped when a cache file already exists for this
    (conversation_index, model, think) combination, allowing re-evaluation with
    a different judge model without regenerating all answers.

    ``run_config["mode"]`` controls which steps run:
      ``"full"``           — generation (cache miss) + evaluation (default)
      ``"generate_only"``  — generation + caching only; returns None
      ``"evaluate_only"``  — evaluation only; raises if no cache exists
    """
    mode = run_config.get("mode", "full")
    conversation_id = conversation.get("conversation_id", "?")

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

        full_history = to_extractor_history(conversation)
        if not full_history:
            raise ValueError(
                f"Conversation index={conversation_index} (id={conversation_id}) "
                "produced no extractable turns."
            )

        trimmed_turns = 0
        while True:
            if trimmed_turns >= len(full_history):
                raise RuntimeError(
                    f"Conversation index={conversation_index} (id={conversation_id}) "
                    "context length exceeded even after trimming all turns."
                )

            history = full_history[: len(full_history) - trimmed_turns]

            try:
                logger.info(
                    "  Generating personas (%d turns, trimmed_turns=%d)...",
                    len(history),
                    trimmed_turns,
                )
                structured_persona = build_profile_from_history(history, generator).to_dict()
                freeform_persona = build_persona_from_history(history, generator).markdown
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

    judge_rankings: list[dict[str, Any]] = []
    pairwise_data: dict[str, Any] | None = None

    if run_rubric:
        logger.info(
            "  Running rubric judge (%d candidates × %d dimensions × %d turns)...",
            len(system_prompts),
            10,
            len(history),
        )
        judge_rankings = rubric_judge_answers(
            reference_answers,
            generated_answers,
            system_prompts,
            history,
            judge,
            user_profile=judge_user_profile,
        )
        if judge_rankings:
            turn_similarities = attach_judge_rankings(turn_similarities, judge_rankings)

    if run_pairwise:
        swap = run_config.get("pairwise_swap", True)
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
            judge,
            user_profile=judge_user_profile,
            swap=swap,
        )

    return build_conversation_result(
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
            "When --conversation-end is not set, only this conversation is run."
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
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    run_config = _build_run_config(args)
    mode = run_config["mode"]
    multi_conversation = args.conversation_end is not None

    conversations = load_conversations(DEFAULT_INPUT)
    selected = select_conversations(conversations, args.conversation_start, args.conversation_end)

    generator: VllmGenerator | None = None
    if mode != "evaluate_only":
        generator = VllmGenerator(
            args.model,
            base_url=args.base_url,
            think=args.think or None,
            temperature=TEMPERATURE,
        )

    judge: VllmGenerator | None = None
    if mode != "generate_only":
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
        if completed:
            logger.info(
                "Resuming: %d conversation(s) already completed.",
                len(completed),
            )

    try:
        for conversation_index, conversation in selected:
            key = str(conversation_index)
            if key in completed:
                logger.info(
                    "Skipping conversation index=%d (already in checkpoint).",
                    conversation_index,
                )
                continue

            result = run_conversation(
                conversation,
                conversation_index,
                generator,
                judge,
                run_config,
            )

            if result is None:
                # generate_only mode: no result file to write.
                cache_path = _conversation_cache_path(conversation_index, run_config)
                print(f"Generation cached to {cache_path}", flush=True)
                continue

            output_path = write_result(
                result,
                multi_conversation=multi_conversation,
                conversation_index=conversation_index,
            )

            print(json.dumps(result, indent=2, ensure_ascii=False))
            print(f"\nResult written to {output_path}", flush=True)

            completed[key] = str(output_path)
            _save_checkpoint({"run_config": run_config, "completed": completed})

    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved to checkpoint; re-run to resume.", flush=True)
        raise SystemExit(1)

    _delete_checkpoint()

    if multi_conversation:
        label = "cached" if mode == "generate_only" else "completed"
        print(f"\nAll {len(selected)} conversations {label}.", flush=True)


if __name__ == "__main__":
    main()
