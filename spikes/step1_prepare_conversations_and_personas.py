"""Generate structured and free-form personas from one reference conversation.

Examples:

    PYTHONPATH=src:. python spikes/step1_prepare_conversations_and_personas.py

    PYTHONPATH=src:. python spikes/step1_prepare_conversations_and_personas.py \\
        --collection biomedical

    PYTHONPATH=src:. python spikes/step1_prepare_conversations_and_personas.py \\
        --persona small_business_owner

    PYTHONPATH=src:. python spikes/step1_prepare_conversations_and_personas.py \\
        --list-personas
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from generation.prompt_builder import build_personalized_prompt
from langchain_core.documents import Document

try:
    from spikes.answer_similarity import (
        AnswerMetric,
        attach_judge_rankings,
        extract_reference_answers,
        rank_generated_answers_with_judge,
        score_generated_answers,
    )
    from spikes.freeform_persona_extractor import build_persona_from_history
    from spikes.graph_persona_extractor import (
        build_emg_from_history,
        build_mem0g_from_history,
    )
    from spikes.persona_extractor import Generator, build_profile_from_history
    from spikes.rubric_judge import rubric_judge_answers
    from spikes.system_prompt_generator import (
        freeform_personalized_history_system_prompt,
        freeform_personalized_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        personalized_system_prompt,
        static_system_prompt,
    )
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from answer_similarity import (  # type: ignore
        AnswerMetric,
        attach_judge_rankings,
        extract_reference_answers,
        rank_generated_answers_with_judge,
        score_generated_answers,
    )
    from freeform_persona_extractor import build_persona_from_history  # type: ignore
    from graph_persona_extractor import (  # type: ignore
        build_emg_from_history,
        build_mem0g_from_history,
    )
    from persona_extractor import Generator, build_profile_from_history  # type: ignore
    from rubric_judge import rubric_judge_answers  # type: ignore
    from system_prompt_generator import (  # type: ignore
        freeform_personalized_history_system_prompt,
        freeform_personalized_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        personalized_system_prompt,
        static_system_prompt,
    )


DEFAULT_FIQA_INPUT = Path("spikes/mtrag-reference.jsonl")
DEFAULT_BIOMEDICAL_INPUT = Path("spikes/biomedical/biomedical-reference.jsonl")
DEFAULT_PERSONA_FILE = Path("spikes/mtrag-personalized.jsonl")
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_BASE_URL = "http://0.0.0.0:8001"
DEFAULT_ANSWER_METRIC = "none"
DEFAULT_BERTSCORE_MODEL = "roberta-large"
DEFAULT_BERTSCORE_LANG = "en"
DEFAULT_BERTSCORE_DEVICE = "auto"
DEFAULT_BERTSCORE_BATCH_SIZE = 16
DEFAULT_ENABLE_LLM_JUDGE = True
ANSWER_WINDOW = 3
RESULTS_DIR = Path("spikes/results")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON objects from a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def is_answerable(record: dict[str, Any]) -> bool:
    """Return whether an MTRAG record is labeled answerable."""
    return record.get("Answerability") == ["ANSWERABLE"]


def load_fiqa_conversations(path: Path) -> list[dict[str, Any]]:
    """Load the most complete snapshot of each answerable MTRAG FiQA conversation."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in read_jsonl(path):
        collection = str(record.get("Collection", record.get("collection", "")))
        if "fiqa" in collection.lower() and is_answerable(record):
            grouped.setdefault(str(record["conversation_id"]), []).append(record)

    return [
        build_conversation(conversation_id, records)
        for conversation_id, records in sorted(grouped.items())
    ]


def build_conversation(
    conversation_id: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build one conversation from its longest MTRAG task snapshot."""
    snapshot = max(records, key=lambda record: len(record.get("input", [])))
    turns = [simple_turn(turn) for turn in snapshot.get("input", [])]
    turns.extend(simple_turn(turn) for turn in snapshot.get("targets", []))
    turn_contexts: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        turn_num = int(record.get("turn", 0))
        if turn_num:
            turn_contexts[turn_num] = record.get("contexts", [])
    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "turn_contexts": turn_contexts,
    }


def simple_turn(turn: dict[str, Any]) -> dict[str, str]:
    return {
        "speaker": str(turn.get("speaker", "")),
        "text": str(turn.get("text", "")),
    }


def to_extractor_history(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair MTRAG user and agent messages for the persona extractors."""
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
            })
            query = ""
    return history


def load_persona_overrides(path: Path) -> list[dict[str, Any]]:
    """Load persona query-override records from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Persona override file not found: {path}")
    return read_jsonl(path)


def list_personas_for_conversation(
    overrides: list[dict[str, Any]],
    conversation_id: str,
) -> list[str]:
    """Return persona slugs available for a conversation."""
    return sorted(
        str(record["persona_name"])
        for record in overrides
        if str(record.get("conversation_id", "")) == conversation_id and record.get("persona_name")
    )


def select_persona_override(
    overrides: list[dict[str, Any]],
    *,
    conversation_id: str,
    persona: str,
) -> dict[str, Any]:
    """Select one persona override record for a conversation."""
    matches = [
        record
        for record in overrides
        if str(record.get("conversation_id", "")) == conversation_id
        and str(record.get("persona_name", "")) == persona
    ]
    if not matches:
        available = list_personas_for_conversation(overrides, conversation_id)
        if available:
            available_text = ", ".join(available)
            raise ValueError(
                f"Persona {persona!r} not found for conversation {conversation_id}. "
                f"Available personas: {available_text}"
            )
        raise ValueError(
            f"Persona {persona!r} not found for conversation {conversation_id}. "
            "No persona overrides are defined for this conversation."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple persona override records found for conversation "
            f"{conversation_id} and persona {persona!r}."
        )
    return matches[0]


def _user_overrides_from_record(record: dict[str, Any]) -> list[str]:
    """Extract ordered user-query overrides from a persona record."""
    if "user_overrides" in record:
        overrides = record["user_overrides"]
        if not isinstance(overrides, list):
            raise ValueError("Persona record field 'user_overrides' must be a list.")
        return [str(item).strip() for item in overrides]

    turns = record.get("turns", [])
    if not isinstance(turns, list):
        raise ValueError("Persona record field 'turns' must be a list.")
    ordered = sorted(
        (turn for turn in turns if isinstance(turn, dict)),
        key=lambda turn: int(turn.get("turn_id", 0)),
    )
    return [str(turn.get("query", "")).strip() for turn in ordered]


def apply_user_overrides(
    history: list[dict[str, Any]],
    user_overrides: list[str],
) -> list[dict[str, Any]]:
    """Replace user queries while preserving reference responses and contexts."""
    if len(user_overrides) != len(history):
        raise ValueError(
            f"Expected {len(history)} user overrides, got {len(user_overrides)}."
        )

    updated: list[dict[str, Any]] = []
    for turn, override in zip(history, user_overrides, strict=True):
        query = override.strip()
        if not query:
            raise ValueError(
                f"Empty override for turn {turn.get('turn_id', '?')}."
            )
        updated.append({
            **turn,
            "original_query": turn["query"],
            "query": query,
        })
    return updated


def contexts_to_documents(contexts: list[dict[str, Any]]) -> list[Document]:
    """Convert MTRAG context dicts into LangChain documents for prompt assembly."""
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


def build_rag_query_prompt(
    question: str,
    contexts: list[dict[str, Any]],
    prior_history: list[dict[str, Any]],
) -> str:
    """Assemble a user prompt with retrieved context and recent conversation history."""
    retrieved_docs = contexts_to_documents(contexts)
    recent_history = prior_history[-ANSWER_WINDOW:] if ANSWER_WINDOW else prior_history
    return build_personalized_prompt(question, retrieved_docs, recent_history)


def generate_personas(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    """Generate all spike persona representations from the same history."""
    structured = build_profile_from_history(conversation_history, generator)
    freeform = build_persona_from_history(conversation_history, generator)
    emg = build_emg_from_history(conversation_history, generator)
    mem0g = build_mem0g_from_history(conversation_history, generator)
    return structured.to_dict(), freeform.markdown, emg.to_dict(), mem0g.to_dict()


def generate_system_prompts(
    structured_persona: dict[str, Any],
    freeform_persona: str,
    emg_persona: dict[str, Any],
    mem0g_persona: dict[str, Any],
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> dict[str, str]:
    """Generate two system prompts for each persona representation."""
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
        "structured_persona": personalized_system_prompt(
            structured_values,
            generator,
        ),
        "structured_persona_and_history": personalized_history_system_prompt(
            structured_values,
            conversation_history,
            generator,
        ),
        "freeform_persona": freeform_personalized_system_prompt(
            freeform_persona,
            generator,
        ),
        "freeform_persona_and_history": freeform_personalized_history_system_prompt(
            freeform_persona,
            conversation_history,
            generator,
        ),
        "emg_persona": freeform_personalized_system_prompt(
            emg_evidence,
            generator,
        ),
        "emg_persona_and_history": freeform_personalized_history_system_prompt(
            emg_evidence,
            conversation_history,
            generator,
        ),
        "mem0g_persona": freeform_personalized_system_prompt(
            mem0g_evidence,
            generator,
        ),
        "mem0g_persona_and_history": freeform_personalized_history_system_prompt(
            mem0g_evidence,
            conversation_history,
            generator,
        ),
    }


def format_emg_evidence(emg_persona: dict[str, Any]) -> str:
    """Format EMG memory nodes as persona evidence for prompt generation."""
    memories = emg_persona.get("memories", [])
    lines = [
        f"- {memory.get('text', '').strip()}"
        for memory in memories
        if isinstance(memory, dict) and memory.get("text", "").strip()
    ]
    return "## EMG Memory Graph\n" + ("\n".join(lines) if lines else "(empty)")


def extract_jsonl_persona(
    conversation: dict[str, Any],
    override_record: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Extract the predetermined persona dict from a JSONL record.

    For personalized MTRAG runs the persona lives at the top level of the
    override record (``mtrag-personalized.jsonl``).  For biomedical runs it is
    nested under ``metadata.persona`` in the conversation record
    (``biomedical-reference.jsonl``).  Returns ``None`` when neither source
    carries a persona dict, which is the case for plain (non-personalized) MTRAG
    runs — the rubric judge will then fall back to the per-candidate system prompt.
    """
    if override_record is not None:
        persona = override_record.get("persona")
        if isinstance(persona, dict) and persona:
            return persona

    persona = conversation.get("metadata", {}).get("persona")
    if isinstance(persona, dict) and persona:
        return persona

    return None


def format_jsonl_persona_as_user_profile(persona_dict: dict[str, Any]) -> str:
    """Format a JSONL persona dict as a human-readable USER_PROFILE string.

    Renders all scalar fields as a bulleted list followed by the goals list.
    The output is used as the USER_PROFILE input for the rubric judge so it can
    evaluate expertise calibration, preference alignment, and personalisation
    depth against the intended audience.
    """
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


def format_mem0g_evidence(mem0g_persona: dict[str, Any]) -> str:
    """Format Mem0g triplets as persona evidence for prompt generation."""
    entities = {
        entity.get("id"): entity.get("name")
        for entity in mem0g_persona.get("entities", [])
        if isinstance(entity, dict)
    }
    lines = []
    for triplet in mem0g_persona.get("triplets", []):
        if not isinstance(triplet, dict):
            continue
        source = entities.get(triplet.get("source_id"))
        destination = entities.get(triplet.get("dest_id"))
        relation = triplet.get("relation")
        if source and relation and destination:
            lines.append(f"- ({source}) --[{relation}]--> ({destination})")
    return "## Mem0g Knowledge Graph\n" + ("\n".join(lines) if lines else "(empty)")


def create_answer_record(
    conversation: dict[str, Any],
    conversation_history: list[dict[str, Any]],
    system_prompts: dict[str, str],
    generator: Generator,
    embedder: Any | None,
    *,
    judge: Generator | None = None,
    answer_metric: AnswerMetric,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
    judge_user_profile: str | None = None,
) -> dict[str, Any]:
    """Generate answers and score each turn against reference baselines."""
    judge = judge or generator
    generated_answers: dict[str, list[str]] = {}
    for name, system_prompt in system_prompts.items():
        answers: list[str] = []
        prior_history: list[dict[str, Any]] = []
        for turn in conversation_history:
            prompt = build_rag_query_prompt(
                turn["query"],
                turn.get("contexts", []),
                prior_history,
            )
            answer = generator.generate(prompt, system_prompt=system_prompt)
            answers.append(answer)
            prior_history.append({"query": turn["query"], "response": answer})
        generated_answers[name] = answers
    reference_answers = extract_reference_answers(conversation_history, judge)
    turn_similarities = score_generated_answers(
        reference_answers,
        generated_answers,
        embedder,
        metric=answer_metric,
        bertscore_model=bertscore_model,
        bertscore_lang=bertscore_lang,
        bertscore_device=bertscore_device,
        bertscore_batch_size=bertscore_batch_size,
    )
    if enable_llm_judge and use_rubric_judge:
        judge_rankings = rubric_judge_answers(
            reference_answers,
            generated_answers,
            system_prompts,
            conversation_history,
            judge,
            user_profile=judge_user_profile,
        )
    elif enable_llm_judge:
        judge_rankings = rank_generated_answers_with_judge(
            reference_answers,
            generated_answers,
            judge,
        )
    else:
        judge_rankings = []
    if judge_rankings:
        turn_similarities = attach_judge_rankings(turn_similarities, judge_rankings)

    return {
        "conversation_id": conversation["conversation_id"],
        "scoring_config": {
            "answer_metric": answer_metric,
            "bertscore_model": bertscore_model,
            "bertscore_lang": bertscore_lang,
            "bertscore_device": bertscore_device,
            "bertscore_batch_size": bertscore_batch_size,
            "llm_judge_enabled": enable_llm_judge,
            "rubric_judge_enabled": use_rubric_judge and enable_llm_judge,
        },
        "turn_similarities": turn_similarities,
        "judge_rankings": judge_rankings,
    }


def default_input_for_collection(collection: str) -> Path:
    """Return the default reference JSONL path for a dataset collection."""
    if collection == "biomedical":
        return DEFAULT_BIOMEDICAL_INPUT
    return DEFAULT_FIQA_INPUT


def resolve_input_path(input_path: Path | None, collection: str) -> Path:
    """Resolve the input JSONL path, using collection-specific defaults when omitted."""
    return input_path if input_path is not None else default_input_for_collection(collection)


def load_conversations(
    input_path: Path,
    collection: str,
) -> list[dict[str, Any]]:
    """Load conversations from either the FiQA MTRAG format or the biomedical format."""
    if collection == "biomedical":
        try:
            from spikes.biomedical import load_biomedical_conversations
        except ModuleNotFoundError:
            from biomedical import load_biomedical_conversations  # type: ignore
        return load_biomedical_conversations(input_path)
    return load_fiqa_conversations(input_path)


def select_conversation(
    conversations: list[dict[str, Any]],
    conversation_index: int,
) -> dict[str, Any]:
    """Return one conversation, raising a clear error when the index is invalid."""
    if not conversations:
        raise ValueError("No conversations found in the input file.")
    if conversation_index < 0 or conversation_index >= len(conversations):
        last_index = len(conversations) - 1
        raise ValueError(
            f"conversation_index {conversation_index} is out of range; "
            f"input contains {len(conversations)} conversation(s) "
            f"(valid 0-based indices: 0..{last_index})."
        )
    return conversations[conversation_index]


def run_example(
    input_path: Path,
    conversation_index: int,
    generator: Generator,
    embedder: Any | None,
    *,
    judge: Generator | None = None,
    collection: str = "fiqa",
    persona: str | None = None,
    persona_file: Path | None = None,
    answer_metric: AnswerMetric,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
    dict[str, Any],
]:
    """Generate personas, system prompts, and answer comparisons for one conversation."""
    conversations = load_conversations(input_path, collection)
    conversation = select_conversation(conversations, conversation_index)
    history = to_extractor_history(conversation)
    override_record: dict[str, Any] | None = None
    if persona is not None:
        override_record = select_persona_override(
            load_persona_overrides(persona_file or DEFAULT_PERSONA_FILE),
            conversation_id=conversation["conversation_id"],
            persona=persona,
        )
        history = apply_user_overrides(
            history,
            _user_overrides_from_record(override_record),
        )
    structured, freeform, emg, mem0g = generate_personas(history, generator)
    system_prompts = generate_system_prompts(
        structured,
        freeform,
        emg,
        mem0g,
        history,
        generator,
    )
    # Build the ground-truth USER_PROFILE for the rubric judge directly from the
    # predetermined persona stored in the JSONL file — not from the LLM-generated
    # personas.  For personalized MTRAG the persona is in the override record
    # (mtrag-personalized.jsonl).  For biomedical it lives under metadata.persona
    # (biomedical-reference.jsonl).  For plain MTRAG with no persona override,
    # extract_jsonl_persona returns None and the judge falls back to the
    # per-candidate system prompt.
    judge_user_profile: str | None = None
    if use_rubric_judge:
        jsonl_persona = extract_jsonl_persona(conversation, override_record)
        if jsonl_persona is not None:
            judge_user_profile = format_jsonl_persona_as_user_profile(jsonl_persona)
    answer_record = create_answer_record(
        conversation,
        history,
        system_prompts,
        generator,
        embedder,
        judge=judge,
        answer_metric=answer_metric,
        bertscore_model=bertscore_model,
        bertscore_lang=bertscore_lang,
        bertscore_device=bertscore_device,
        bertscore_batch_size=bertscore_batch_size,
        enable_llm_judge=enable_llm_judge,
        use_rubric_judge=use_rubric_judge,
        judge_user_profile=judge_user_profile,
    )
    return history, structured, freeform, emg, mem0g, system_prompts, answer_record


def build_example_results(
    history: list[dict[str, Any]],
    structured_persona: dict[str, Any],
    freeform_persona: str,
    emg_persona: dict[str, Any],
    mem0g_persona: dict[str, Any],
    system_prompts: dict[str, str],
    answer_record: dict[str, Any],
    *,
    conversation_index: int,
    input_path: Path,
    collection: str = "fiqa",
    model: str,
    base_url: str,
    think: bool,
    judge_model: str,
    judge_base_url: str,
    judge_think: bool,
    answer_metric: AnswerMetric,
    embedding_model: str,
    embedding_base_url: str,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
    persona: str | None = None,
    persona_file: Path | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable record produced by the step-1 example run."""
    scoring_config = answer_record["scoring_config"]
    context_counts = {
        turn["turn_id"]: len(turn.get("contexts", [])) for turn in history
    }
    original_queries = {
        turn["turn_id"]: turn["original_query"]
        for turn in history
        if turn.get("original_query")
    }
    return {
        "config": {
            "conversation_index": conversation_index,
            "input": str(input_path),
            "collection": collection,
            "persona": persona,
            "persona_file": str(persona_file) if persona else None,
            "model": model,
            "base_url": base_url,
            "think": think,
            "judge_model": judge_model,
            "judge_base_url": judge_base_url,
            "judge_think": judge_think,
            "answer_metric": scoring_config["answer_metric"],
            "embedding_model": embedding_model,
            "embedding_base_url": embedding_base_url,
            "bertscore_model": scoring_config["bertscore_model"],
            "bertscore_lang": scoring_config["bertscore_lang"],
            "bertscore_device": scoring_config["bertscore_device"],
            "bertscore_batch_size": scoring_config["bertscore_batch_size"],
            "llm_judge_enabled": scoring_config["llm_judge_enabled"],
            "rubric_judge_enabled": scoring_config.get("rubric_judge_enabled", False),
        },
        "conversation": {
            "id": answer_record["conversation_id"],
            "turns": [
                {
                    "turn_id": turn["turn_id"],
                    "query": turn["query"],
                    **(
                        {"original_query": original_queries[turn["turn_id"]]}
                        if turn["turn_id"] in original_queries
                        else {}
                    ),
                    "context_count": context_counts.get(turn["turn_id"], 0),
                    "reference_response": turn.get("original_response", ""),
                    "golden_answer": turn.get("golden_answer", ""),
                    "hallucinated_answer": turn.get("hallucinated_answer", ""),
                }
                for turn in answer_record["turn_similarities"]
            ],
        },
        "personas": {
            "structured": _compact_structured_persona(structured_persona),
            "freeform": freeform_persona,
            "emg": emg_persona,
            "mem0g": mem0g_persona,
        },
        "system_prompts": system_prompts,
        "evaluation": {
            "metric": scoring_config["answer_metric"],
            "llm_judge_enabled": scoring_config["llm_judge_enabled"],
            "rubric_judge_enabled": scoring_config.get("rubric_judge_enabled", False),
            "method_averages": compute_method_average_scores(
                answer_record["turn_similarities"],
            ),
            "turns": _build_evaluation_turns(
                answer_record["turn_similarities"],
                answer_record["judge_rankings"],
                original_queries=original_queries,
            ),
        },
    }


def _compact_structured_persona(persona: dict[str, Any]) -> dict[str, Any]:
    """Return only non-null fields from a structured persona."""
    return {
        name: field
        for name, field in persona.items()
        if name == "_meta" or (
            isinstance(field, dict) and field.get("value") not in (None, "", [])
        )
    }


def compute_method_average_scores(
    turn_similarities: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute per-method average scores across all evaluated turns."""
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
            score_key: sum(values) / len(values)
            for score_key, values in sorted(score_lists.items())
        }
        entry["turn_count"] = len(next(iter(score_lists.values())))
        averages[prompt_name] = entry

    return averages


def _build_evaluation_turns(
    turn_similarities: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
    *,
    original_queries: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Merge per-turn scoring and judge data into a single readable structure."""
    judge_by_turn = {r["turn_id"]: r for r in judge_rankings}
    turns = []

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
                "score_to_golden",
                "similarity_to_golden",
                "surpasses_hallucinated",
                "surpasses_reference",
            ):
                if key in prompt_score:
                    short = key.removeprefix("llm_judge_")
                    entry[short] = prompt_score[key]
            candidates[prompt_name] = entry

        turn_out: dict[str, Any] = {
            "turn_id": turn_id,
            "query": turn.get("query", ""),
            "golden_answer": turn.get("golden_answer", ""),
            "hallucinated_answer": turn.get("hallucinated_answer", ""),
            "candidates": candidates,
        }
        if original_queries and turn_id in original_queries:
            turn_out["original_query"] = original_queries[turn_id]

        # Include judge health only when there is something worth flagging.
        health = _build_judge_health(judge)
        if health:
            turn_out["judge_health"] = health

        turns.append(turn_out)

    return turns


def _build_judge_health(judge: dict[str, Any]) -> dict[str, Any]:
    """Return a judge health dict with only the fields that indicate a problem."""
    health: dict[str, Any] = {}
    for key in (
        "parse_error",
        "original_parse_error",
        "repair_error",
        "reason_parse_error",
    ):
        val = judge.get(key)
        if val:
            health[key] = val
    for key in ("salvaged_from_text", "reason_salvaged_from_text"):
        if judge.get(key):
            health[key] = True
    if judge.get("parse_error") and judge.get("raw_response"):
        health["raw_response"] = judge["raw_response"]
    if judge.get("repaired_response"):
        health["repaired_response"] = judge["repaired_response"]
    return health


def write_results(output: dict[str, Any]) -> Path:
    """Write example results to a timestamped file and spikes/results/results.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = RESULTS_DIR / f"results_{timestamp}.json"

    for path in (output_path, RESULTS_DIR / "results.json"):
        with path.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, ensure_ascii=False)

    return output_path


def print_example(output: dict[str, Any]) -> None:
    print(json.dumps(output, indent=2, ensure_ascii=False))


def build_generator(model: str, base_url: str, *, think: bool = False) -> Generator:
    """Create the vLLM generator used by this research spike.

    Pass ``think=True`` to enable chain-of-thought for Qwen3-style reasoning
    models.  The thinking block is stripped automatically by VllmGenerator, so
    the persona extractor and system-prompt generator only see the final answer.
    """
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from generation.vllm_generator import VllmGenerator

    return VllmGenerator(model, base_url=base_url, think=think)


def build_embedder(model: str, base_url: str) -> Any:
    """Create the vLLM embedder used for answer-similarity scoring."""
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from embeddings.vllm_embedder import VllmEmbedder

    return VllmEmbedder(model, base_url=base_url)


def resolve_judge_settings(args: argparse.Namespace) -> tuple[str, str, bool]:
    """Return judge model settings, defaulting to the generation model settings."""
    judge_model = args.judge_model or args.model
    judge_base_url = args.judge_base_url or args.base_url
    judge_think = args.think if args.judge_think is None else args.judge_think
    return judge_model, judge_base_url, judge_think


def add_judge_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add CLI flags for configuring a separate LLM-as-a-judge model."""
    parser.add_argument(
        "--judge-model",
        default=None,
        help="vLLM model for LLM-as-a-judge evaluation (default: same as --model).",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="vLLM server base URL for the judge model (default: same as --base-url).",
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate personas and answer comparisons from one reference conversation."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Path to the reference JSONL file. Defaults to "
            f"{DEFAULT_BIOMEDICAL_INPUT} for --collection biomedical, "
            f"otherwise {DEFAULT_FIQA_INPUT}."
        ),
    )
    parser.add_argument(
        "--collection",
        choices=["fiqa", "biomedical"],
        default="fiqa",
        help=(
            "Dataset format to load. 'fiqa' (default) loads the MTRAG FiQA format; "
            "'biomedical' loads the BioASQ medical PoC format."
        ),
    )
    parser.add_argument("--conversation-index", type=int, default=0)
    parser.add_argument(
        "--persona",
        default=None,
        help=(
            "Persona slug from the override file whose user queries replace the "
            "reference conversation before persona extraction and answer generation."
        ),
    )
    parser.add_argument(
        "--persona-file",
        type=Path,
        default=DEFAULT_PERSONA_FILE,
        help=f"Path to persona query overrides (default: {DEFAULT_PERSONA_FILE}).",
    )
    parser.add_argument(
        "--list-personas",
        action="store_true",
        help="List available persona slugs for the selected conversation and exit.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"vLLM model for persona extraction, system-prompt generation, and answer "
            f"generation (default: {DEFAULT_MODEL}). Also used for the LLM judge "
            "when --judge-model is not set."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help=(
            f"vLLM server base URL for generation (default: {DEFAULT_MODEL_BASE_URL}). "
            "Also used for the judge when --judge-base-url is not set."
        ),
    )
    add_judge_model_arguments(parser)
    parser.add_argument(
        "--answer-metric",
        choices=["none", "bertscore", "embedding_cosine"],
        default=DEFAULT_ANSWER_METRIC,
        help=(
            "Answer evaluation metric. The default is none; bertscore enables "
            "BERTScore and embedding_cosine preserves the previous vLLM-embedding "
            "cosine comparison."
        ),
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument(
        "--embedding-base-url",
        default=DEFAULT_EMBEDDING_BASE_URL,
        help="vLLM server root URL for embeddings (defaults to --base-url).",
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
        "--bertscore-model",
        default=DEFAULT_BERTSCORE_MODEL,
        help="Hugging Face model used by BERTScore.",
    )
    parser.add_argument(
        "--bertscore-lang",
        default=DEFAULT_BERTSCORE_LANG,
        help="BERTScore language code.",
    )
    parser.add_argument(
        "--bertscore-device",
        default=DEFAULT_BERTSCORE_DEVICE,
        help="BERTScore device: auto, cuda, cpu, cuda:0, etc.",
    )
    parser.add_argument(
        "--bertscore-batch-size",
        type=int,
        default=DEFAULT_BERTSCORE_BATCH_SIZE,
        help="Batch size for BERTScore scoring.",
    )
    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        default=not DEFAULT_ENABLE_LLM_JUDGE,
        help="Skip LLM-as-a-judge ranking and only compute metric scores.",
    )
    parser.add_argument(
        "--rubric-judge",
        action="store_true",
        default=False,
        help=(
            "Use the rubric-based LLM judge instead of the simple judge. "
            "Issues 10 separate LLM calls per candidate per turn (one per rubric dimension) "
            "and computes a weighted composite score. Recommended for --collection biomedical "
            "and personalized (--persona) runs."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = resolve_input_path(args.input, args.collection)

    if args.list_personas:
        conversations = load_conversations(input_path, args.collection)
        conversation = select_conversation(conversations, args.conversation_index)
        overrides = load_persona_overrides(args.persona_file)
        personas = list_personas_for_conversation(
            overrides,
            conversation["conversation_id"],
        )
        print(f"conversation_id: {conversation['conversation_id']}")
        print(f"conversation_index: {args.conversation_index}")
        if personas:
            for slug in personas:
                print(slug)
        else:
            print("No persona overrides found for this conversation.")
        return

    embedding_base_url = args.embedding_base_url or args.base_url
    judge_model, judge_base_url, judge_think = resolve_judge_settings(args)
    generator = build_generator(args.model, args.base_url, think=args.think)
    judge = build_generator(judge_model, judge_base_url, think=judge_think)
    embedder = (
        build_embedder(args.embedding_model, embedding_base_url)
        if args.answer_metric == "embedding_cosine"
        else None
    )
    (
        history,
        structured,
        freeform,
        emg,
        mem0g,
        system_prompts,
        answer_record,
    ) = run_example(
        input_path,
        args.conversation_index,
        generator,
        embedder,
        judge=judge,
        collection=args.collection,
        persona=args.persona,
        persona_file=args.persona_file,
        answer_metric=args.answer_metric,
        bertscore_model=args.bertscore_model,
        bertscore_lang=args.bertscore_lang,
        bertscore_device=args.bertscore_device,
        bertscore_batch_size=args.bertscore_batch_size,
        enable_llm_judge=not args.skip_llm_judge,
        use_rubric_judge=args.rubric_judge,
    )
    output = build_example_results(
        history,
        structured,
        freeform,
        emg,
        mem0g,
        system_prompts,
        answer_record,
        conversation_index=args.conversation_index,
        input_path=input_path,
        collection=args.collection,
        model=args.model,
        base_url=args.base_url,
        think=args.think,
        judge_model=judge_model,
        judge_base_url=judge_base_url,
        judge_think=judge_think,
        answer_metric=args.answer_metric,
        embedding_model=args.embedding_model,
        embedding_base_url=embedding_base_url,
        bertscore_model=args.bertscore_model,
        bertscore_lang=args.bertscore_lang,
        bertscore_device=args.bertscore_device,
        bertscore_batch_size=args.bertscore_batch_size,
        enable_llm_judge=not args.skip_llm_judge,
        use_rubric_judge=args.rubric_judge,
        persona=args.persona,
        persona_file=args.persona_file,
    )
    output_path = write_results(output)
    print_example(output)
    print(f"\nResults written to {output_path}")


if __name__ == "__main__":
    main()
