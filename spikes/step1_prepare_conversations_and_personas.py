"""Generate structured and free-form personas from one MTRAG FiQA conversation.

Example:

    PYTHONPATH=src:. python spikes/step1_prepare_conversations_and_personas.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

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
    from system_prompt_generator import (  # type: ignore
        freeform_personalized_history_system_prompt,
        freeform_personalized_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        personalized_system_prompt,
        static_system_prompt,
    )


DEFAULT_INPUT = Path("spikes/mtrag-reference.jsonl")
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
    return {"conversation_id": conversation_id, "turns": turns}


def simple_turn(turn: dict[str, Any]) -> dict[str, str]:
    return {
        "speaker": str(turn.get("speaker", "")),
        "text": str(turn.get("text", "")),
    }


def to_extractor_history(conversation: dict[str, Any]) -> list[dict[str, str]]:
    """Pair MTRAG user and agent messages for the persona extractors."""
    history: list[dict[str, str]] = []
    query = ""

    for turn in conversation["turns"]:
        speaker = turn["speaker"].lower()
        text = turn["text"].strip()
        if speaker == "user":
            query = text
        elif speaker in {"agent", "assistant"} and query:
            history.append({
                "turn_id": str(len(history) + 1),
                "query": query,
                "response": text,
            })
            query = ""
    return history


def generate_personas(
    conversation_history: list[dict[str, str]],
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
    conversation_history: list[dict[str, str]],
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
    conversation_history: list[dict[str, str]],
    system_prompts: dict[str, str],
    generator: Generator,
    embedder: Any | None,
    *,
    answer_metric: AnswerMetric,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
) -> dict[str, Any]:
    """Generate answers and score each turn against reference baselines."""
    questions = [turn["query"] for turn in conversation_history]
    answers = [turn["response"] for turn in conversation_history]
    generated_answers = {
        name: [
            generator.generate(question, system_prompt=system_prompt)
            for question in questions
        ]
        for name, system_prompt in system_prompts.items()
    }
    reference_answers = extract_reference_answers(conversation_history, generator)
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
    judge_rankings = (
        rank_generated_answers_with_judge(
            reference_answers,
            generated_answers,
            generator,
        )
        if enable_llm_judge
        else []
    )
    if judge_rankings:
        turn_similarities = attach_judge_rankings(turn_similarities, judge_rankings)

    return {
        "conversation": conversation,
        "questions": questions,
        "answers": answers,
        "generated_answers": generated_answers,
        "reference_answers": reference_answers,
        "scoring_config": {
            "answer_metric": answer_metric,
            "bertscore_model": bertscore_model,
            "bertscore_lang": bertscore_lang,
            "bertscore_device": bertscore_device,
            "bertscore_batch_size": bertscore_batch_size,
            "llm_judge_enabled": enable_llm_judge,
        },
        "llm_judge_rankings": judge_rankings,
        "llm_judge_diagnostics": build_judge_diagnostics(judge_rankings),
        "turn_similarities": turn_similarities,
    }


def build_judge_diagnostics(
    judge_rankings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a compact per-turn view of judge scores, rankings, and parse metadata."""
    diagnostics: list[dict[str, Any]] = []
    for item in judge_rankings:
        diagnostics.append({
            "turn_id": item.get("turn_id"),
            "parse_error": item.get("parse_error"),
            "original_parse_error": item.get("original_parse_error"),
            "repaired_response_present": bool(item.get("repaired_response")),
            "reason_parse_error": item.get("reason_parse_error"),
            "reason_salvaged_from_text": bool(item.get("reason_salvaged_from_text")),
            "scores": item.get("score_items", []),
            "rankings": item.get("rankings", []),
        })
    return diagnostics


def run_example(
    input_path: Path,
    conversation_index: int,
    generator: Generator,
    embedder: Any | None,
    *,
    answer_metric: AnswerMetric,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
) -> tuple[
    list[dict[str, str]],
    dict[str, Any],
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
    dict[str, Any],
]:
    """Generate personas, system prompts, and answer comparisons for one conversation."""
    conversations = load_fiqa_conversations(input_path)
    conversation = conversations[conversation_index]
    history = to_extractor_history(conversation)
    structured, freeform, emg, mem0g = generate_personas(history, generator)
    system_prompts = generate_system_prompts(
        structured,
        freeform,
        emg,
        mem0g,
        history,
        generator,
    )
    answer_record = create_answer_record(
        conversation,
        history,
        system_prompts,
        generator,
        embedder,
        answer_metric=answer_metric,
        bertscore_model=bertscore_model,
        bertscore_lang=bertscore_lang,
        bertscore_device=bertscore_device,
        bertscore_batch_size=bertscore_batch_size,
        enable_llm_judge=enable_llm_judge,
    )
    return history, structured, freeform, emg, mem0g, system_prompts, answer_record


def build_example_results(
    history: list[dict[str, str]],
    structured_persona: dict[str, Any],
    freeform_persona: str,
    emg_persona: dict[str, Any],
    mem0g_persona: dict[str, Any],
    system_prompts: dict[str, str],
    answer_record: dict[str, Any],
    *,
    conversation_index: int,
    input_path: Path,
    model: str,
    base_url: str,
    think: bool,
    answer_metric: AnswerMetric,
    embedding_model: str,
    embedding_base_url: str,
    bertscore_model: str,
    bertscore_lang: str,
    bertscore_device: str,
    bertscore_batch_size: int,
    enable_llm_judge: bool,
) -> dict[str, Any]:
    """Build the JSON-serializable record produced by the step-1 example run."""
    return {
        "conversation_index": conversation_index,
        "conversation_history": history,
        "structured_persona": structured_persona,
        "freeform_persona": freeform_persona,
        "emg_persona": emg_persona,
        "mem0g_persona": mem0g_persona,
        "system_prompts": system_prompts,
        "answer_comparison": answer_record,
        "config": {
            "input": str(input_path),
            "model": model,
            "base_url": base_url,
            "think": think,
            "answer_metric": answer_metric,
            "embedding_model": embedding_model,
            "embedding_base_url": embedding_base_url,
            "bertscore_model": bertscore_model,
            "bertscore_lang": bertscore_lang,
            "bertscore_device": bertscore_device,
            "bertscore_batch_size": bertscore_batch_size,
            "llm_judge_enabled": enable_llm_judge,
        },
    }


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate two personas from one MTRAG FiQA conversation."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--conversation-index", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_MODEL_BASE_URL)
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
    return parser


def main() -> None:
    args = build_parser().parse_args()
    embedding_base_url = args.embedding_base_url or args.base_url
    generator = build_generator(args.model, args.base_url, think=args.think)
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
        args.input,
        args.conversation_index,
        generator,
        embedder,
        answer_metric=args.answer_metric,
        bertscore_model=args.bertscore_model,
        bertscore_lang=args.bertscore_lang,
        bertscore_device=args.bertscore_device,
        bertscore_batch_size=args.bertscore_batch_size,
        enable_llm_judge=not args.skip_llm_judge,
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
        input_path=args.input,
        model=args.model,
        base_url=args.base_url,
        think=args.think,
        answer_metric=args.answer_metric,
        embedding_model=args.embedding_model,
        embedding_base_url=embedding_base_url,
        bertscore_model=args.bertscore_model,
        bertscore_lang=args.bertscore_lang,
        bertscore_device=args.bertscore_device,
        bertscore_batch_size=args.bertscore_batch_size,
        enable_llm_judge=not args.skip_llm_judge,
    )
    output_path = write_results(output)
    print_example(output)
    print(f"\nResults written to {output_path}")


if __name__ == "__main__":
    main()
