"""Compare LLM-generated system prompts against fixed persona templates.

This spike omits EMG/Mem0g persona methods and answer-similarity metrics
(BERTScore, embedding cosine). Evaluation relies on the LLM judge (or rubric
judge) to compare template-based vs. generated system prompts.

Examples:

    PYTHONPATH=src:. python spikes/step1_template_vs_generated_system_prompts.py

    PYTHONPATH=src:. python spikes/step1_template_vs_generated_system_prompts.py \\
        --collection biomedical

    PYTHONPATH=src:. python spikes/step1_template_vs_generated_system_prompts.py \\
        --persona small_business_owner --rubric-judge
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
        attach_judge_rankings,
        extract_reference_answers,
        rank_generated_answers_with_judge,
        score_generated_answers,
    )
    from spikes.freeform_persona_extractor import build_persona_from_history
    from spikes.persona_extractor import Generator, build_profile_from_history
    from spikes.rubric_judge import rubric_judge_answers
    from spikes.step1_prepare_conversations_and_personas import (
        DEFAULT_BIOMEDICAL_INPUT,
        DEFAULT_FIQA_INPUT,
        DEFAULT_PERSONA_FILE,
        add_judge_model_arguments,
        apply_user_overrides,
        build_generator,
        compute_method_average_scores,
        default_input_for_collection,
        extract_jsonl_persona,
        format_jsonl_persona_as_user_profile,
        list_personas_for_conversation,
        load_conversations,
        load_persona_overrides,
        print_example,
        resolve_input_path,
        resolve_judge_settings,
        select_conversation,
        select_persona_override,
        to_extractor_history,
        _compact_structured_persona,
        _user_overrides_from_record,
    )
    from spikes.system_prompt_generator import (
        freeform_personalized_history_system_prompt,
        freeform_personalized_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        personalized_system_prompt,
        static_system_prompt,
        template_freeform_personalized_history_system_prompt,
        template_freeform_personalized_system_prompt,
        template_personalized_history_system_prompt,
        template_personalized_system_prompt,
    )
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from answer_similarity import (  # type: ignore
        attach_judge_rankings,
        extract_reference_answers,
        rank_generated_answers_with_judge,
        score_generated_answers,
    )
    from freeform_persona_extractor import build_persona_from_history  # type: ignore
    from persona_extractor import Generator, build_profile_from_history  # type: ignore
    from rubric_judge import rubric_judge_answers  # type: ignore
    from step1_prepare_conversations_and_personas import (  # type: ignore
        DEFAULT_BIOMEDICAL_INPUT,
        DEFAULT_FIQA_INPUT,
        DEFAULT_PERSONA_FILE,
        add_judge_model_arguments,
        apply_user_overrides,
        build_generator,
        compute_method_average_scores,
        default_input_for_collection,
        extract_jsonl_persona,
        format_jsonl_persona_as_user_profile,
        list_personas_for_conversation,
        load_conversations,
        load_persona_overrides,
        print_example,
        resolve_input_path,
        resolve_judge_settings,
        select_conversation,
        select_persona_override,
        to_extractor_history,
        _compact_structured_persona,
        _user_overrides_from_record,
    )
    from system_prompt_generator import (  # type: ignore
        freeform_personalized_history_system_prompt,
        freeform_personalized_system_prompt,
        misleading_system_prompt,
        personalized_history_system_prompt,
        personalized_system_prompt,
        static_system_prompt,
        template_freeform_personalized_history_system_prompt,
        template_freeform_personalized_system_prompt,
        template_personalized_history_system_prompt,
        template_personalized_system_prompt,
    )


DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_ENABLE_LLM_JUDGE = True
ANSWER_WINDOW = 3
RESULTS_DIR = Path("spikes/results/template_comparison")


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
) -> tuple[dict[str, Any], str]:
    """Generate structured and free-form persona representations from history."""
    structured = build_profile_from_history(conversation_history, generator)
    freeform = build_persona_from_history(conversation_history, generator)
    return structured.to_dict(), freeform.markdown


def generate_system_prompts(
    structured_persona: dict[str, Any],
    freeform_persona: str,
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> dict[str, str]:
    """Generate LLM-crafted and template-based system prompts for each persona type."""
    structured_values = {
        name: field["value"]
        for name, field in structured_persona.items()
        if name != "_meta" and field.get("value") not in (None, "", [])
    }
    return {
        "static": static_system_prompt(),
        "misleading_static": misleading_system_prompt(),
        "structured_persona": personalized_system_prompt(
            structured_values,
            generator,
        ),
        "structured_persona_template": template_personalized_system_prompt(
            structured_values,
        ),
        "structured_persona_and_history": personalized_history_system_prompt(
            structured_values,
            conversation_history,
            generator,
        ),
        "structured_persona_and_history_template": template_personalized_history_system_prompt(
            structured_values,
            conversation_history,
        ),
        "freeform_persona": freeform_personalized_system_prompt(
            freeform_persona,
            generator,
        ),
        "freeform_persona_template": template_freeform_personalized_system_prompt(
            freeform_persona,
        ),
        "freeform_persona_and_history": freeform_personalized_history_system_prompt(
            freeform_persona,
            conversation_history,
            generator,
        ),
        "freeform_persona_and_history_template": template_freeform_personalized_history_system_prompt(
            freeform_persona,
            conversation_history,
        ),
    }


def create_answer_record(
    conversation: dict[str, Any],
    conversation_history: list[dict[str, Any]],
    system_prompts: dict[str, str],
    generator: Generator,
    *,
    judge: Generator | None = None,
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
    judge_user_profile: str | None = None,
) -> dict[str, Any]:
    """Generate answers and rank each turn with the LLM judge."""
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
        None,
        metric="none",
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
            "llm_judge_enabled": enable_llm_judge,
            "rubric_judge_enabled": use_rubric_judge and enable_llm_judge,
        },
        "turn_similarities": turn_similarities,
        "judge_rankings": judge_rankings,
    }


def run_example(
    input_path: Path,
    conversation_index: int,
    generator: Generator,
    *,
    judge: Generator | None = None,
    collection: str = "fiqa",
    persona: str | None = None,
    persona_file: Path | None = None,
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    str,
    dict[str, str],
    dict[str, Any],
]:
    """Generate personas, system prompts, and judge-based answer comparisons."""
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
    structured, freeform = generate_personas(history, generator)
    system_prompts = generate_system_prompts(
        structured,
        freeform,
        history,
        generator,
    )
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
        judge=judge,
        enable_llm_judge=enable_llm_judge,
        use_rubric_judge=use_rubric_judge,
        judge_user_profile=judge_user_profile,
    )
    return history, structured, freeform, system_prompts, answer_record


def _build_evaluation_turns(
    turn_similarities: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
    *,
    original_queries: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Merge per-turn judge data into a single readable structure."""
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
        if health:
            turn_out["judge_health"] = health

        turns.append(turn_out)

    return turns


def build_example_results(
    history: list[dict[str, Any]],
    structured_persona: dict[str, Any],
    freeform_persona: str,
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
    enable_llm_judge: bool,
    use_rubric_judge: bool = False,
    persona: str | None = None,
    persona_file: Path | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable record produced by a template-comparison run."""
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
        },
        "system_prompts": system_prompts,
        "evaluation": {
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


def write_results(output: dict[str, Any]) -> Path:
    """Write comparison results to a timestamped file and results.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = RESULTS_DIR / f"results_{timestamp}.json"

    for path in (output_path, RESULTS_DIR / "results.json"):
        with path.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, ensure_ascii=False)

    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare LLM-generated system prompts against fixed persona templates "
            "for one reference conversation."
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
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help=(
            "Enable chain-of-thought for reasoning models. "
            "The thinking block is stripped automatically; only the final answer is used."
        ),
    )
    add_judge_model_arguments(parser)
    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        default=not DEFAULT_ENABLE_LLM_JUDGE,
        help="Skip LLM-as-a-judge ranking.",
    )
    parser.add_argument(
        "--rubric-judge",
        action="store_true",
        default=False,
        help=(
            "Use the rubric-based LLM judge instead of the simple judge. "
            "Recommended for --collection biomedical and personalized (--persona) runs."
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

    judge_model, judge_base_url, judge_think = resolve_judge_settings(args)
    generator = build_generator(args.model, args.base_url, think=args.think)
    judge = build_generator(judge_model, judge_base_url, think=judge_think)
    history, structured, freeform, system_prompts, answer_record = run_example(
        input_path,
        args.conversation_index,
        generator,
        judge=judge,
        collection=args.collection,
        persona=args.persona,
        persona_file=args.persona_file,
        enable_llm_judge=not args.skip_llm_judge,
        use_rubric_judge=args.rubric_judge,
    )
    output = build_example_results(
        history,
        structured,
        freeform,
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
