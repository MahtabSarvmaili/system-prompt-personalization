"""CLI entrypoint for building the BioASQ medical PoC dataset.

Samples N records from local BioASQ golden JSON files, pairs each with a
randomly generated medical persona, generates a 4-turn conversation, and
writes the results to a JSONL file immediately consumable by the step1
evaluation pipeline.

Examples:

    PYTHONPATH=src:. python spikes/biomedical/build_dataset.py

    PYTHONPATH=src:. python spikes/biomedical/build_dataset.py \\
        --num-conversations 20 \\
        --seed 123 \\
        --output spikes/biomedical/biomedical-reference.jsonl \\
        --model Qwen/Qwen3.5-4B \\
        --base-url http://0.0.0.0:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path

_src_path = str(Path(__file__).resolve().parents[2] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

try:
    from spikes.biomedical.dataset import load_bioasq_sample
    from spikes.biomedical.generate import build_conversation
    from spikes.biomedical.persona import generate_persona
except ModuleNotFoundError:
    from dataset import load_bioasq_sample
    from generate import build_conversation
    from persona import generate_persona

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_LOG_DIR = Path("spikes/biomedical/logs")

logger = logging.getLogger(__name__)

DEFAULT_NUM_CONVERSATIONS = 15
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("spikes/biomedical/biomedical-reference.jsonl")
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_BIOASQ_DIR = Path("spikes/biomedical/BioASQ")


def _configure_logging(log_dir: Path) -> Path:
    """Send logs to stdout and a timestamped file under *log_dir*."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"build_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    formatter = logging.Formatter(LOG_FORMAT)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return log_path


def build_generator(model: str, base_url: str, *, think: bool = False):
    """Construct a vLLM generator (reuses the factory from the main spike)."""
    from generation.vllm_generator import VllmGenerator
    return VllmGenerator(model, base_url=base_url, think=think)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic BioASQ medical multi-turn PoC dataset.",
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=DEFAULT_NUM_CONVERSATIONS,
        help=f"Number of conversations to generate (default: {DEFAULT_NUM_CONVERSATIONS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for BioASQ sampling and persona generation (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSONL path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"vLLM model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help=f"vLLM server base URL (default: {DEFAULT_MODEL_BASE_URL}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable chain-of-thought for Qwen3-style reasoning models.",
    )
    parser.add_argument(
        "--bioasq-dir",
        type=Path,
        default=DEFAULT_BIOASQ_DIR,
        help=f"Directory of BioASQ golden JSON files (default: {DEFAULT_BIOASQ_DIR}).",
    )
    parser.add_argument(
        "--all-question-types",
        action="store_true",
        default=False,
        help="Include all BioASQ question types (default: factoid and list only).",
    )
    return parser


def _serialise(conversation: dict) -> dict:
    """Return a JSON-serialisable copy of the conversation record."""
    return dict(conversation)


def main() -> None:
    args = build_parser().parse_args()

    log_path = _configure_logging(DEFAULT_LOG_DIR)
    logger.info("Logging to %s", log_path)

    logger.info(
        "Loading %d BioASQ records (seed=%d, dir=%s, all_types=%s)...",
        args.num_conversations,
        args.seed,
        args.bioasq_dir,
        args.all_question_types,
    )
    sample_kwargs: dict = {"seed": args.seed, "data_dir": args.bioasq_dir}
    if args.all_question_types:
        sample_kwargs["allowed_types"] = None
    records = load_bioasq_sample(args.num_conversations, **sample_kwargs)
    logger.info("Loaded %d records.", len(records))

    logger.info("Building generator: model=%s base_url=%s think=%s", args.model, args.base_url, args.think)
    generator = build_generator(args.model, args.base_url, think=args.think)

    persona_rng = random.Random(args.seed + 1)
    abstract_cache: dict[str, dict[str, str]] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)

    intent_drift_flagged_count = 0
    coverage_flagged_count = 0
    followup_unanswered_count = 0
    followup_fallback_count = 0
    abstract_context_count = 0
    snippet_context_count = 0
    grounding_confidence_values: list[float] = []
    answer_length_ratio_values: list[float] = []
    with args.output.open("w", encoding="utf-8") as out_fh:
        for i, record in enumerate(records, start=1):
            persona, persona_validation = generate_persona(
                persona_rng,
                question=record.body,
                generator=generator,
            )
            logger.info(
                "[%d/%d] bioasq_id=%s type=%s persona=%s attempts=%s",
                i,
                len(records),
                record.bioasq_id,
                record.question_type,
                persona.slug,
                persona_validation["attempts"],
            )
            try:
                conversation = build_conversation(
                    record,
                    persona,
                    generator,
                    abstract_cache=abstract_cache,
                )
            except Exception:
                logger.error("Failed to generate conversation %d; skipping.", i, exc_info=True)
                continue

            conversation["metadata"]["persona_validation"] = persona_validation

            context_source = conversation["metadata"].get("context_source", "unknown")
            if context_source == "pubmed_abstracts":
                abstract_context_count += 1
            elif context_source == "snippets":
                snippet_context_count += 1

            if persona_validation.get("final_issues") or persona_validation.get("question_fit_flagged"):
                logger.warning(
                    "Persona validation residual issues for conversation %d (%s): "
                    "final_issues=%s question_fit=%s",
                    i,
                    record.bioasq_id,
                    persona_validation.get("final_issues"),
                    persona_validation.get("question_fit_reason"),
                )

            if conversation["metadata"]["intent_drift_flag"]["flagged"]:
                intent_drift_flagged_count += 1
                logger.warning(
                    "Intent drift flagged for conversation %d (%s): %s",
                    i,
                    record.bioasq_id,
                    conversation["metadata"]["intent_drift_flag"]["reason"],
                )

            if conversation["metadata"]["exact_answer_coverage_flag"]["flagged"]:
                coverage_flagged_count += 1
                logger.warning(
                    "Exact answer coverage flagged for conversation %d (%s): %s",
                    i,
                    record.bioasq_id,
                    conversation["metadata"]["exact_answer_coverage_flag"]["reason"],
                )

            if conversation["metadata"]["followup_unanswered_flag"]["flagged"]:
                followup_unanswered_count += 1
                flagged_turns = [
                    turn["turn_id"]
                    for turn in conversation["metadata"]["followup_unanswered_flag"]["turns"]
                    if turn["flagged"]
                ]
                logger.warning(
                    "Unanswered follow-up(s) flagged for conversation %d (%s): turns %s",
                    i,
                    record.bioasq_id,
                    flagged_turns,
                )

            fallback_meta = conversation["metadata"].get("followup_fallback_flag", {})
            if fallback_meta.get("count", 0):
                followup_fallback_count += 1
                logger.warning(
                    "Fallback follow-up question(s) used for conversation %d (%s): "
                    "count=%s turns %s",
                    i,
                    record.bioasq_id,
                    fallback_meta.get("count"),
                    fallback_meta.get("turn_ids"),
                )

            grounding_meta = conversation["metadata"].get("followup_grounding_confidence", {})
            mean_grounding = grounding_meta.get("mean_confidence")
            if mean_grounding is not None:
                grounding_confidence_values.append(mean_grounding)

            ratio_meta = conversation["metadata"].get("answer_length_vs_context_ratio", {})
            mean_ratio = ratio_meta.get("mean_ratio")
            if mean_ratio is not None:
                answer_length_ratio_values.append(mean_ratio)

            out_fh.write(json.dumps(_serialise(conversation), ensure_ascii=False) + "\n")

    written = sum(1 for _ in args.output.open(encoding="utf-8"))
    dataset_mean_grounding = (
        round(sum(grounding_confidence_values) / len(grounding_confidence_values), 4)
        if grounding_confidence_values
        else None
    )
    dataset_mean_answer_ratio = (
        round(sum(answer_length_ratio_values) / len(answer_length_ratio_values), 4)
        if answer_length_ratio_values
        else None
    )
    logger.info(
        "Done. Wrote %d conversations to %s\n"
        "  context sources:\n"
        "    PubMed abstracts:      %d\n"
        "    snippet fallback:      %d\n"
        "  quality flags:\n"
        "    intent drift:          %d\n"
        "    exact answers not covered: %d\n"
        "    follow-up unanswered:  %d\n"
        "    fallback follow-ups:   %d\n"
        "  aggregate metrics:\n"
        "    mean grounding confidence: %s\n"
        "    mean answer/context ratio: %s",
        written,
        args.output,
        abstract_context_count,
        snippet_context_count,
        intent_drift_flagged_count,
        coverage_flagged_count,
        followup_unanswered_count,
        followup_fallback_count,
        dataset_mean_grounding,
        dataset_mean_answer_ratio,
    )


if __name__ == "__main__":
    main()
