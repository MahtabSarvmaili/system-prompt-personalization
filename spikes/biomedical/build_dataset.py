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
        --base-url http://0.0.0.0:8000 \\
        --validation-model Qwen/Qwen3.5-4B \\
        --validation-base-url http://0.0.0.0:8001
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
from collections import Counter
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
DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_VALIDATION_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_VALIDATION_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_BIOASQ_DIR = Path("spikes/biomedical/BioASQ")
DEFAULT_BACKUP_DIR = Path("spikes/biomedical/backups")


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


def _summary_path(output: Path) -> Path:
    return output.parent / f"{output.stem}.summary.json"


def _backup_existing_outputs(output: Path, backup_dir: Path) -> list[Path]:
    """Copy existing output and summary files to timestamped backups."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir.mkdir(parents=True, exist_ok=True)

    backed_up: list[Path] = []
    for source in (output, _summary_path(output)):
        if not source.is_file():
            continue
        destination = backup_dir / f"{source.stem}.{timestamp}{source.suffix}"
        shutil.copy2(source, destination)
        backed_up.append(destination)
        logger.info("Backed up %s -> %s", source, destination)
    return backed_up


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
        help=f"vLLM model for conversation generation (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help=(
            f"vLLM server base URL for conversation generation "
            f"(default: {DEFAULT_MODEL_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help=(
            "Enable chain-of-thought for Qwen3-style reasoning models during "
            "conversation generation. Also used for validation when "
            "--validation-think is not set."
        ),
    )
    parser.add_argument(
        "--validation-model",
        default=None,
        help=f"vLLM model for validation steps (default: {DEFAULT_VALIDATION_MODEL}).",
    )
    parser.add_argument(
        "--validation-base-url",
        default=None,
        help=(
            f"vLLM server base URL for validation steps "
            f"(default: {DEFAULT_VALIDATION_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--validation-think",
        action="store_true",
        default=None,
        help=(
            "Enable chain-of-thought for validation steps. "
            "Defaults to --think when not set."
        ),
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


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def _build_dataset_summary(
    *,
    conversations_written: int,
    intent_drift_flagged_count: int,
    coverage_flagged_count: int,
    followup_fallback_count: int,
    total_followup_slots: int,
    total_unanswered_followup_turns: int,
    persona_distribution: dict[str, int],
    abstract_context_count: int,
    snippet_context_count: int,
    grounding_confidence_values: list[float],
    answer_length_ratio_values: list[float],
    generation_model: str,
    validation_model: str,
    seed: int,
    output: Path,
) -> dict:
    """Assemble dataset-level summary metrics for logging and comparison across runs."""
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
    return {
        "output": str(output),
        "generation_model": generation_model,
        "validation_model": validation_model,
        "model": generation_model,
        "seed": seed,
        "conversations_written": conversations_written,
        "fallback_rate": _rate(followup_fallback_count, conversations_written),
        "unanswered_rate": _rate(total_unanswered_followup_turns, total_followup_slots),
        "intent_drift_rate": _rate(intent_drift_flagged_count, conversations_written),
        "coverage_flag_rate": _rate(coverage_flagged_count, conversations_written),
        "persona_distribution": persona_distribution,
        "counts": {
            "intent_drift_flagged": intent_drift_flagged_count,
            "coverage_flagged": coverage_flagged_count,
            "conversations_with_fallback_followups": followup_fallback_count,
            "unanswered_followup_turns": total_unanswered_followup_turns,
            "followup_turn_slots": total_followup_slots,
            "pubmed_abstract_contexts": abstract_context_count,
            "snippet_fallback_contexts": snippet_context_count,
        },
        "aggregate_metrics": {
            "mean_followup_grounding_confidence": dataset_mean_grounding,
            "mean_answer_length_vs_context_ratio": dataset_mean_answer_ratio,
        },
    }


def main() -> None:
    args = build_parser().parse_args()

    validation_model = args.validation_model or DEFAULT_VALIDATION_MODEL
    validation_base_url = args.validation_base_url or DEFAULT_VALIDATION_BASE_URL
    validation_think = (
        args.think if args.validation_think is None else args.validation_think
    )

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

    logger.info(
        "Building generation model: model=%s base_url=%s think=%s",
        args.model,
        args.base_url,
        args.think,
    )
    generator = build_generator(args.model, args.base_url, think=args.think)

    logger.info(
        "Building validation model: model=%s base_url=%s think=%s",
        validation_model,
        validation_base_url,
        validation_think,
    )
    validator = build_generator(
        validation_model,
        validation_base_url,
        think=validation_think,
    )

    persona_rng = random.Random(args.seed + 1)
    abstract_cache: dict[str, dict[str, str]] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    backed_up = _backup_existing_outputs(args.output, DEFAULT_BACKUP_DIR)
    if not backed_up:
        logger.info(
            "No existing output files to back up at %s or %s.",
            args.output,
            _summary_path(args.output),
        )

    intent_drift_flagged_count = 0
    coverage_flagged_count = 0
    followup_unanswered_count = 0
    followup_fallback_count = 0
    abstract_context_count = 0
    snippet_context_count = 0
    grounding_confidence_values: list[float] = []
    answer_length_ratio_values: list[float] = []
    total_followup_slots = 0
    total_unanswered_followup_turns = 0
    persona_distribution: Counter[str] = Counter()
    with args.output.open("w", encoding="utf-8") as out_fh:
        for i, record in enumerate(records, start=1):
            persona, persona_validation = generate_persona(
                persona_rng,
                question=record.body,
                validator=validator,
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
                    validator=validator,
                    abstract_cache=abstract_cache,
                )
            except Exception:
                logger.error("Failed to generate conversation %d; skipping.", i, exc_info=True)
                continue

            conversation["metadata"]["persona_validation"] = persona_validation

            persona_meta = conversation["metadata"].get("persona", {})
            persona_key = (
                f"{persona_meta.get('role', 'unknown')}|"
                f"{persona_meta.get('medical_literacy', 'unknown')}"
            )
            persona_distribution[persona_key] += 1

            total_followup_slots += conversation["metadata"].get("followup_effective_n", 0)
            unanswered_meta = conversation["metadata"].get("followup_unanswered_flag", {})
            total_unanswered_followup_turns += unanswered_meta.get("flagged_count", 0)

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
    summary = _build_dataset_summary(
        conversations_written=written,
        intent_drift_flagged_count=intent_drift_flagged_count,
        coverage_flagged_count=coverage_flagged_count,
        followup_fallback_count=followup_fallback_count,
        total_followup_slots=total_followup_slots,
        total_unanswered_followup_turns=total_unanswered_followup_turns,
        persona_distribution=dict(sorted(persona_distribution.items())),
        abstract_context_count=abstract_context_count,
        snippet_context_count=snippet_context_count,
        grounding_confidence_values=grounding_confidence_values,
        answer_length_ratio_values=answer_length_ratio_values,
        generation_model=args.model,
        validation_model=validation_model,
        seed=args.seed,
        output=args.output,
    )
    summary_path = _summary_path(args.output)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Done. Wrote %d conversations to %s\n"
        "  summary metrics written to %s\n"
        "  context sources:\n"
        "    PubMed abstracts:      %d\n"
        "    snippet fallback:      %d\n"
        "  quality flags:\n"
        "    intent drift:          %d\n"
        "    exact answers not covered: %d\n"
        "    follow-up unanswered:  %d\n"
        "    fallback follow-ups:   %d\n"
        "  summary rates:\n"
        "    fallback_rate:         %s\n"
        "    unanswered_rate:       %s\n"
        "    intent_drift_rate:     %s\n"
        "    coverage_flag_rate:    %s\n"
        "  persona_distribution:\n%s"
        "  aggregate metrics:\n"
        "    mean grounding confidence: %s\n"
        "    mean answer/context ratio: %s",
        written,
        args.output,
        summary_path,
        abstract_context_count,
        snippet_context_count,
        intent_drift_flagged_count,
        coverage_flagged_count,
        followup_unanswered_count,
        followup_fallback_count,
        summary["fallback_rate"],
        summary["unanswered_rate"],
        summary["intent_drift_rate"],
        summary["coverage_flag_rate"],
        "".join(
            f"    {key}: {count}\n"
            for key, count in summary["persona_distribution"].items()
        ) or "    (none)\n",
        summary["aggregate_metrics"]["mean_followup_grounding_confidence"],
        summary["aggregate_metrics"]["mean_answer_length_vs_context_ratio"],
    )


if __name__ == "__main__":
    main()
