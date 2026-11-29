"""CLI entrypoint for building the biomedical medical PoC dataset.

Samples N records from a local dataset (BioASQ or MASH-QA), pairs each with a
randomly generated medical persona, generates a multi-turn conversation, and
writes the results to a JSONL file immediately consumable by the step1
evaluation pipeline.

Pass ``--min-turns`` to require a minimum number of dialogue turns (user–agent
pairs). Records whose context cannot support that many turns are skipped before
generation; the sampler continues through the shuffled pool until N conversations
are written or the pool is exhausted.

Dataset selection
-----------------
Use ``--dataset bioasq`` (default) to sample from BioASQ golden JSON files or
``--dataset mashqa`` to sample from the MASH-QA WebMD dataset. The source
directory for each dataset can be overridden with ``--bioasq-dir`` or
``--mashqa-dir``. Flags specific to one dataset (``--all-question-types`` for
BioASQ) are silently ignored when the other dataset is selected.

Checkpoint / resume
-------------------
Progress is checkpointed to ``<output>.checkpoint.json`` after every record.
If the script is interrupted, re-running it with the same configuration resumes
from where it left off: already-written conversations are kept (the output file
is appended to, not rebuilt) and the persona RNG state is restored so the
remaining records are generated exactly as they would have been in one pass.
Resuming only happens when the saved configuration fingerprint (seed, record
count, dataset, source dir, type filter, models, base URLs, and think flags)
matches the current run; otherwise a fresh run starts and existing outputs are
backed up.  Pass ``--no-resume`` to force regeneration from the beginning. The
checkpoint is deleted once a run finishes cleanly. The fingerprint includes
``--min-turns``, so changing that value starts a fresh run.

Pass ``--append`` to add new conversations to an existing output file instead of
replacing it. Existing records are preserved, included in summary metrics, and
not backed up. Source IDs already present in the output are excluded from the
sampling pool so each ``conversation_id`` appears at most once. Interrupted
append runs resume the same way as normal runs when the configuration matches.
A warning is emitted when fewer new conversations are written than requested.

Examples:

    uv run python scripts/build_dataset.py

    uv run python scripts/build_dataset.py \\
        --num-conversations 20 \\
        --seed 123 \\
        --output data/biomedical/biomedical-reference.jsonl \\
        --model Qwen/Qwen3.5-4B \\
        --base-url http://0.0.0.0:8000 \\
        --validation-model Qwen/Qwen3.5-4B \\
        --validation-base-url http://0.0.0.0:8001

    # Use MASH-QA as the source dataset:
    uv run python scripts/build_dataset.py \\
        --dataset mashqa \\
        --num-conversations 15

    # Require at least 5 dialogue turns (skip thin-context records):
    uv run python scripts/build_dataset.py \\
        --min-turns 5 \\
        --num-conversations 20

    # Append a new batch to an existing dataset instead of replacing it:
    uv run python scripts/build_dataset.py \\
        --append \\
        --num-conversations 10 \\
        --seed 99

    # Regenerate conversations that have any quality flag set to true:
    uv run python scripts/build_dataset.py \\
        --regenerate-flagged

    # Regenerate flagged conversations AND those with fallback follow-ups:
    uv run python scripts/build_dataset.py \\
        --regenerate-flagged \\
        --regenerate-fallback

    # Regenerate only conversations with fallback follow-ups (no other flags required):
    uv run python scripts/build_dataset.py \\
        --regenerate-fallback

    # Delete flagged conversations (keeps followup_fallback_flag-only rows):
    uv run python scripts/build_dataset.py \\
        --cleanup-flagged

Regeneration mode
-----------------
Pass ``--regenerate-flagged`` to regenerate conversations that have any quality
flag set to ``true`` (``intent_drift_flag``, ``exact_answer_coverage_flag``,
``duplicate_user_query_flag``, or ``followup_unanswered_flag``).  Pass
``--regenerate-fallback`` to also (or exclusively) regenerate conversations
where ``followup_fallback_flag.count > 0``.  Both flags may be used together
(their targets are unioned).

In regeneration mode the dataset type is inferred automatically from each
``conversation_id`` prefix (``bioasq-`` or ``mash-qa-``), so the file may
contain a mix of BioASQ and MASH-QA conversations and both are handled in a
single run.  ``--dataset``, ``--num-conversations``, ``--min-turns``, and
``--all-question-types`` are silently ignored.  ``--bioasq-dir`` and
``--mashqa-dir`` are still used to locate source records.

Progress is checkpointed to ``<output>.regen_checkpoint.json`` after every
successful regeneration so that an interrupted run resumes from where it left
off.  Pass ``--no-resume`` to force a fresh regeneration pass.  The output
file is backed up before the first write, and each individual write is atomic
(temp file + ``os.replace``).  If a source record cannot be found the original
conversation is kept and a warning is emitted.  Regeneration mode is mutually
exclusive with ``--append``.

Cleanup mode
------------
Pass ``--cleanup-flagged`` to delete conversations that have any quality flag
set to ``true`` (same criteria as ``--regenerate-flagged``). Conversations that
only have ``followup_fallback_flag.count > 0`` are kept. The output and summary
files are backed up before deletion, the remaining conversations are rewritten
atomically, and the summary is rebuilt. Cleanup mode is mutually exclusive with
``--append``, ``--regenerate-flagged``, and ``--regenerate-fallback``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any
from datetime import datetime
from pathlib import Path

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

try:
    from biomedical.dataset import (
        DEFAULT_BIOASQ_DIR,
        DEFAULT_MASHQA_DIR,
        load_bioasq_record_by_id,
        load_bioasq_sample,
        load_mashqa_record_by_id,
        load_mashqa_sample,
    )
    from biomedical.generate import (
        build_conversation,
        build_conversation_mashqa,
        mashqa_conversation_quality_ok,
        preview_dialogue_turn_count,
    )
    from biomedical.persona import generate_persona
except ModuleNotFoundError:
    from dataset import (  # type: ignore[no-redef]
        DEFAULT_BIOASQ_DIR,
        DEFAULT_MASHQA_DIR,
        load_bioasq_record_by_id,
        load_bioasq_sample,
        load_mashqa_record_by_id,
        load_mashqa_sample,
    )
    from generate import (  # type: ignore[no-redef]
        build_conversation,
        build_conversation_mashqa,
        mashqa_conversation_quality_ok,
        preview_dialogue_turn_count,
    )
    from persona import generate_persona  # type: ignore[no-redef]

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_LOG_DIR = Path("data/biomedical/logs")

logger = logging.getLogger(__name__)

DEFAULT_NUM_CONVERSATIONS = 15
DEFAULT_MIN_TURNS = 1
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("data/biomedical/biomedical-reference.jsonl")
DEFAULT_MODEL = "NousResearch/Hermes-4-14B"
DEFAULT_MODEL_BASE_URL = "http://0.0.0.0:8080"
DEFAULT_VALIDATION_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_VALIDATION_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_BACKUP_DIR = Path("data/biomedical/backups")
_CONVERSATION_ID_PREFIX = "bioasq-"
_MASHQA_CONVERSATION_ID_PREFIX = "mash-qa-"
_MASHQA_CONVERSATION_MAX_ATTEMPTS = 3

# Bumped whenever the checkpoint payload schema changes in a way that makes
# older checkpoints unsafe to resume from.
CHECKPOINT_VERSION = 1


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


def _checkpoint_path(output: Path) -> Path:
    return output.parent / f"{output.stem}.checkpoint.json"


def _temperature_settings(args: argparse.Namespace) -> dict[str, float]:
    # Omitted values preserve the identity of older server-default checkpoints.
    return {key: getattr(args, key) for key in ("temperature", "validation_temperature")
            if getattr(args, key) is not None}


def _run_fingerprint(
    args: argparse.Namespace,
    validation_model: str,
    validation_base_url: str,
    validation_think: bool,
) -> dict:
    """Return the config identity that two runs must share to resume each other.

    Any field that changes which records are selected (seed, count, min turns,
    dataset, source dir, type filter) or how conversations are generated
    (models, base URLs, think flags) is included. If any of these differ,
    resuming would splice together inconsistent data, so a mismatch forces a
    fresh run.
    """
    fp: dict = {
        "seed": args.seed,
        "num_conversations": args.num_conversations,
        "min_turns": int(args.min_turns),
        "dataset": args.dataset,
        "model": args.model,
        "base_url": args.base_url,
        "validation_model": validation_model,
        "validation_base_url": validation_base_url,
        **_temperature_settings(args),
        "think": bool(args.think),
        "validation_think": bool(validation_think),
        "append": bool(args.append),
    }
    if args.dataset == "bioasq":
        fp["bioasq_dir"] = str(args.bioasq_dir)
        fp["all_question_types"] = bool(args.all_question_types)
    else:
        fp["mashqa_dir"] = str(args.mashqa_dir)
    return fp


def _encode_rng_state(state: tuple) -> list:
    """Convert a ``random.Random.getstate()`` tuple into JSON-serialisable form."""
    version, internal, gauss_next = state
    return [version, list(internal), gauss_next]


def _decode_rng_state(encoded: object) -> tuple | None:
    """Rebuild a ``random.Random`` state tuple from its JSON form, or None if invalid."""
    try:
        version, internal, gauss_next = encoded  # type: ignore[misc]
        return (version, tuple(internal), gauss_next)
    except (TypeError, ValueError):
        return None


def _save_checkpoint(
    path: Path,
    fingerprint: dict,
    *,
    processed_records: int,
    written_count: int,
    rng_state: tuple,
    file_offset: int = 0,
) -> None:
    """Atomically persist resume state (temp file + os.replace) so a crash mid-write
    can never leave a half-written checkpoint."""
    payload = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": fingerprint,
        "processed_records": processed_records,
        "written_count": written_count,
        "file_offset": file_offset,
        "rng_state": _encode_rng_state(rng_state),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_resume_state(
    checkpoint_path: Path,
    output: Path,
    fingerprint: dict,
) -> dict | None:
    """Return validated resume state, or None to start a fresh run.

    Returns None (with a warning) whenever the checkpoint is missing, unreadable,
    from an incompatible version, generated with a different configuration, or the
    output file it refers to is gone.
    """
    if not checkpoint_path.is_file():
        return None

    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning(
            "Checkpoint at %s is unreadable; starting a fresh run.", checkpoint_path
        )
        return None

    if data.get("version") != CHECKPOINT_VERSION:
        logger.warning(
            "Checkpoint version mismatch at %s (found %s, expected %s); starting fresh.",
            checkpoint_path,
            data.get("version"),
            CHECKPOINT_VERSION,
        )
        return None

    if data.get("fingerprint") != fingerprint:
        logger.warning(
            "Checkpoint configuration at %s does not match the current run; "
            "starting a fresh run. Re-run with matching arguments to resume, or "
            "delete the checkpoint to silence this warning.",
            checkpoint_path,
        )
        return None

    if not output.is_file():
        logger.warning(
            "Checkpoint found at %s but output file %s is missing; starting fresh.",
            checkpoint_path,
            output,
        )
        return None

    rng_state = _decode_rng_state(data.get("rng_state"))
    if rng_state is None:
        logger.warning(
            "Checkpoint at %s has an invalid RNG state; starting fresh.",
            checkpoint_path,
        )
        return None

    return {
        "processed_records": int(data.get("processed_records", 0)),
        "written_count": int(data.get("written_count", 0)),
        "file_offset": int(data.get("file_offset", 0)),
        "rng_state": rng_state,
    }


def _extract_source_ids(conversations: list[dict], *, dataset: str) -> set[str]:
    """Collect source IDs from conversations already stored in the output file.

    Uses ``conversation_id`` (``bioasq-<id>`` or ``mash-qa-<id>``) when
    present, falling back to ``metadata.source.bioasq_id`` /
    ``metadata.source.mashqa_id``. Duplicate IDs in the file are collapsed.
    """
    prefix = (
        _CONVERSATION_ID_PREFIX if dataset == "bioasq" else _MASHQA_CONVERSATION_ID_PREFIX
    )
    source_id_field = "bioasq_id" if dataset == "bioasq" else "mashqa_id"

    ids: set[str] = set()
    for conversation in conversations:
        source_id = ""
        conv_id = conversation.get("conversation_id")
        if isinstance(conv_id, str) and conv_id.startswith(prefix):
            source_id = conv_id[len(prefix):].strip()
        if not source_id:
            metadata = conversation.get("metadata", {})
            if isinstance(metadata, dict):
                source = metadata.get("source", {})
                if isinstance(source, dict):
                    source_id = str(source.get(source_id_field, "")).strip()
        if source_id:
            ids.add(source_id)
    return ids


def _load_jsonl_conversations(output: Path) -> list[dict]:
    """Read every valid JSON object from *output*, stopping at the first bad line."""
    conversations: list[dict] = []
    with output.open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                conversations.append(json.loads(stripped))
            except json.JSONDecodeError:
                break
    return conversations


def _truncate_output_to(output: Path, written_count: int) -> list[dict]:
    """Keep the first *written_count* valid JSONL records and rewrite the file.

    Any extra or partially-written trailing lines (from a crash between writing a
    conversation and saving the checkpoint) are discarded so appended records can
    never duplicate or corrupt existing ones. Returns the retained conversations.
    """
    conversations: list[dict] = []
    kept_lines: list[str] = []
    with output.open(encoding="utf-8") as fh:
        for line in fh:
            if len(kept_lines) >= written_count:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                conversation = json.loads(stripped)
            except json.JSONDecodeError:
                break
            conversations.append(conversation)
            kept_lines.append(stripped + "\n")

    with output.open("w", encoding="utf-8") as fh:
        fh.writelines(kept_lines)
        fh.flush()
        os.fsync(fh.fileno())

    return conversations


def build_generator(model: str, base_url: str, *, think: bool = False, temperature: float | None = None):
    """Construct a vLLM generator (reuses the factory from the main spike)."""
    from generation.vllm_generator import VllmGenerator
    return VllmGenerator(model, base_url=base_url, think=think, temperature=temperature)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a synthetic biomedical multi-turn PoC dataset from BioASQ or MASH-QA."
        ),
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=DEFAULT_NUM_CONVERSATIONS,
        help=f"Number of conversations to generate (default: {DEFAULT_NUM_CONVERSATIONS}).",
    )
    parser.add_argument(
        "--min-turns",
        type=int,
        default=DEFAULT_MIN_TURNS,
        help=(
            "Minimum dialogue turns (user–agent pairs) required for a "
            f"conversation to be kept (default: {DEFAULT_MIN_TURNS}). "
            "Records whose context cannot support this many turns are skipped "
            "before generation; sampling continues until --num-conversations "
            "are written or the pool is exhausted. Ignored in regeneration "
            "and cleanup modes."
        ),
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
    parser.add_argument("--temperature", type=float, help="Synthesis temperature (paper: 0.6; default: server setting).")
    parser.add_argument("--validation-temperature", type=float, help="Validator temperature (paper: 0.7; default: server setting).")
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
        "--dataset",
        choices=["bioasq", "mashqa"],
        default="bioasq",
        help="Source dataset to use for conversation generation (default: bioasq).",
    )
    parser.add_argument(
        "--bioasq-dir",
        type=Path,
        default=DEFAULT_BIOASQ_DIR,
        help=(
            f"Directory of BioASQ golden JSON files (default: {DEFAULT_BIOASQ_DIR}). "
            "Only used when --dataset bioasq."
        ),
    )
    parser.add_argument(
        "--mashqa-dir",
        type=Path,
        default=DEFAULT_MASHQA_DIR,
        help=(
            f"Directory of MASH-QA JSON files (default: {DEFAULT_MASHQA_DIR}). "
            "Only used when --dataset mashqa."
        ),
    )
    parser.add_argument(
        "--all-question-types",
        action="store_true",
        default=False,
        help=(
            "Include all BioASQ question types (default: factoid and list only). "
            "Only used when --dataset bioasq."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help=(
            "Ignore any existing checkpoint and regenerate from the beginning. "
            "By default an interrupted run with a matching configuration resumes "
            "from where it left off."
        ),
    )
    parser.add_argument(
        "--append",
        action="store_true",
        default=False,
        help=(
            "Append new conversations to an existing output file instead of "
            "replacing it. BioASQ IDs already in the output are excluded from "
            "sampling so conversation IDs stay unique. Existing records are kept "
            "and included in the summary metrics. Does not create a backup of the "
            "output file."
        ),
    )
    parser.add_argument(
        "--regenerate-flagged",
        action="store_true",
        default=False,
        help=(
            "Regenerate conversations in the output file that have any quality "
            "flag set to true (intent_drift_flag, exact_answer_coverage_flag, "
            "duplicate_user_query_flag, or followup_unanswered_flag). Each "
            "matched conversation is regenerated in-place with a fresh persona. "
            "The dataset type (BioASQ or MASH-QA) is inferred automatically from "
            "each conversation_id. Mutually exclusive with --append."
        ),
    )
    parser.add_argument(
        "--regenerate-fallback",
        action="store_true",
        default=False,
        help=(
            "Regenerate conversations in the output file that have "
            "followup_fallback_flag.count > 0. Can be used standalone or "
            "combined with --regenerate-flagged (union of both sets). "
            "Mutually exclusive with --append."
        ),
    )
    parser.add_argument(
        "--cleanup-flagged",
        action="store_true",
        default=False,
        help=(
            "Delete conversations in the output file that have any quality "
            "flag set to true (intent_drift_flag, exact_answer_coverage_flag, "
            "duplicate_user_query_flag, or followup_unanswered_flag). "
            "Conversations that only have followup_fallback_flag.count > 0 "
            "are kept. Creates a timestamped backup before rewriting the "
            "output. Mutually exclusive with --append, --regenerate-flagged, "
            "and --regenerate-fallback."
        ),
    )
    return parser


def _serialise(conversation: dict) -> dict:
    """Return a JSON-serialisable copy of the conversation record."""
    return dict(conversation)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


@dataclass
class RunMetrics:
    """Running dataset-level counters accumulated across all written conversations.

    Every field is derived purely from a conversation's ``metadata``, which lets
    us rebuild the exact same totals on resume by replaying already-written
    records through :func:`accumulate` — no counter state needs to be persisted
    in the checkpoint itself.
    """

    intent_drift_flagged_count: int = 0
    coverage_flagged_count: int = 0
    duplicate_user_query_flagged_count: int = 0
    followup_unanswered_count: int = 0
    followup_fallback_count: int = 0
    abstract_context_count: int = 0
    snippet_context_count: int = 0
    webmd_article_context_count: int = 0
    total_followup_slots: int = 0
    total_unanswered_followup_turns: int = 0
    grounding_confidence_values: list[float] = field(default_factory=list)
    answer_length_ratio_values: list[float] = field(default_factory=list)
    persona_distribution: Counter = field(default_factory=Counter)

    def accumulate(
        self,
        conversation: dict,
        *,
        index: int,
        total: int,
        log_warnings: bool,
    ) -> None:
        """Fold one conversation's metadata into the running totals.

        When *log_warnings* is True, per-conversation quality warnings are logged
        (used for freshly generated records). Replayed records from a resumed run
        pass False to avoid re-emitting warnings for work done in a prior run.
        """
        metadata = conversation.get("metadata", {})
        # Derive a display ID from the conversation_id (works for both datasets).
        conv_id = conversation.get("conversation_id", "unknown")

        persona_meta = metadata.get("persona", {})
        persona_key = (
            f"{persona_meta.get('role', 'unknown')}|"
            f"{persona_meta.get('medical_literacy', 'unknown')}"
        )
        self.persona_distribution[persona_key] += 1

        self.total_followup_slots += metadata.get("followup_effective_n", 0)
        unanswered_meta = metadata.get("followup_unanswered_flag", {})
        self.total_unanswered_followup_turns += unanswered_meta.get("flagged_count", 0)

        context_source = metadata.get("context_source", "unknown")
        if context_source == "pubmed_abstracts":
            self.abstract_context_count += 1
        elif context_source == "snippets":
            self.snippet_context_count += 1
        elif context_source == "webmd_article":
            self.webmd_article_context_count += 1

        persona_validation = metadata.get("persona_validation", {})
        if log_warnings and (
            persona_validation.get("final_issues")
            or persona_validation.get("question_fit_flagged")
        ):
            logger.warning(
                "Persona validation residual issues for conversation %d (%s): "
                "final_issues=%s question_fit=%s",
                index,
                conv_id,
                persona_validation.get("final_issues"),
                persona_validation.get("question_fit_reason"),
            )

        if metadata.get("intent_drift_flag", {}).get("flagged"):
            self.intent_drift_flagged_count += 1
            if log_warnings:
                logger.warning(
                    "Intent drift flagged for conversation %d (%s): %s",
                    index,
                    conv_id,
                    metadata["intent_drift_flag"].get("reason"),
                )

        if metadata.get("exact_answer_coverage_flag", {}).get("flagged"):
            self.coverage_flagged_count += 1
            if log_warnings:
                logger.warning(
                    "Exact answer coverage flagged for conversation %d (%s): %s",
                    index,
                    conv_id,
                    metadata["exact_answer_coverage_flag"].get("reason"),
                )

        if metadata.get("duplicate_user_query_flag", {}).get("flagged"):
            self.duplicate_user_query_flagged_count += 1
            if log_warnings:
                logger.warning(
                    "Duplicate user queries flagged for conversation %d (%s): %s",
                    index,
                    conv_id,
                    metadata["duplicate_user_query_flag"].get("pairs")
                    or metadata["duplicate_user_query_flag"].get("reason"),
                )

        if unanswered_meta.get("flagged"):
            self.followup_unanswered_count += 1
            if log_warnings:
                flagged_turns = [
                    turn["turn_id"]
                    for turn in unanswered_meta.get("turns", [])
                    if turn.get("flagged")
                ]
                logger.warning(
                    "Unanswered follow-up(s) flagged for conversation %d (%s): turns %s",
                    index,
                    conv_id,
                    flagged_turns,
                )

        fallback_meta = metadata.get("followup_fallback_flag", {})
        if fallback_meta.get("count", 0):
            self.followup_fallback_count += 1
            if log_warnings:
                logger.warning(
                    "Fallback follow-up question(s) used for conversation %d (%s): "
                    "count=%s turns %s",
                    index,
                    conv_id,
                    fallback_meta.get("count"),
                    fallback_meta.get("turn_ids"),
                )

        mean_grounding = metadata.get("followup_grounding_confidence", {}).get(
            "mean_confidence"
        )
        if mean_grounding is not None:
            self.grounding_confidence_values.append(mean_grounding)

        mean_ratio = metadata.get("answer_length_vs_context_ratio", {}).get("mean_ratio")
        if mean_ratio is not None:
            self.answer_length_ratio_values.append(mean_ratio)


def _build_dataset_summary(
    metrics: RunMetrics,
    *,
    conversations_written: int,
    generation_model: str,
    validation_model: str,
    seed: int,
    output: Path,
) -> dict:
    """Assemble dataset-level summary metrics for logging and comparison across runs."""
    grounding_values = metrics.grounding_confidence_values
    answer_ratio_values = metrics.answer_length_ratio_values
    dataset_mean_grounding = (
        round(sum(grounding_values) / len(grounding_values), 4)
        if grounding_values
        else None
    )
    dataset_mean_answer_ratio = (
        round(sum(answer_ratio_values) / len(answer_ratio_values), 4)
        if answer_ratio_values
        else None
    )
    return {
        "output": str(output),
        "generation_model": generation_model,
        "validation_model": validation_model,
        "model": generation_model,
        "seed": seed,
        "conversations_written": conversations_written,
        "fallback_rate": _rate(metrics.followup_fallback_count, conversations_written),
        "unanswered_rate": _rate(
            metrics.total_unanswered_followup_turns, metrics.total_followup_slots
        ),
        "intent_drift_rate": _rate(metrics.intent_drift_flagged_count, conversations_written),
        "coverage_flag_rate": _rate(metrics.coverage_flagged_count, conversations_written),
        "duplicate_user_query_rate": _rate(
            metrics.duplicate_user_query_flagged_count, conversations_written
        ),
        "persona_distribution": dict(sorted(metrics.persona_distribution.items())),
        "counts": {
            "intent_drift_flagged": metrics.intent_drift_flagged_count,
            "coverage_flagged": metrics.coverage_flagged_count,
            "duplicate_user_query_flagged": metrics.duplicate_user_query_flagged_count,
            "conversations_with_fallback_followups": metrics.followup_fallback_count,
            "unanswered_followup_turns": metrics.total_unanswered_followup_turns,
            "followup_turn_slots": metrics.total_followup_slots,
            "pubmed_abstract_contexts": metrics.abstract_context_count,
            "snippet_fallback_contexts": metrics.snippet_context_count,
            "webmd_article_contexts": metrics.webmd_article_context_count,
        },
        "aggregate_metrics": {
            "mean_followup_grounding_confidence": dataset_mean_grounding,
            "mean_answer_length_vs_context_ratio": dataset_mean_answer_ratio,
        },
    }


def _regen_checkpoint_path(output: Path) -> Path:
    return output.parent / f"{output.stem}.regen_checkpoint.json"


def _regen_fingerprint(
    args: argparse.Namespace,
    validation_model: str,
    validation_base_url: str,
    validation_think: bool,
) -> dict:
    """Return the config identity for a regeneration run.

    Includes generation/validation model args, think flags, the output path,
    and which regeneration flags are active. Seed is included because it
    seeds the persona RNG for newly generated personas.
    """
    return {
        "seed": args.seed,
        "output": str(args.output),
        "model": args.model,
        "base_url": args.base_url,
        "validation_model": validation_model,
        "validation_base_url": validation_base_url,
        **_temperature_settings(args),
        "think": bool(args.think),
        "validation_think": bool(validation_think),
        "regenerate_flagged": bool(args.regenerate_flagged),
        "regenerate_fallback": bool(args.regenerate_fallback),
    }


def _save_regen_checkpoint(
    path: Path,
    fingerprint: dict,
    *,
    completed_ids: set[str],
    rng_state: tuple,
) -> None:
    """Atomically persist regeneration resume state."""
    payload = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": fingerprint,
        "completed_ids": sorted(completed_ids),
        "rng_state": _encode_rng_state(rng_state),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_regen_resume_state(
    checkpoint_path: Path,
    fingerprint: dict,
) -> dict | None:
    """Return validated regen resume state, or None to start fresh."""
    if not checkpoint_path.is_file():
        return None

    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning(
            "Regen checkpoint at %s is unreadable; starting a fresh regen run.",
            checkpoint_path,
        )
        return None

    if data.get("version") != CHECKPOINT_VERSION:
        logger.warning(
            "Regen checkpoint version mismatch at %s (found %s, expected %s); "
            "starting fresh.",
            checkpoint_path,
            data.get("version"),
            CHECKPOINT_VERSION,
        )
        return None

    if data.get("fingerprint") != fingerprint:
        logger.warning(
            "Regen checkpoint configuration at %s does not match the current run; "
            "starting a fresh regen run.",
            checkpoint_path,
        )
        return None

    rng_state = _decode_rng_state(data.get("rng_state"))
    if rng_state is None:
        logger.warning(
            "Regen checkpoint at %s has an invalid RNG state; starting fresh.",
            checkpoint_path,
        )
        return None

    return {
        "completed_ids": set(data.get("completed_ids", [])),
        "rng_state": rng_state,
    }


def _is_conversation_flagged(conversation: dict) -> bool:
    """Return True if any quality flag in the conversation metadata is set.

    Quality flags use a ``flagged: true`` field (``intent_drift_flag``,
    ``exact_answer_coverage_flag``, ``duplicate_user_query_flag``,
    ``followup_unanswered_flag``, etc.). ``followup_fallback_flag`` tracks a
    ``count`` instead and is therefore never treated as flagged here.
    """
    metadata = conversation.get("metadata", {})
    return any(
        isinstance(v, dict) and v.get("flagged") is True
        for v in metadata.values()
    )


def _has_fallback_followups(conversation: dict) -> bool:
    """Return True if the conversation has followup_fallback_flag.count > 0."""
    metadata = conversation.get("metadata", {})
    return metadata.get("followup_fallback_flag", {}).get("count", 0) > 0


def _write_conversations_atomic(conversations: list[dict], output: Path) -> None:
    """Rewrite *output* with all *conversations* atomically (temp + os.replace)."""
    tmp_path = output.with_suffix(output.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for conv in conversations:
            fh.write(json.dumps(_serialise(conv), ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, output)


def _run_cleanup_flagged(args: argparse.Namespace, validation_model: str) -> None:
    """Delete flagged conversations from the output file, keeping fallback-only rows.

    Creates a timestamped backup of the output and summary, removes every
    conversation where :func:`_is_conversation_flagged` is true, rewrites the
    remaining conversations atomically, and rebuilds the summary.
    """
    if not args.output.is_file():
        logger.error(
            "Cleanup mode requires an existing output file at %s; not found.",
            args.output,
        )
        return

    conversations = _load_jsonl_conversations(args.output)
    if not conversations:
        logger.warning("Output file %s is empty; nothing to clean up.", args.output)
        return

    kept: list[dict] = []
    removed: list[str] = []
    for conv in conversations:
        if _is_conversation_flagged(conv):
            removed.append(conv.get("conversation_id", "<missing-id>"))
        else:
            kept.append(conv)

    if not removed:
        logger.info("No flagged conversations found; nothing to delete.")
        return

    logger.info(
        "Found %d flagged conversation(s) to delete (%d will remain): %s",
        len(removed),
        len(kept),
        ", ".join(removed),
    )

    backed_up = _backup_existing_outputs(args.output, DEFAULT_BACKUP_DIR)
    if not backed_up:
        logger.info("No existing output files to back up at %s.", args.output)

    _write_conversations_atomic(kept, args.output)

    metrics = RunMetrics()
    for idx, conv in enumerate(kept, start=1):
        metrics.accumulate(conv, index=idx, total=len(kept), log_warnings=False)

    summary = _build_dataset_summary(
        metrics,
        conversations_written=len(kept),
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
        "Cleanup complete. Deleted %d flagged conversation(s); %d remaining. "
        "Summary written to %s.",
        len(removed),
        len(kept),
        summary_path,
    )


def _run_regeneration(
    args: argparse.Namespace,
    generator,
    validator,
    persona_rng: random.Random,
    validation_model: str,
    validation_base_url: str,
    validation_think: bool,
) -> None:
    """Regenerate flagged and/or fallback conversations in the output file in-place.

    Each targeted conversation is replaced with a freshly generated one using
    the same source record but a new persona. The output file is rewritten
    atomically after each successful regeneration so that an interrupted run
    can resume cleanly. A backup of the original file is always created before
    any writes.
    """
    if not args.output.is_file():
        logger.error(
            "Regeneration mode requires an existing output file at %s; not found.",
            args.output,
        )
        return

    fingerprint = _regen_fingerprint(args, validation_model, validation_base_url, validation_think)
    checkpoint_path = _regen_checkpoint_path(args.output)

    resume_state = (
        None
        if args.no_resume
        else _load_regen_resume_state(checkpoint_path, fingerprint)
    )
    completed_ids: set[str] = resume_state["completed_ids"] if resume_state else set()
    if resume_state:
        persona_rng.setstate(resume_state["rng_state"])
        logger.info(
            "Resuming regen run from checkpoint: %d conversation(s) already done.",
            len(completed_ids),
        )
    else:
        checkpoint_path.unlink(missing_ok=True)

    conversations = _load_jsonl_conversations(args.output)
    if not conversations:
        logger.warning("Output file %s is empty; nothing to regenerate.", args.output)
        return

    # Identify target conversations (preserve original order, no duplicates).
    seen: set[str] = set()
    targets: list[int] = []
    for idx, conv in enumerate(conversations):
        cid = conv.get("conversation_id", "")
        if not cid or cid in seen:
            continue
        if (
            (args.regenerate_flagged and _is_conversation_flagged(conv))
            or (args.regenerate_fallback and _has_fallback_followups(conv))
        ):
            seen.add(cid)
            targets.append(idx)

    if not targets:
        logger.info("No conversations matched the regeneration criteria; nothing to do.")
        return

    flagged_count = sum(
        1 for i in targets if _is_conversation_flagged(conversations[i])
    )
    fallback_only_count = sum(
        1
        for i in targets
        if not _is_conversation_flagged(conversations[i])
        and _has_fallback_followups(conversations[i])
    )
    logger.info(
        "Found %d conversation(s) to regenerate (%d flagged, %d fallback-only).",
        len(targets),
        flagged_count,
        fallback_only_count,
    )

    # Back up the current output before making any changes (only on a fresh run,
    # not when resuming — the backup already exists from the first attempt).
    if not resume_state:
        backed_up = _backup_existing_outputs(args.output, DEFAULT_BACKUP_DIR)
        if not backed_up:
            logger.info(
                "No existing output files to back up at %s.", args.output
            )

    abstract_cache: dict[str, dict[str, str]] = {}
    skipped_count = 0
    regenerated_count = 0

    for list_idx in targets:
        conv = conversations[list_idx]
        cid = conv.get("conversation_id", "")

        if cid in completed_ids:
            logger.info("Skipping %s (already regenerated in a prior run).", cid)
            regenerated_count += 1
            continue

        # Infer dataset and source ID from conversation_id.
        if cid.startswith(_CONVERSATION_ID_PREFIX):
            dataset = "bioasq"
            source_id = cid[len(_CONVERSATION_ID_PREFIX):]
        elif cid.startswith(_MASHQA_CONVERSATION_ID_PREFIX):
            dataset = "mashqa"
            source_id = cid[len(_MASHQA_CONVERSATION_ID_PREFIX):]
        else:
            logger.warning(
                "Cannot infer dataset for conversation_id=%s; skipping.", cid
            )
            skipped_count += 1
            continue

        # Load the source record by ID.
        if dataset == "bioasq":
            record = load_bioasq_record_by_id(source_id, args.bioasq_dir)
        else:
            record = load_mashqa_record_by_id(source_id, args.mashqa_dir)

        if record is None:
            logger.warning(
                "Source record %s not found in %s files; keeping original conversation.",
                source_id,
                dataset,
            )
            skipped_count += 1
            continue

        # Generate a fresh persona.
        question_body = record.body if dataset == "bioasq" else record.question
        persona, persona_validation = generate_persona(
            persona_rng,
            question=question_body,
            dataset=dataset,
            validator=validator,
        )
        logger.info(
            "Regenerating %s (source_id=%s dataset=%s persona=%s)",
            cid,
            source_id,
            dataset,
            persona.slug,
        )

        try:
            if dataset == "bioasq":
                new_conversation = build_conversation(
                    record,
                    persona,
                    generator,
                    validator=validator,
                    abstract_cache=abstract_cache,
                )
            else:
                new_conversation = None
                persona_validation_attempts: list[dict] = [persona_validation]
                for mashqa_attempt in range(1, _MASHQA_CONVERSATION_MAX_ATTEMPTS + 1):
                    if mashqa_attempt > 1:
                        persona, persona_validation = generate_persona(
                            persona_rng,
                            question=question_body,
                            dataset="mashqa",
                            validator=validator,
                        )
                        persona_validation_attempts.append(persona_validation)
                        logger.info(
                            "Regen MASH-QA quality retry %d/%d for %s persona=%s",
                            mashqa_attempt,
                            _MASHQA_CONVERSATION_MAX_ATTEMPTS,
                            cid,
                            persona.slug,
                        )
                    new_conversation = build_conversation_mashqa(
                        record,
                        persona,
                        generator,
                        validator=validator,
                    )
                    if mashqa_conversation_quality_ok(new_conversation):
                        break
                    fallback_ratio = (
                        new_conversation.get("metadata", {})
                        .get("followup_fallback_flag", {})
                        .get("ratio")
                    )
                    logger.warning(
                        "MASH-QA regen for %s exceeded fallback ratio on attempt %d "
                        "(ratio=%s).",
                        cid,
                        mashqa_attempt,
                        fallback_ratio,
                    )
                if new_conversation is not None:
                    new_conversation["metadata"]["mashqa_build_attempts"] = mashqa_attempt
                    new_conversation["metadata"]["persona_validation_attempts"] = (
                        persona_validation_attempts
                    )
        except Exception:
            logger.error(
                "Failed to regenerate %s; keeping original.", cid, exc_info=True
            )
            skipped_count += 1
            _save_regen_checkpoint(
                checkpoint_path,
                fingerprint,
                completed_ids=completed_ids,
                rng_state=persona_rng.getstate(),
            )
            continue

        new_conversation["metadata"]["persona_validation"] = persona_validation

        conversations[list_idx] = new_conversation
        _write_conversations_atomic(conversations, args.output)

        completed_ids.add(cid)
        regenerated_count += 1
        _save_regen_checkpoint(
            checkpoint_path,
            fingerprint,
            completed_ids=completed_ids,
            rng_state=persona_rng.getstate(),
        )

    checkpoint_path.unlink(missing_ok=True)

    # Rebuild summary over the full (now-updated) dataset.
    metrics = RunMetrics()
    for idx, conv in enumerate(conversations, start=1):
        metrics.accumulate(conv, index=idx, total=len(conversations), log_warnings=False)

    summary = _build_dataset_summary(
        metrics,
        conversations_written=len(conversations),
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
        "Regeneration complete. %d regenerated, %d skipped (source not found or error). "
        "Summary written to %s.",
        regenerated_count,
        skipped_count,
        summary_path,
    )


def main() -> None:
    args = build_parser().parse_args()

    if args.min_turns < 1:
        build_parser().error("--min-turns must be >= 1.")

    in_regen_mode = args.regenerate_flagged or args.regenerate_fallback
    in_cleanup_mode = bool(args.cleanup_flagged)

    if in_cleanup_mode and (in_regen_mode or args.append):
        build_parser().error(
            "--cleanup-flagged cannot be combined with --append, "
            "--regenerate-flagged, or --regenerate-fallback."
        )

    if in_regen_mode and args.append:
        build_parser().error(
            "--regenerate-flagged/--regenerate-fallback cannot be combined with --append."
        )

    validation_model = args.validation_model or DEFAULT_VALIDATION_MODEL
    validation_base_url = args.validation_base_url or DEFAULT_VALIDATION_BASE_URL
    validation_think = (
        args.think if args.validation_think is None else args.validation_think
    )

    log_path = _configure_logging(DEFAULT_LOG_DIR)
    logger.info("Logging to %s", log_path)

    if in_cleanup_mode:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _run_cleanup_flagged(args, validation_model)
        return

    logger.info(
        "Building generation model: model=%s base_url=%s think=%s",
        args.model,
        args.base_url,
        args.think,
    )
    generator = build_generator(args.model, args.base_url, think=args.think, temperature=args.temperature)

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
        temperature=args.validation_temperature,
    )

    persona_rng = random.Random(args.seed + 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if in_regen_mode:
        if args.dataset != "bioasq":
            logger.info(
                "--dataset=%s is ignored in regeneration mode; dataset is inferred "
                "per-conversation from conversation_id.",
                args.dataset,
            )
        if args.all_question_types:
            logger.info(
                "--all-question-types is ignored in regeneration mode."
            )
        if args.min_turns != DEFAULT_MIN_TURNS:
            logger.info(
                "--min-turns=%s is ignored in regeneration mode.",
                args.min_turns,
            )
        _run_regeneration(
            args,
            generator,
            validator,
            persona_rng,
            validation_model,
            validation_base_url,
            validation_think,
        )
        return

    abstract_cache: dict[str, dict[str, str]] = {}

    fingerprint = _run_fingerprint(
        args, validation_model, validation_base_url, validation_think
    )
    checkpoint_path = _checkpoint_path(args.output)
    resume_state = (
        None if args.no_resume else _load_resume_state(checkpoint_path, args.output, fingerprint)
    )

    if args.dataset == "mashqa" and args.all_question_types:
        logger.warning("--all-question-types is only applicable to BioASQ; ignoring.")

    metrics = RunMetrics()
    start_index = 0
    written_count = 0
    file_offset = 0
    file_mode = "w"
    exclude_source_ids: frozenset[str] = frozenset()
    existing_conversations: list[dict] = []

    if resume_state is not None:
        start_index = resume_state["processed_records"]
        written_count = resume_state["written_count"]
        file_offset = resume_state["file_offset"]
        # Drop any records written after the last saved checkpoint (e.g. a crash
        # between writing a line and persisting the checkpoint) so appends never
        # duplicate or corrupt existing conversations.
        keep_count = file_offset + written_count
        existing_conversations = _truncate_output_to(args.output, keep_count)
        written_count = len(existing_conversations) - file_offset
        if file_offset:
            exclude_source_ids = frozenset(
                _extract_source_ids(
                    existing_conversations[:file_offset], dataset=args.dataset
                )
            )
        persona_rng.setstate(resume_state["rng_state"])
        file_mode = "a"
    elif args.append:
        if args.output.is_file():
            existing_conversations = _load_jsonl_conversations(args.output)
            file_offset = len(existing_conversations)
            exclude_source_ids = frozenset(
                _extract_source_ids(existing_conversations, dataset=args.dataset)
            )
            logger.info(
                "Appending to existing output at %s (%d conversation(s) retained, "
                "%d unique source ID(s) excluded from sampling).",
                args.output,
                file_offset,
                len(exclude_source_ids),
            )
        else:
            logger.info(
                "Append mode enabled; output file %s does not exist yet, creating it.",
                args.output,
            )
        file_mode = "a"
        checkpoint_path.unlink(missing_ok=True)
    else:
        backed_up = _backup_existing_outputs(args.output, DEFAULT_BACKUP_DIR)
        if not backed_up:
            logger.info(
                "No existing output files to back up at %s or %s.",
                args.output,
                _summary_path(args.output),
            )
        # A fresh run must not inherit a stale checkpoint from a previous config.
        checkpoint_path.unlink(missing_ok=True)

    # Load the full shuffled pool so thin-context skips and generation failures
    # can be replaced until --num-conversations are written.
    if args.dataset == "bioasq":
        logger.info(
            "Loading BioASQ candidate pool (seed=%d, dir=%s, all_types=%s, "
            "target=%d, min_turns=%d)...",
            args.seed,
            args.bioasq_dir,
            args.all_question_types,
            args.num_conversations,
            args.min_turns,
        )
        sample_kwargs: dict = {"seed": args.seed, "data_dir": args.bioasq_dir}
        if args.all_question_types:
            sample_kwargs["allowed_types"] = None
        if exclude_source_ids:
            sample_kwargs["exclude_ids"] = exclude_source_ids
        records = load_bioasq_sample(None, **sample_kwargs)
    else:
        logger.info(
            "Loading MASH-QA candidate pool (seed=%d, dir=%s, target=%d, "
            "min_turns=%d)...",
            args.seed,
            args.mashqa_dir,
            args.num_conversations,
            args.min_turns,
        )
        mashqa_kwargs: dict = {"seed": args.seed, "data_dir": args.mashqa_dir}
        if exclude_source_ids:
            mashqa_kwargs["exclude_ids"] = exclude_source_ids
        records = load_mashqa_sample(None, **mashqa_kwargs)

    logger.info(
        "Loaded %d candidate record(s); will write up to %d conversation(s).",
        len(records),
        args.num_conversations,
    )
    if args.append and len(records) < args.num_conversations:
        logger.warning(
            "Append mode: only %d new record(s) available after excluding "
            "%d existing source ID(s); requested %d.",
            len(records),
            len(exclude_source_ids),
            args.num_conversations,
        )

    for replay_index, conversation in enumerate(existing_conversations, start=1):
        metrics.accumulate(
            conversation,
            index=replay_index,
            total=file_offset + args.num_conversations,
            log_warnings=False,
        )
    if resume_state is not None:
        logger.info(
            "Resuming from checkpoint %s: %d/%d records already processed, "
            "%d conversation(s) retained (%d pre-existing, %d from this run).",
            checkpoint_path,
            start_index,
            len(records),
            len(existing_conversations),
            file_offset,
            written_count,
        )

    skipped_short_count = 0
    with args.output.open(file_mode, encoding="utf-8") as out_fh:
        for i, record in enumerate(records, start=1):
            if written_count >= args.num_conversations:
                break
            if i <= start_index:
                continue

            if args.dataset == "bioasq":
                source_id = record.bioasq_id
                record_type = record.question_type
            else:
                source_id = record.mashqa_id
                record_type = "webmd_qa"

            if args.min_turns > 1:
                dialogue_turns = preview_dialogue_turn_count(
                    record,
                    abstract_cache=abstract_cache,
                )
                if dialogue_turns < args.min_turns:
                    skipped_short_count += 1
                    logger.info(
                        "[%d written / %d target] Skipping source_id=%s: "
                        "context supports %d dialogue turn(s), need >= %d.",
                        written_count,
                        args.num_conversations,
                        source_id,
                        dialogue_turns,
                        args.min_turns,
                    )
                    _save_checkpoint(
                        checkpoint_path,
                        fingerprint,
                        processed_records=i,
                        written_count=written_count,
                        rng_state=persona_rng.getstate(),
                        file_offset=file_offset,
                    )
                    continue

            question_body = (
                record.body if args.dataset == "bioasq" else record.question
            )
            persona, persona_validation = generate_persona(
                persona_rng,
                question=question_body,
                dataset=args.dataset,
                validator=validator,
            )

            logger.info(
                "[%d written / %d target | pool %d/%d] source_id=%s type=%s "
                "persona=%s attempts=%s",
                written_count,
                args.num_conversations,
                i,
                len(records),
                source_id,
                record_type,
                persona.slug,
                persona_validation["attempts"],
            )

            try:
                if args.dataset == "bioasq":
                    conversation = build_conversation(
                        record,
                        persona,
                        generator,
                        validator=validator,
                        abstract_cache=abstract_cache,
                    )
                else:
                    conversation = None
                    persona_validation_attempts: list[dict[str, Any]] = [
                        persona_validation,
                    ]
                    for mashqa_attempt in range(1, _MASHQA_CONVERSATION_MAX_ATTEMPTS + 1):
                        if mashqa_attempt > 1:
                            persona, persona_validation = generate_persona(
                                persona_rng,
                                question=question_body,
                                dataset="mashqa",
                                validator=validator,
                            )
                            persona_validation_attempts.append(persona_validation)
                            logger.info(
                                "[%d written / %d target] mashqa quality retry "
                                "%d/%d persona=%s",
                                written_count,
                                args.num_conversations,
                                mashqa_attempt,
                                _MASHQA_CONVERSATION_MAX_ATTEMPTS,
                                persona.slug,
                            )
                        conversation = build_conversation_mashqa(
                            record,
                            persona,
                            generator,
                            validator=validator,
                        )
                        if mashqa_conversation_quality_ok(conversation):
                            break
                        fallback_ratio = (
                            conversation.get("metadata", {})
                            .get("followup_fallback_flag", {})
                            .get("ratio")
                        )
                        logger.warning(
                            "MASH-QA conversation for %s exceeded fallback ratio "
                            "threshold on attempt %d (ratio=%s).",
                            source_id,
                            mashqa_attempt,
                            fallback_ratio,
                        )
                    if conversation is not None:
                        conversation["metadata"]["mashqa_build_attempts"] = mashqa_attempt
                        conversation["metadata"]["persona_validation_attempts"] = (
                            persona_validation_attempts
                        )
            except Exception:
                logger.error(
                    "Failed to generate conversation for %s; skipping.",
                    source_id,
                    exc_info=True,
                )
                # Record i is permanently consumed: the RNG has advanced past its
                # persona generation, so mark it processed to avoid re-running it.
                _save_checkpoint(
                    checkpoint_path,
                    fingerprint,
                    processed_records=i,
                    written_count=written_count,
                    rng_state=persona_rng.getstate(),
                    file_offset=file_offset,
                )
                continue

            conversation["metadata"]["persona_validation"] = persona_validation

            out_fh.write(json.dumps(_serialise(conversation), ensure_ascii=False) + "\n")
            out_fh.flush()
            os.fsync(out_fh.fileno())
            written_count += 1

            metrics.accumulate(
                conversation,
                index=file_offset + written_count,
                total=file_offset + args.num_conversations,
                log_warnings=True,
            )

            # Persist the checkpoint only after the conversation is durably on
            # disk, so the checkpoint never claims progress the output lacks.
            _save_checkpoint(
                checkpoint_path,
                fingerprint,
                processed_records=i,
                written_count=written_count,
                rng_state=persona_rng.getstate(),
                file_offset=file_offset,
            )

    written = sum(1 for _ in args.output.open(encoding="utf-8"))
    summary = _build_dataset_summary(
        metrics,
        conversations_written=written,
        generation_model=args.model,
        validation_model=validation_model,
        seed=args.seed,
        output=args.output,
    )
    summary["build_settings"] = fingerprint
    summary_path = _summary_path(args.output)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # The run finished cleanly; drop the checkpoint so the next run with this
    # configuration starts fresh instead of resuming a completed dataset.
    checkpoint_path.unlink(missing_ok=True)

    if written_count < args.num_conversations:
        logger.warning(
            "Wrote %d new conversation(s), fewer than the requested %d "
            "(skipped %d for insufficient context turns; pool may be exhausted).",
            written_count,
            args.num_conversations,
            skipped_short_count,
        )
    elif skipped_short_count:
        logger.info(
            "Skipped %d candidate(s) whose context could not support "
            "--min-turns=%d.",
            skipped_short_count,
            args.min_turns,
        )

    logger.info(
        "Done. Wrote %d conversations to %s\n"
        "  summary metrics written to %s\n"
        "  context sources:\n"
        "    PubMed abstracts:      %d\n"
        "    snippet fallback:      %d\n"
        "    WebMD articles:        %d\n"
        "  quality flags:\n"
        "    intent drift:          %d\n"
        "    exact answers not covered: %d\n"
        "    duplicate user queries:  %d\n"
        "    follow-up unanswered:  %d\n"
        "    fallback follow-ups:   %d\n"
        "  summary rates:\n"
        "    fallback_rate:         %s\n"
        "    unanswered_rate:       %s\n"
        "    intent_drift_rate:     %s\n"
        "    coverage_flag_rate:    %s\n"
        "    duplicate_user_query_rate: %s\n"
        "  persona_distribution:\n%s"
        "  aggregate metrics:\n"
        "    mean grounding confidence: %s\n"
        "    mean answer/context ratio: %s",
        written,
        args.output,
        summary_path,
        metrics.abstract_context_count,
        metrics.snippet_context_count,
        metrics.webmd_article_context_count,
        metrics.intent_drift_flagged_count,
        metrics.coverage_flagged_count,
        metrics.duplicate_user_query_flagged_count,
        metrics.followup_unanswered_count,
        metrics.followup_fallback_count,
        summary["fallback_rate"],
        summary["unanswered_rate"],
        summary["intent_drift_rate"],
        summary["coverage_flag_rate"],
        summary["duplicate_user_query_rate"],
        "".join(
            f"    {key}: {count}\n"
            for key, count in summary["persona_distribution"].items()
        ) or "    (none)\n",
        summary["aggregate_metrics"]["mean_followup_grounding_confidence"],
        summary["aggregate_metrics"]["mean_answer_length_vs_context_ratio"],
    )


if __name__ == "__main__":
    main()
