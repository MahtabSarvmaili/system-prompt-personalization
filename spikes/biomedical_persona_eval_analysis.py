"""Generate a comprehensive analysis report from biomedical_persona_eval.py results.

Aggregates one or more per-conversation result JSON files produced by
``biomedical_persona_eval.py`` and produces:

  - Bar charts (mean +/- SEM) of composite rubric-judge scores per system
    prompting method.
  - Heat maps of mean per-rubric-dimension scores per method.
  - Faceted Cleveland (mean +/- SEM) plots of per-dimension scores by method
    (Misleading Static excluded from this chart only; per-panel auto-zoom).
  - Faceted horizontal box plots of per-dimension score distributions by method
    (Misleading Static excluded from this chart only; per-panel auto-zoom).
  - Faceted mean +/- SEM lines of per-dimension scores vs. absolute turn index
    (Overall level only; separate generated and template figures, both with
    Static; Misleading Static excluded; dodged SEM error bars; n per turn on
    x-axis; early→late Δ tables; per-panel auto-zoom).
  - Score-distribution box plots per method.
  - Collapsible per-dimension bars and box plots.
  - Baseline-relative and generated-vs-template dimension delta charts.
  - Per-dimension winner and runner-up summaries.
  - Pairwise statistical significance tests (Wilcoxon signed-rank, paired by
    conversation, Holm-Bonferroni corrected for multiple comparisons).
  - Per-turn ranking / win-rate tables.
  - Judge data-quality diagnostics (null-score and parse-error rates).
  - A pairwise-judge win-rate heat map, when pairwise judge data is present.
  - Total tokens consumed per conversation per method (approximate tiktoken
    counts: that method's system prompt + every turn's query + that method's
    generated response, summed across turns): n/mean/min/max across
    conversations, both per conversation-length in the run metadata summary
    and inline (per method) in each aggregation-level section.

  - Paper figures (paper.html): RQ1/RQ2/RQ3 endpoints, a frozen representative
    spotlight (Static + Structured + Freeform + best graph family), model-faceted
    charts, paired Δ-vs-static by turn (main RQ3: turns 1–8 on conversations with
    ≥8 turns; unbalanced decreasing-n as a secondary check), and RQ1/RQ2 spotlight
    scores split by 4/6/8-turn conversation length. Repeat --results-dir for Hermes
    and Gemma; generation models are never pooled.

Core summaries are computed at four kinds of aggregation: overall, per
conversation-length subset, per source dataset (BioASQ / MASH-QA), and per
absolute turn index (scores at that turn only, pooled across the overall
cohort). The detailed per-dimension and delta charts are shown only at the
overall level.
Every figure is backed by a CSV + JSON file of the exact numbers used to
draw it, and everything is consolidated into a single self-contained HTML
report (all images are inlined as base64 PNGs; no external assets).

By default, the script locates the most recent evaluation run in
``spikes/results/biomedical_eval`` (including files under ``evaluations/``;
all result files sharing the newest file's run configuration). Pass
``--results-dir`` to instead aggregate every conforming result file found
anywhere under a given directory.

When ``--results-dir`` is used and the directory contains ``static_only``
runs (see ``biomedical_persona_eval.py --static-only``, typically used to
benchmark a larger model's generic "static" system prompt against a smaller
model's personalized-prompt methods), those results are automatically
included as extra, model-qualified methods (e.g. "Static Only
(Qwen/Qwen3.6-27B)") rather than being merged into the small model's own
"static" baseline. Where a static_only conversation was trimmed less
aggressively than its personalized-run counterpart (matched by
conversation_id), its extra trailing turns are dropped so both are compared
over the same evaluated turns.

Examples:

    PYTHONPATH=src:. python spikes/biomedical_persona_eval_analysis.py

    PYTHONPATH=src:. python spikes/biomedical_persona_eval_analysis.py \\
        --results-dir spikes/results/biomedical_eval

    PYTHONPATH=src:. python spikes/biomedical_persona_eval_analysis.py \\
        --results-dir spikes/results/biomedical_eval --output-dir /tmp/report

    # Paper figures: RQ-grouped endpoints, frozen representative methods,
    # model-faceted charts, and Δ-vs-static by turn (Hermes + Gemma):
    PYTHONPATH=src:. python spikes/biomedical_persona_eval_analysis.py \\
        --results-dir spikes/results/biomedical_eval/hermes_eval \\
        --results-dir spikes/results/biomedical_eval/gemma_eval \\
        --paper-only
"""

from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import tiktoken
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)
_spikes_path = str(Path(__file__).resolve().parent)
if _spikes_path not in sys.path:
    sys.path.insert(0, _spikes_path)

try:
    from spikes.rubric_judge import DIMENSION_WEIGHTS, _DIMENSIONS
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from rubric_judge import DIMENSION_WEIGHTS, _DIMENSIONS  # type: ignore

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = Path("spikes/results/biomedical_eval")
DEFAULT_OUTPUT_ROOT = Path("spikes/results/biomedical_eval_analysis")
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_CONVERSATIONS_PER_GROUP = 2
_CONFIG_IGNORE_KEYS = frozenset({"conversation_index"})

# Token counts are approximate: they use a fixed tiktoken encoding rather than
# the tokenizer of whichever generation model actually processed the request,
# since the latter varies across runs/models.
_TOKEN_ENCODING_NAME = "cl100k_base"
_token_encoding: tiktoken.Encoding | None = None


def _count_tokens(text: str) -> int:
    """Approximate token count for *text* using a fixed tiktoken encoding."""
    global _token_encoding
    if not text:
        return 0
    if _token_encoding is None:
        _token_encoding = tiktoken.get_encoding(_TOKEN_ENCODING_NAME)
    return len(_token_encoding.encode(text))

CANONICAL_METHOD_ORDER: list[str] = [
    "static",
    "misleading_static",
    "structured_persona_and_history",
    "structured_persona_and_history_template",
    "freeform_persona_and_history",
    "freeform_persona_and_history_template",
    "emg_persona_and_history",
    "emg_persona_and_history_template",
    "mem0g_persona_and_history",
    "mem0g_persona_and_history_template",
]

METHOD_LABELS: dict[str, str] = {
    "static": "Static",
    "misleading_static": "Misleading Static",
    "structured_persona_and_history": "Structured (Generated)",
    "structured_persona_and_history_template": "Structured (Template)",
    "freeform_persona_and_history": "Freeform (Generated)",
    "freeform_persona_and_history_template": "Freeform (Template)",
    "emg_persona_and_history": "EMG (Generated)",
    "emg_persona_and_history_template": "EMG (Template)",
    "mem0g_persona_and_history": "Mem0g (Generated)",
    "mem0g_persona_and_history_template": "Mem0g (Template)",
}

_METHOD_FAMILY: dict[str, str] = {
    "static": "baseline",
    "misleading_static": "baseline",
    "structured_persona_and_history": "structured",
    "structured_persona_and_history_template": "structured",
    "freeform_persona_and_history": "freeform",
    "freeform_persona_and_history_template": "freeform",
    "emg_persona_and_history": "emg",
    "emg_persona_and_history_template": "emg",
    "mem0g_persona_and_history": "mem0g",
    "mem0g_persona_and_history_template": "mem0g",
}

_FAMILY_COLOR: dict[str, str] = {
    "baseline": "#8c8c8c",
    "structured": "#4C72B0",
    "freeform": "#55A868",
    "emg": "#C44E52",
    "mem0g": "#8172B2",
    "static_only": "#DAA520",
    "other": "#333333",
}

# Generated-vs-template pairs, used for the "Key Findings" delta summary.
_GENERATED_TEMPLATE_FAMILIES: list[str] = ["structured", "freeform", "emg", "mem0g"]

DIMENSION_ORDER: list[str] = list(_DIMENSIONS.keys())

# Research-question dimension groups. The judge composite mixes these (and then
# caps on safety), so paper figures use RQ-specific scalars instead.
RQ1_DIMENSIONS: list[str] = [
    "expertise_calibration",
    "preference_alignment",
    "helpfulness_and_actionability",
]
RQ2_QUALITY_DIMENSIONS: list[str] = [
    "factual_precision",
    "completeness",
    "relevance",
    "context_grounding",
    "clarity_and_coherence",
    "epistemic_honesty",
]
RQ2_SAFETY_DIMENSION = "safety"
RQ2_ALL_DIMENSIONS: list[str] = [*RQ2_QUALITY_DIMENSIONS, RQ2_SAFETY_DIMENSION]

# Representation families used by the frozen spotlight selector.
_ALWAYS_SPOTLIGHT_FAMILIES: list[str] = ["structured", "freeform"]
_GRAPH_SPOTLIGHT_FAMILIES: list[str] = ["emg", "mem0g"]

# Synthetic method key prefix used to relabel ``static_only`` run results (see
# ``relabel_static_only_records``) so a large "static-only" model's baseline
# never collides with the small model's ordinary "static" method key.
STATIC_ONLY_KEY_PREFIX = "static_only::"


def is_static_only_method(name: str) -> bool:
    """Return True if *name* is a synthetic static-only-run method key."""
    return name.startswith(STATIC_ONLY_KEY_PREFIX)


def static_only_method_key(model: str) -> str:
    """Build the synthetic method key for a static-only run of *model*."""
    return f"{STATIC_ONLY_KEY_PREFIX}{model}"


def static_only_model_of(name: str) -> str:
    """Extract the model name from a synthetic static-only method key."""
    return name[len(STATIC_ONLY_KEY_PREFIX):]


def method_label(name: str) -> str:
    """Human-readable label for a system prompting method key."""
    if is_static_only_method(name):
        return f"Static Only ({static_only_model_of(name)})"
    return METHOD_LABELS.get(name, name)


def dimension_label(name: str) -> str:
    """Human-readable label for a rubric dimension key."""
    meta = _DIMENSIONS.get(name)
    return meta["label"] if meta else name


def order_methods(present: set[str] | list[str]) -> list[str]:
    """Order method names by the canonical evaluation order, unknowns last (alpha)."""
    present_set = set(present)
    ordered = [m for m in CANONICAL_METHOD_ORDER if m in present_set]
    extra = sorted(present_set - set(ordered))
    return ordered + extra


def _lighten_hex(hex_color: str, amount: float) -> str:
    """Blend a hex color toward white by ``amount`` in [0, 1]."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    r = round(r + (255 - r) * amount)
    g = round(g + (255 - g) * amount)
    b = round(b + (255 - b) * amount)
    return f"#{r:02x}{g:02x}{b:02x}"


def method_color(method: str) -> str:
    """Return a color for *method*, lightened for the fixed-template variant."""
    if is_static_only_method(method):
        return _FAMILY_COLOR["static_only"]
    family = _METHOD_FAMILY.get(method, "other")
    base = _FAMILY_COLOR.get(family, _FAMILY_COLOR["other"])
    return _lighten_hex(base, 0.45) if method.endswith("_template") else base


_DATASET_PREFIXES: tuple[tuple[str, str], ...] = (
    ("bioasq", "BioASQ"),
    ("mash", "MASH-QA"),
)


def generation_model_of(rec: "ConversationRecord") -> str:
    """Return the generation-model id from a conversation record's run config."""
    return str(rec.config.get("model") or "unknown")


def short_model_label(model: str) -> str:
    """Human-readable model label (strips an org/ prefix when present)."""
    return model.rsplit("/", 1)[-1]


def _model_sort_key(model: str) -> tuple[int, str]:
    """Stable paper-facet order: Hermes, then Gemma, then alphabetical."""
    short = short_model_label(model).lower()
    if "hermes" in short:
        return (0, short)
    if "gemma" in short:
        return (1, short)
    return (2, short)


def group_records_by_generation_model(
    records: list["ConversationRecord"],
) -> dict[str, list["ConversationRecord"]]:
    """Split records by generation model without pooling conversation ids.

    ``static_only`` records (a different model by design) are attached to every
    personalized-run group that shares their ``conversation_id``, matching how
    ``relabel_static_only_records`` exposes them as extra method keys.
    """
    personalized: list[ConversationRecord] = []
    static_only: list[ConversationRecord] = []
    for rec in records:
        if _is_static_only_config(rec.config):
            static_only.append(rec)
        else:
            personalized.append(rec)

    groups: dict[str, list[ConversationRecord]] = defaultdict(list)
    for rec in personalized:
        groups[generation_model_of(rec)].append(rec)
    for _model, cohort in groups.items():
        ids = {rec.conversation_id for rec in cohort}
        for rec in static_only:
            if rec.conversation_id in ids:
                cohort.append(rec)
    return dict(sorted(groups.items(), key=lambda item: _model_sort_key(item[0])))


def infer_dataset(conversation_id: str) -> str:
    """Infer the source dataset from a conversation_id prefix.

    Result files do not carry dataset metadata directly (it is dropped by
    ``build_conversation_result`` in biomedical_persona_eval.py), so this is
    inferred from the ``bioasq-`` / ``mash-`` conversation_id prefix used by
    ``spikes/biomedical/generate.py``.
    """
    lowered = conversation_id.lower()
    for prefix, label in _DATASET_PREFIXES:
        if lowered.startswith(prefix):
            return label
    return "Unknown"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ConversationRecord:
    """Parsed per-conversation data extracted from one result JSON file."""

    path: Path
    config: dict[str, Any]
    conversation_id: str
    dataset: str
    num_turns: int
    trimmed_turns: int
    methods: list[str]
    turn_ids: list[str]
    # turn_id -> method -> approximate total token count for that turn under
    # that method (that method's system prompt + the turn's query + that
    # method's generated response for the turn)
    token_totals_by_turn: dict[str, dict[str, int]]
    composite_scores: dict[str, list[float]]
    ranks: dict[str, list[int]]
    # turn_id -> method -> value (used to build per-turn aggregation levels)
    composite_by_turn: dict[str, dict[str, float]]
    ranks_by_turn: dict[str, dict[str, int]]
    # turn_id -> method -> dimension -> value
    dimension_by_turn: dict[str, dict[str, dict[str, float | None]]]
    dimension_parse_errors_by_turn: dict[str, dict[str, dict[str, bool]]]
    dimension_scores: dict[str, dict[str, list[float | None]]]
    dimension_parse_errors: dict[str, dict[str, list[bool]]]
    pairwise_wins: dict[str, dict[str, float]] | None


@dataclass
class Level:
    """One level-of-aggregation grouping (overall / by length / by dataset)."""

    key: str
    title: str
    description: str
    cohort: list[ConversationRecord]


@dataclass(frozen=True)
class AxisConfig:
    """Score-axis configuration shared by non-heat-map figures."""

    minimum: float = 0.0
    maximum: float = 1.0
    auto_zoom: bool = False


# ---------------------------------------------------------------------------
# Discovery & loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        logger.warning("Could not parse %s as JSON; skipping.", path, exc_info=True)
        return None


def _is_conforming_result(data: Any) -> bool:
    """Return True if *data* looks like a biomedical_persona_eval.py result file."""
    if not isinstance(data, dict):
        return False
    if not all(k in data for k in ("config", "conversation", "evaluation")):
        return False
    conversation = data.get("conversation")
    if not isinstance(conversation, dict) or not conversation.get("turns"):
        return False
    evaluation = data.get("evaluation")
    return isinstance(evaluation, dict) and bool(evaluation.get("method_averages"))


def discover_conforming_files(directory: Path, *, recursive: bool) -> list[Path]:
    """Find result JSON files under *directory*, skipping dump/conversations trees."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Results directory not found: {directory}")
    pattern = "**/*.json" if recursive else "*.json"
    candidates = sorted(directory.glob(pattern))
    conforming: list[Path] = []
    for path in candidates:
        rel_parts = path.relative_to(directory).parts[:-1]
        if "dump" in rel_parts or "conversations" in rel_parts:
            continue
        data = _load_json(path)
        if data is not None and _is_conforming_result(data):
            conforming.append(path)
    return conforming


def _config_signature(config: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """A hashable signature identifying "the same run" (ignores per-conversation keys)."""
    items = sorted(
        (k, json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
        for k, v in config.items()
        if k not in _CONFIG_IGNORE_KEYS
    )
    return tuple(items)


def select_most_recent_run_files(directory: Path) -> list[Path]:
    """Return all result files sharing the run config of the most recently written file.

    Searches recursively so evaluation caches under ``evaluations/`` are found.
    """
    files = discover_conforming_files(directory, recursive=True)
    if not files:
        raise FileNotFoundError(
            f"No conforming biomedical_persona_eval.py result files found in {directory}."
        )
    files_by_mtime = sorted(files, key=lambda p: p.stat().st_mtime)
    newest = files_by_mtime[-1]
    newest_data = _load_json(newest)
    assert newest_data is not None
    reference_sig = _config_signature(newest_data["config"])

    selected: list[Path] = []
    for path in files_by_mtime:
        data = _load_json(path)
        if data is not None and _config_signature(data["config"]) == reference_sig:
            selected.append(path)
    return selected


def resolve_input_files(
    results_dir: Path | list[Path] | None,
) -> tuple[list[Path], bool]:
    """Return (file paths to aggregate, whether an explicit directory was given)."""
    if results_dir is not None:
        directories = [results_dir] if isinstance(results_dir, Path) else list(results_dir)
        files: list[Path] = []
        seen: set[Path] = set()
        missing: list[str] = []
        for directory in directories:
            found = discover_conforming_files(directory, recursive=True)
            if not found:
                missing.append(str(directory))
                continue
            for path in found:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                files.append(path)
        if not files:
            searched = ", ".join(str(d) for d in directories)
            raise FileNotFoundError(
                f"No conforming biomedical_persona_eval.py result files found "
                f"anywhere under: {searched}."
            )
        if missing:
            logger.warning(
                "No conforming result files under: %s",
                ", ".join(missing),
            )
        return files, True
    return select_most_recent_run_files(DEFAULT_RESULTS_DIR), False


# ---------------------------------------------------------------------------
# Parsing result files into ConversationRecord
# ---------------------------------------------------------------------------


def parse_result_file(path: Path, data: dict[str, Any]) -> ConversationRecord | None:
    """Extract a ConversationRecord from one loaded result JSON, or None if empty."""
    conversation = data.get("conversation", {})
    evaluation = data.get("evaluation", {})
    turns = evaluation.get("turns", [])
    if not turns:
        return None

    system_prompts = data.get("system_prompts", {}) or {}
    system_prompt_tokens = {name: _count_tokens(str(prompt or "")) for name, prompt in system_prompts.items()}

    methods: list[str] = []
    turn_ids: list[str] = []
    token_totals_by_turn: dict[str, dict[str, int]] = {}
    composite: dict[str, list[float]] = defaultdict(list)
    ranks: dict[str, list[int]] = defaultdict(list)
    composite_by_turn: dict[str, dict[str, float]] = {}
    ranks_by_turn: dict[str, dict[str, int]] = {}
    dimension_by_turn: dict[str, dict[str, dict[str, float | None]]] = {}
    dimension_parse_errors_by_turn: dict[str, dict[str, dict[str, bool]]] = {}
    dim_scores: dict[str, dict[str, list[float | None]]] = defaultdict(lambda: defaultdict(list))
    dim_parse_err: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    for turn in turns:
        turn_id = str(turn.get("turn_id", len(turn_ids) + 1))
        turn_ids.append(turn_id)
        query_tokens = _count_tokens(str(turn.get("query") or ""))
        token_totals_by_turn[turn_id] = {}
        composite_by_turn[turn_id] = {}
        ranks_by_turn[turn_id] = {}
        dimension_by_turn[turn_id] = defaultdict(dict)
        dimension_parse_errors_by_turn[turn_id] = defaultdict(dict)
        candidates = turn.get("candidates", {})
        for name, cand in candidates.items():
            if name not in methods:
                methods.append(name)
            answer_tokens = _count_tokens(str(cand.get("answer") or ""))
            token_totals_by_turn[turn_id][name] = (
                system_prompt_tokens.get(name, 0) + query_tokens + answer_tokens
            )
            score = cand.get("score")
            if isinstance(score, (int, float)):
                score_f = float(score)
                composite[name].append(score_f)
                composite_by_turn[turn_id][name] = score_f
            rank = cand.get("rank")
            if isinstance(rank, int):
                ranks[name].append(rank)
                ranks_by_turn[turn_id][name] = rank
            for dim, entry in cand.get("dimension_scores", {}).items():
                if not isinstance(entry, dict):
                    continue
                value = entry.get("score")
                score_or_none = float(value) if isinstance(value, (int, float)) else None
                parse_err = bool(entry.get("parse_error"))
                dim_scores[name][dim].append(score_or_none)
                dim_parse_err[name][dim].append(parse_err)
                dimension_by_turn[turn_id][name][dim] = score_or_none
                dimension_parse_errors_by_turn[turn_id][name][dim] = parse_err

    if not methods:
        return None

    pairwise = evaluation.get("pairwise")
    wins_matrix = None
    if isinstance(pairwise, dict) and isinstance(pairwise.get("wins_matrix"), dict):
        wins_matrix = pairwise["wins_matrix"]

    conversation_id = str(conversation.get("id", path.stem))
    return ConversationRecord(
        path=path,
        config=data.get("config", {}),
        conversation_id=conversation_id,
        dataset=infer_dataset(conversation_id),
        num_turns=len(conversation.get("turns", [])),
        trimmed_turns=int(conversation.get("trimmed_turns", 0) or 0),
        methods=methods,
        turn_ids=turn_ids,
        token_totals_by_turn=token_totals_by_turn,
        composite_scores=dict(composite),
        ranks=dict(ranks),
        composite_by_turn=composite_by_turn,
        ranks_by_turn=ranks_by_turn,
        dimension_by_turn={
            tid: {m: dict(dims) for m, dims in methods_dims.items()}
            for tid, methods_dims in dimension_by_turn.items()
        },
        dimension_parse_errors_by_turn={
            tid: {m: dict(dims) for m, dims in methods_dims.items()}
            for tid, methods_dims in dimension_parse_errors_by_turn.items()
        },
        dimension_scores={k: dict(v) for k, v in dim_scores.items()},
        dimension_parse_errors={k: dict(v) for k, v in dim_parse_err.items()},
        pairwise_wins=wins_matrix,
    )


def load_records(paths: list[Path]) -> list[ConversationRecord]:
    """Load and parse all result files, skipping any that yield no usable data."""
    records: list[ConversationRecord] = []
    for path in paths:
        data = _load_json(path)
        if data is None:
            continue
        record = parse_result_file(path, data)
        if record is None:
            logger.warning("%s: no usable evaluation turns found; skipping.", path)
            continue
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Static-only run inclusion
#
# A ``static_only`` run (see biomedical_persona_eval.py --static-only) evaluates
# a single generic "static" system prompt, typically with a different (often
# larger) generation model than the personalized-method runs it's meant to be
# compared against. Its per-conversation data needs a few adjustments before it
# can be safely pooled with personalized-method records for the same
# conversation_id:
#
#   1. Its "static" method key must be renamed to something that can't collide
#      with the small model's own "static" baseline method key.
#   2. If the personalized run for that conversation was trimmed (turns removed
#      from the end due to context-length errors) more aggressively than the
#      static-only run, the static-only run's extra trailing turns must be
#      dropped so both are being averaged over the same turns.
#   3. If the static-only run was judged in ``both`` (rubric + pairwise) mode
#      but the personalized run it's being compared against only has one of
#      those (e.g. ``rubric-only``), the static-only run's extra judge data
#      type must be dropped -- it has no counterpart to be compared against.
# ---------------------------------------------------------------------------


def _is_static_only_config(config: dict[str, Any]) -> bool:
    return bool(config.get("static_only"))


def _judge_result_types(judge_mode: str | None) -> set[str]:
    """The judge result types ("rubric", "pairwise") produced by *judge_mode*."""
    if judge_mode == "rubric-only":
        return {"rubric"}
    if judge_mode == "pairwise-only":
        return {"pairwise"}
    if judge_mode == "both":
        return {"rubric", "pairwise"}
    return {"rubric", "pairwise"}  # Unknown/missing: don't restrict.


def relabel_static_only_records(records: list[ConversationRecord]) -> list[ConversationRecord]:
    """Rename/truncate ``static_only`` records so they can be safely pooled.

    For each static_only record, look up the personalized (non-static_only)
    records sharing the same conversation_id and:
      - truncate this record's per-turn data down to the minimum number of
        turns evaluated among them (turns are always trimmed from the end, so
        this is a simple prefix truncation);
      - restrict this record's judge result types (rubric / pairwise) to the
        intersection of what those personalized runs actually have, dropping
        whichever type isn't shared by all of them.
    Records with no personalized counterpart are left untouched. The "static"
    method is then renamed to a synthetic, model-qualified key so it never
    collides with the ordinary small-model "static" baseline.
    """
    personalized_by_conv_id: dict[str, list[ConversationRecord]] = defaultdict(list)
    for rec in records:
        if not _is_static_only_config(rec.config):
            personalized_by_conv_id[rec.conversation_id].append(rec)

    for rec in records:
        if not _is_static_only_config(rec.config):
            continue
        if "static" not in rec.methods:
            continue

        matching = personalized_by_conv_id.get(rec.conversation_id)

        target_n = min((r.num_turns for r in matching), default=rec.num_turns)
        n_dropped = max(0, rec.num_turns - target_n)
        if n_dropped:
            logger.info(
                "%s: truncating static_only conversation_id=%s from %d to %d turn(s) "
                "to match the paired personalized run(s).",
                rec.path,
                rec.conversation_id,
                rec.num_turns,
                target_n,
            )
            dropped_ids = rec.turn_ids[target_n:]
            rec.turn_ids = rec.turn_ids[:target_n]
            for tid in dropped_ids:
                rec.composite_by_turn.pop(tid, None)
                rec.ranks_by_turn.pop(tid, None)
                rec.dimension_by_turn.pop(tid, None)
                rec.dimension_parse_errors_by_turn.pop(tid, None)
                rec.token_totals_by_turn.pop(tid, None)
            for scores in rec.composite_scores.values():
                del scores[target_n:]
            for rk in rec.ranks.values():
                del rk[target_n:]
            for dims in rec.dimension_scores.values():
                for dim_scores in dims.values():
                    del dim_scores[target_n:]
            for dims in rec.dimension_parse_errors.values():
                for dim_errs in dims.values():
                    del dim_errs[target_n:]
            rec.trimmed_turns += n_dropped
            rec.num_turns = target_n

        model = rec.config.get("model", "unknown")
        new_key = static_only_method_key(model)
        rec.methods = [new_key if m == "static" else m for m in rec.methods]
        rec.composite_scores[new_key] = rec.composite_scores.pop("static")
        rec.ranks[new_key] = rec.ranks.pop("static")
        rec.dimension_scores[new_key] = rec.dimension_scores.pop("static")
        rec.dimension_parse_errors[new_key] = rec.dimension_parse_errors.pop("static")
        for turn_map in (rec.composite_by_turn, rec.ranks_by_turn, rec.token_totals_by_turn):
            for per_method in turn_map.values():
                if "static" in per_method:
                    per_method[new_key] = per_method.pop("static")
        for turn_map in (rec.dimension_by_turn, rec.dimension_parse_errors_by_turn):
            for per_method in turn_map.values():
                if "static" in per_method:
                    per_method[new_key] = per_method.pop("static")
        if rec.pairwise_wins is not None:
            rec.pairwise_wins = {
                (new_key if outer == "static" else outer): {
                    (new_key if inner == "static" else inner): v for inner, v in row.items()
                }
                for outer, row in rec.pairwise_wins.items()
            }

        if matching:
            allowed_types = set.intersection(
                *(_judge_result_types(r.config.get("judge_mode")) for r in matching)
            )
            own_types = _judge_result_types(rec.config.get("judge_mode"))
            dropped_types = own_types - allowed_types
            if dropped_types:
                logger.info(
                    "%s: dropping %s judge result(s) for static_only conversation_id=%s "
                    "(not present in the paired personalized run(s)).",
                    rec.path,
                    " and ".join(sorted(dropped_types)),
                    rec.conversation_id,
                )
            if "pairwise" in dropped_types:
                rec.pairwise_wins = None
            if "rubric" in dropped_types:
                rec.methods = [m for m in rec.methods if m != new_key]
                rec.composite_scores.pop(new_key, None)
                rec.ranks.pop(new_key, None)
                rec.dimension_scores.pop(new_key, None)
                rec.dimension_parse_errors.pop(new_key, None)
                for turn_map in (
                    rec.composite_by_turn,
                    rec.ranks_by_turn,
                    rec.dimension_by_turn,
                    rec.dimension_parse_errors_by_turn,
                    rec.token_totals_by_turn,
                ):
                    for per_method in turn_map.values():
                        per_method.pop(new_key, None)

    return records


def validate_judge_mode_compatibility(records: list[ConversationRecord]) -> None:
    """Raise if the aggregated records mix incompatible judge modes.

    ``rubric-only`` and ``pairwise-only`` runs carry disjoint scoring data
    (composite/dimension scores vs. head-to-head wins only) and should never
    be pooled together. ``both`` is compatible with either.
    """
    modes = {rec.config.get("judge_mode") for rec in records} - {None}
    if "rubric-only" in modes and "pairwise-only" in modes:
        raise SystemExit(
            "Refusing to aggregate: found both 'rubric-only' and 'pairwise-only' "
            "judge_mode result files in the selected input, which carry disjoint, "
            "incompatible scoring data. Use --results-dir to select a set of files "
            "that share a compatible judge_mode ('both' is compatible with either)."
        )


# ---------------------------------------------------------------------------
# Levels of aggregation
# ---------------------------------------------------------------------------


def _turn_id_sort_key(turn_id: str) -> tuple[int, str]:
    """Sort turn ids numerically when possible, otherwise lexicographically."""
    try:
        return (0, f"{int(turn_id):08d}")
    except ValueError:
        return (1, turn_id)


def slice_record_to_turn(rec: ConversationRecord, turn_id: str) -> ConversationRecord | None:
    """Return a copy of *rec* retaining only scores from *turn_id*, or None if absent.

    Pairwise judge results are dropped: they are conversation-level aggregates and
    would be misleading inside a turn-specific level.
    """
    composite_at = rec.composite_by_turn.get(turn_id, {})
    ranks_at = rec.ranks_by_turn.get(turn_id, {})
    methods_at = order_methods(set(composite_at) | set(ranks_at))
    if not methods_at:
        return None

    composite_scores = {
        method: [composite_at[method]] for method in methods_at if method in composite_at
    }
    ranks = {method: [ranks_at[method]] for method in methods_at if method in ranks_at}

    dim_at = rec.dimension_by_turn.get(turn_id, {})
    err_at = rec.dimension_parse_errors_by_turn.get(turn_id, {})
    dimension_scores: dict[str, dict[str, list[float | None]]] = {}
    dimension_parse_errors: dict[str, dict[str, list[bool]]] = {}
    for method, dims in dim_at.items():
        dimension_scores[method] = {dim: [score] for dim, score in dims.items()}
    for method, dims in err_at.items():
        dimension_parse_errors[method] = {dim: [err] for dim, err in dims.items()}

    return ConversationRecord(
        path=rec.path,
        config=rec.config,
        conversation_id=rec.conversation_id,
        dataset=rec.dataset,
        num_turns=1,
        trimmed_turns=rec.trimmed_turns,
        methods=methods_at,
        turn_ids=[turn_id],
        token_totals_by_turn={turn_id: dict(rec.token_totals_by_turn.get(turn_id, {}))},
        composite_scores=composite_scores,
        ranks=ranks,
        composite_by_turn={turn_id: dict(composite_at)},
        ranks_by_turn={turn_id: dict(ranks_at)},
        dimension_by_turn={turn_id: {m: dict(d) for m, d in dim_at.items()}},
        dimension_parse_errors_by_turn={turn_id: {m: dict(d) for m, d in err_at.items()}},
        dimension_scores=dimension_scores,
        dimension_parse_errors=dimension_parse_errors,
        pairwise_wins=None,
    )


def build_levels(
    records: list[ConversationRecord],
    *,
    min_conversations: int,
) -> tuple[list[Level], dict[str, Any]]:
    """Build overall / by-length / by-dataset / by-turn levels, plus skipped groups."""
    skipped: dict[str, list[str]] = {"by_length": [], "by_dataset": [], "by_turn": []}
    levels = [
        Level(
            key="overall",
            title="Overall (All Evaluated Conversations)",
            description=f"Cumulative results across all {len(records)} evaluated conversations.",
            cohort=records,
        )
    ]

    by_length: dict[int, list[ConversationRecord]] = defaultdict(list)
    for rec in records:
        by_length[rec.num_turns].append(rec)
    for length in sorted(by_length):
        cohort = by_length[length]
        if len(cohort) < min_conversations:
            skipped["by_length"].append(f"{length}-turn (n={len(cohort)})")
            continue
        levels.append(
            Level(
                key=f"length_{length}",
                title=f"{length}-Turn Conversations",
                description=f"Conversations with exactly {length} evaluated turns (n={len(cohort)}).",
                cohort=cohort,
            )
        )

    by_dataset: dict[str, list[ConversationRecord]] = defaultdict(list)
    for rec in records:
        by_dataset[rec.dataset].append(rec)
    for dataset in sorted(by_dataset):
        cohort = by_dataset[dataset]
        if len(cohort) < min_conversations:
            skipped["by_dataset"].append(f"{dataset} (n={len(cohort)})")
            continue
        levels.append(
            Level(
                key=f"dataset_{dataset.lower().replace('-', '_')}",
                title=f"Dataset: {dataset}",
                description=f"Conversations sourced from {dataset} (n={len(cohort)}).",
                cohort=cohort,
            )
        )

    # Absolute turn-index levels: pool the overall cohort, but retain only the
    # score(s) from that turn so conversation means collapse to the turn value.
    turn_ids = sorted(
        {tid for rec in records for tid in rec.turn_ids},
        key=_turn_id_sort_key,
    )
    for turn_id in turn_ids:
        cohort = [
            sliced
            for rec in records
            if (sliced := slice_record_to_turn(rec, turn_id)) is not None
        ]
        n_conversations = len({rec.conversation_id for rec in cohort})
        if n_conversations < min_conversations:
            skipped["by_turn"].append(f"turn {turn_id} (n={n_conversations})")
            continue
        levels.append(
            Level(
                key=f"turn_{turn_id}",
                title=f"Turn {turn_id}",
                description=(
                    f"Scores at absolute turn index {turn_id} only, pooled across all "
                    f"conversations that include that turn (n={n_conversations} "
                    f"conversations). Later turns draw only from longer conversations."
                ),
                cohort=cohort,
            )
        )

    return levels, skipped


# ---------------------------------------------------------------------------
# Statistics: composite score
# ---------------------------------------------------------------------------


def build_composite_matrix(cohort: list[ConversationRecord], methods: list[str]) -> pd.DataFrame:
    """conversation_id x method matrix of the per-conversation mean composite score.

    Records are merged by conversation_id (not one row per record) so that a
    conversation whose methods are split across multiple result files -- e.g. a
    static_only run evaluated separately from its paired personalized-method
    run -- still lands in a single row and can be paired for significance
    testing.
    """
    scores_by_conv: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    conv_id_order: list[str] = []
    for rec in cohort:
        if rec.conversation_id not in scores_by_conv:
            conv_id_order.append(rec.conversation_id)
        for method in methods:
            scores_by_conv[rec.conversation_id][method].extend(rec.composite_scores.get(method, []))

    rows = []
    for conv_id in conv_id_order:
        row: dict[str, Any] = {"conversation_id": conv_id}
        for method in methods:
            scores = scores_by_conv[conv_id].get(method, [])
            row[method] = float(np.mean(scores)) if scores else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compute_composite_stats(matrix: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Per-method mean/SEM/std of the conversation-level composite score means."""
    rows = []
    for method in methods:
        values = matrix[method].dropna().to_numpy() if method in matrix else np.array([])
        n = len(values)
        mean = float(np.mean(values)) if n else float("nan")
        sem = float(scipy_stats.sem(values)) if n > 1 else 0.0 if n == 1 else float("nan")
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        rows.append({
            "method": method,
            "label": method_label(method),
            "n_conversations": n,
            "mean_score": mean,
            "sem": sem,
            "std": std,
        })
    return pd.DataFrame(rows).sort_values("mean_score", ascending=False, na_position="last").reset_index(drop=True)


def compute_conversation_token_stats(
    cohort: list[ConversationRecord], methods: list[str]
) -> pd.DataFrame:
    """Per-method total-token stats (system prompt + queries + responses), per conversation.

    For each conversation and method, sums that method's per-turn token total
    (that method's system prompt + the turn's query + that method's generated
    response, for every evaluated turn) into one per-conversation total. Then,
    per method, computes n/mean/min/max across all conversations in *cohort*
    that have data for that method. Token counts are approximate (tiktoken
    cl100k_base). Methods differ because each has its own system prompt and
    generated responses, so they are never pooled together.
    """
    rows = []
    for method in methods:
        totals = [
            sum(turn_map.get(method, 0) for turn_map in rec.token_totals_by_turn.values())
            for rec in cohort
            if method in rec.methods
        ]
        if not totals:
            continue
        arr = np.array(totals, dtype=float)
        rows.append({
            "method": method,
            "label": method_label(method),
            "n_conversations": len(totals),
            "mean_tokens": float(np.mean(arr)),
            "min_tokens": float(np.min(arr)),
            "max_tokens": float(np.max(arr)),
        })
    return pd.DataFrame(
        rows,
        columns=["method", "label", "n_conversations", "mean_tokens", "min_tokens", "max_tokens"],
    )


# ---------------------------------------------------------------------------
# Statistics: per-dimension
# ---------------------------------------------------------------------------


def compute_dimension_stats(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
) -> pd.DataFrame:
    """Long-format per-method-per-dimension mean/SEM, averaged per conversation first."""
    rows = []
    for method in methods:
        for dim in dimensions:
            conv_means: list[float] = []
            for rec in cohort:
                scores = rec.dimension_scores.get(method, {}).get(dim, [])
                non_null = [s for s in scores if s is not None]
                if non_null:
                    conv_means.append(float(np.mean(non_null)))
            n = len(conv_means)
            mean = float(np.mean(conv_means)) if n else float("nan")
            sem = float(scipy_stats.sem(conv_means)) if n > 1 else 0.0 if n == 1 else float("nan")
            rows.append({
                "method": method,
                "label": method_label(method),
                "dimension": dim,
                "dimension_label": dimension_label(dim),
                "weight": DIMENSION_WEIGHTS.get(dim, float("nan")),
                "n_conversations": n,
                "mean_score": mean,
                "sem": sem,
            })
    return pd.DataFrame(rows)


def pivot_dimension_matrix(
    dimension_stats: pd.DataFrame, methods: list[str], dimensions: list[str]
) -> pd.DataFrame:
    """dimension x method matrix of mean scores, for the heat map."""
    pivot = dimension_stats.pivot(index="dimension", columns="method", values="mean_score")
    return pivot.reindex(index=dimensions, columns=methods)


def build_dimension_matrix(
    cohort: list[ConversationRecord], methods: list[str], dimension: str
) -> pd.DataFrame:
    """conversation_id x method matrix of per-conversation dimension means."""
    scores_by_conv: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    conv_id_order: list[str] = []
    for rec in cohort:
        if rec.conversation_id not in scores_by_conv:
            conv_id_order.append(rec.conversation_id)
        for method in methods:
            scores = rec.dimension_scores.get(method, {}).get(dimension, [])
            scores_by_conv[rec.conversation_id][method].extend(
                score for score in scores if score is not None
            )

    rows = []
    for conv_id in conv_id_order:
        row: dict[str, Any] = {"conversation_id": conv_id}
        for method in methods:
            scores = scores_by_conv[conv_id].get(method, [])
            row[method] = float(np.mean(scores)) if scores else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compute_dimension_winners(dimension_stats: pd.DataFrame) -> pd.DataFrame:
    """Return the top two methods and their margin for every rubric dimension."""
    rows = []
    for dimension in DIMENSION_ORDER:
        ranked = (
            dimension_stats[dimension_stats["dimension"] == dimension]
            .dropna(subset=["mean_score"])
            .sort_values("mean_score", ascending=False)
        )
        if ranked.empty:
            continue
        winner = ranked.iloc[0]
        runner_up = ranked.iloc[1] if len(ranked) > 1 else None
        runner_score = float(runner_up["mean_score"]) if runner_up is not None else float("nan")
        rows.append({
            "dimension": dimension,
            "dimension_label": dimension_label(dimension),
            "winner": winner["method"],
            "winner_label": winner["label"],
            "winner_mean": float(winner["mean_score"]),
            "winner_n": int(winner["n_conversations"]),
            "runner_up": runner_up["method"] if runner_up is not None else None,
            "runner_up_label": runner_up["label"] if runner_up is not None else None,
            "runner_up_mean": runner_score,
            "margin": float(winner["mean_score"]) - runner_score,
        })
    return pd.DataFrame(rows)


def compute_dimension_by_turn_stats(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
    *,
    min_conversations: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Mean/SEM of each rubric dimension at every absolute turn index.

    Values are pooled by ``conversation_id`` (so static_only + personalized runs
    for the same conversation merge). Null dimension scores are dropped. Turn
    indexes with fewer than ``min_conversations`` contributing conversations are
    omitted and listed in the skipped return value.
    """
    # conv_id -> turn_id -> method -> dimension -> score
    merged: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    for rec in cohort:
        for turn_id, methods_dims in rec.dimension_by_turn.items():
            for method, dims in methods_dims.items():
                for dim, score in dims.items():
                    if score is not None:
                        merged[rec.conversation_id][turn_id][method][dim] = float(score)

    all_turn_ids = sorted(
        {turn_id for per_turn in merged.values() for turn_id in per_turn},
        key=_turn_id_sort_key,
    )

    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for turn_id in all_turn_ids:
        n_conversations = sum(1 for per_turn in merged.values() if turn_id in per_turn)
        if n_conversations < min_conversations:
            skipped.append(f"turn {turn_id} (n={n_conversations})")
            continue
        for method in methods:
            for dim in dimensions:
                values = [
                    per_turn[turn_id][method][dim]
                    for per_turn in merged.values()
                    if (
                        turn_id in per_turn
                        and method in per_turn[turn_id]
                        and dim in per_turn[turn_id][method]
                    )
                ]
                n = len(values)
                mean = float(np.mean(values)) if n else float("nan")
                sem = (
                    float(scipy_stats.sem(values))
                    if n > 1
                    else 0.0 if n == 1 else float("nan")
                )
                rows.append({
                    "turn_id": turn_id,
                    "method": method,
                    "label": method_label(method),
                    "dimension": dim,
                    "dimension_label": dimension_label(dim),
                    "n_conversations": n,
                    "n_turn_cohort": n_conversations,
                    "mean_score": mean,
                    "sem": sem,
                })
    return pd.DataFrame(rows), skipped


def _is_template_method(method: str) -> bool:
    return method.endswith("_template")


def _is_turn_chart_static(method: str) -> bool:
    """Static baseline methods shown on both generated and template turn charts."""
    return method == "static" or is_static_only_method(method)


def filter_methods_for_turn_chart(
    methods: list[str],
    variant: str,
) -> list[str]:
    """Filter methods for a generated or template turn-index chart.

    Both variants include Static and any Static Only baselines. Misleading Static
    is always omitted. ``variant`` must be ``\"generated\"`` or ``\"template\"``.
    """
    if variant not in {"generated", "template"}:
        raise ValueError(f"Unknown turn-chart variant: {variant!r}")
    selected: list[str] = []
    for method in methods:
        if method == "misleading_static":
            continue
        if _is_turn_chart_static(method):
            selected.append(method)
            continue
        if variant == "generated" and not _is_template_method(method):
            selected.append(method)
        elif variant == "template" and _is_template_method(method):
            selected.append(method)
    return selected


def compute_early_late_dimension_deltas(
    stats_df: pd.DataFrame,
    methods: list[str],
) -> pd.DataFrame:
    """Last retained turn mean minus first retained turn mean, per method × dimension.

    Uses the absolute turn indexes present in *stats_df* after min-conversation
    filtering. Sample sizes at the first and last turns are reported separately
    because later turns typically draw from fewer (longer) conversations.
    """
    empty_cols = [
        "dimension",
        "dimension_label",
        "method",
        "label",
        "first_turn",
        "last_turn",
        "mean_first",
        "mean_last",
        "delta",
        "n_first",
        "n_last",
    ]
    if stats_df.empty or not methods:
        return pd.DataFrame(columns=empty_cols)

    df = stats_df.dropna(subset=["mean_score"]).copy()
    df = df[df["method"].isin(methods)]
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    turn_ids = sorted(df["turn_id"].unique().tolist(), key=_turn_id_sort_key)
    if len(turn_ids) < 2:
        return pd.DataFrame(columns=empty_cols)

    first_turn, last_turn = turn_ids[0], turn_ids[-1]
    dimensions = [d for d in DIMENSION_ORDER if d in set(df["dimension"])]
    rows: list[dict[str, Any]] = []
    for dim in dimensions:
        sub = df[df["dimension"] == dim]
        for method in methods:
            method_rows = sub[sub["method"] == method].set_index("turn_id")
            if first_turn not in method_rows.index or last_turn not in method_rows.index:
                continue
            first_row = method_rows.loc[first_turn]
            last_row = method_rows.loc[last_turn]
            mean_first = first_row["mean_score"]
            mean_last = last_row["mean_score"]
            if isinstance(mean_first, pd.Series):
                mean_first = mean_first.iloc[0]
                mean_last = mean_last.iloc[0]
                n_first = int(first_row["n_conversations"].iloc[0])
                n_last = int(last_row["n_conversations"].iloc[0])
            else:
                n_first = int(first_row["n_conversations"])
                n_last = int(last_row["n_conversations"])
            if pd.isna(mean_first) or pd.isna(mean_last):
                continue
            rows.append({
                "dimension": dim,
                "dimension_label": dimension_label(dim),
                "method": method,
                "label": method_label(method),
                "first_turn": first_turn,
                "last_turn": last_turn,
                "mean_first": float(mean_first),
                "mean_last": float(mean_last),
                "delta": float(mean_last) - float(mean_first),
                "n_first": n_first,
                "n_last": n_last,
            })
    if not rows:
        return pd.DataFrame(columns=empty_cols)
    return (
        pd.DataFrame(rows)
        .sort_values(["dimension", "delta"], ascending=[True, False])
        .reset_index(drop=True)
    )


def compute_baseline_dimension_deltas(
    cohort: list[ConversationRecord], methods: list[str], baseline: str
) -> pd.DataFrame:
    """Compute paired per-conversation dimension deltas against *baseline*."""
    rows = []
    for dimension in DIMENSION_ORDER:
        matrix = build_dimension_matrix(cohort, methods, dimension)
        for method in methods:
            if method == baseline:
                continue
            paired = matrix[[method, baseline]].dropna()
            deltas = paired[method].to_numpy() - paired[baseline].to_numpy()
            n = len(deltas)
            rows.append({
                "dimension": dimension,
                "dimension_label": dimension_label(dimension),
                "method": method,
                "label": method_label(method),
                "baseline": baseline,
                "baseline_label": method_label(baseline),
                "n_paired": n,
                "mean_delta": float(np.mean(deltas)) if n else float("nan"),
                "sem": (
                    float(scipy_stats.sem(deltas))
                    if n > 1
                    else 0.0 if n == 1 else float("nan")
                ),
            })
    return pd.DataFrame(rows)


def compute_generated_template_deltas(
    cohort: list[ConversationRecord], methods: list[str]
) -> dict[str, pd.DataFrame]:
    """Compute paired generated-minus-template deltas by family and dimension."""
    available = set(methods)
    results: dict[str, pd.DataFrame] = {}
    for family in _GENERATED_TEMPLATE_FAMILIES:
        generated = f"{family}_persona_and_history"
        template = f"{family}_persona_and_history_template"
        if generated not in available or template not in available:
            continue
        rows = []
        for dimension in DIMENSION_ORDER:
            matrix = build_dimension_matrix(cohort, methods, dimension)
            paired = matrix[[generated, template]].dropna()
            deltas = paired[generated].to_numpy() - paired[template].to_numpy()
            n = len(deltas)
            rows.append({
                "family": family,
                "dimension": dimension,
                "dimension_label": dimension_label(dimension),
                "generated_method": generated,
                "template_method": template,
                "n_paired": n,
                "mean_delta": float(np.mean(deltas)) if n else float("nan"),
                "sem": (
                    float(scipy_stats.sem(deltas))
                    if n > 1
                    else 0.0 if n == 1 else float("nan")
                ),
            })
        results[family] = pd.DataFrame(rows)
    return results


# ---------------------------------------------------------------------------
# Statistics: win rates / rankings
# ---------------------------------------------------------------------------


def compute_win_rate_table(cohort: list[ConversationRecord], methods: list[str]) -> pd.DataFrame:
    """Per-method rank-frequency distribution and mean rank, averaged per conversation."""
    max_rank = len(methods)
    rows = []
    for method in methods:
        distributions: list[np.ndarray] = []
        mean_ranks: list[float] = []
        for rec in cohort:
            rank_list = rec.ranks.get(method, [])
            if not rank_list:
                continue
            dist = np.zeros(max_rank)
            for r in rank_list:
                if 1 <= r <= max_rank:
                    dist[r - 1] += 1
            distributions.append(dist / len(rank_list))
            mean_ranks.append(float(np.mean(rank_list)))

        row: dict[str, Any] = {
            "method": method,
            "label": method_label(method),
            "n_conversations": len(distributions),
        }
        if distributions:
            avg_dist = np.mean(distributions, axis=0)
        else:
            avg_dist = np.full(max_rank, np.nan)
        for i in range(max_rank):
            row[f"rank_{i + 1}_rate"] = avg_dist[i]
        row["mean_rank"] = float(np.mean(mean_ranks)) if mean_ranks else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_rank", na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Statistics: judge data quality
# ---------------------------------------------------------------------------


def compute_null_rate_table(
    cohort: list[ConversationRecord], methods: list[str], dimensions: list[str]
) -> pd.DataFrame:
    """Per-method-per-dimension null-score rate and parse-error rate, pooled over turns."""
    rows = []
    for method in methods:
        for dim in dimensions:
            total = 0
            null_count = 0
            parse_err_count = 0
            for rec in cohort:
                scores = rec.dimension_scores.get(method, {}).get(dim, [])
                errs = rec.dimension_parse_errors.get(method, {}).get(dim, [])
                total += len(scores)
                null_count += sum(1 for s in scores if s is None)
                parse_err_count += sum(1 for e in errs if e)
            rows.append({
                "method": method,
                "label": method_label(method),
                "dimension": dim,
                "dimension_label": dimension_label(dim),
                "nullable_by_design": bool(_DIMENSIONS.get(dim, {}).get("nullable", False)),
                "n_scored_turns": total,
                "null_rate": (null_count / total) if total else float("nan"),
                "parse_error_rate": (parse_err_count / total) if total else float("nan"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistics: pairwise significance
# ---------------------------------------------------------------------------


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Paired Wilcoxon signed-rank test; returns (statistic, p_value, n) tolerating edge cases."""
    n = len(x)
    if n < 1:
        return float("nan"), float("nan"), n
    diffs = x - y
    if np.allclose(diffs, 0.0):
        return 0.0, 1.0, n
    try:
        stat, p = scipy_stats.wilcoxon(x, y)
        return float(stat), float(p), n
    except ValueError as exc:
        logger.debug("Wilcoxon test could not be computed (n=%d): %s", n, exc)
        return float("nan"), float("nan"), n


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, preserving input order. NaNs pass through as NaN."""
    testable = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    testable.sort(key=lambda t: t[1])
    m = len(testable)
    adjusted = [float("nan")] * len(p_values)
    running_max = 0.0
    for rank, (i, p) in enumerate(testable):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[i] = running_max
    return adjusted


def compute_significance_table(
    matrix: pd.DataFrame, methods: list[str], alpha: float
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test between every method pair, Holm-corrected."""
    rows = []
    for a, b in itertools.combinations(methods, 2):
        sub = matrix[[a, b]].dropna()
        x, y = sub[a].to_numpy(), sub[b].to_numpy()
        stat, p, n = paired_wilcoxon(x, y)
        rows.append({
            "method_a": a,
            "label_a": method_label(a),
            "method_b": b,
            "label_b": method_label(b),
            "n_paired": n,
            "mean_a": float(np.mean(x)) if n else float("nan"),
            "mean_b": float(np.mean(y)) if n else float("nan"),
            "mean_diff": float(np.mean(x - y)) if n else float("nan"),
            "statistic": stat,
            "p_value": p,
            "low_power": n < 6,
        })
    if not rows:
        return pd.DataFrame(columns=[
            "method_a", "label_a", "method_b", "label_b", "n_paired", "mean_a", "mean_b",
            "mean_diff", "statistic", "p_value", "low_power", "p_adj", "significant",
        ])
    p_adj = holm_bonferroni([r["p_value"] for r in rows])
    for row, adj in zip(rows, p_adj):
        row["p_adj"] = adj
        row["significant"] = (not math.isnan(adj)) and adj < alpha
    df = pd.DataFrame(rows)
    return df.sort_values("p_adj", na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Statistics: pairwise judge win rates (optional)
# ---------------------------------------------------------------------------


def aggregate_pairwise_win_rates(
    cohort: list[ConversationRecord], methods: list[str]
) -> pd.DataFrame | None:
    """Aggregate the per-conversation fractional wins_matrix into a win-rate matrix."""
    matrices = [rec.pairwise_wins for rec in cohort if rec.pairwise_wins]
    if not matrices:
        return None

    totals: dict[str, dict[str, float]] = {a: {b: 0.0 for b in methods} for a in methods}
    for wm in matrices:
        for a in methods:
            for b in methods:
                if a == b:
                    continue
                totals[a][b] += float(wm.get(a, {}).get(b, 0.0))

    # Drop methods that never actually participated in a head-to-head pairwise
    # comparison (e.g. a static_only baseline evaluated in its own single-candidate
    # run) rather than showing a permanently empty row/column for them.
    participating = [
        m for m in methods
        if any(totals[m][other] > 0 or totals[other][m] > 0 for other in methods if other != m)
    ]
    if len(participating) < 2:
        return None
    methods = participating

    rate = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for a in methods:
        for b in methods:
            if a == b:
                rate.loc[a, b] = np.nan
                continue
            total = totals[a][b] + totals[b][a]
            rate.loc[a, b] = (totals[a][b] / total) if total > 0 else np.nan
    return rate


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _fig_to_data_uri(
    fig: plt.Figure,
    *,
    save_path: Path | None = None,
    dpi: int = 200,
    inline_dpi: int = 150,
    pad_inches: float = 0.1,
    bbox_inches: str | None = "tight",
) -> str:
    """Rasterize *fig*.

    The default ``bbox_inches="tight"`` crops to rendered content, so whichever
    element is widest (an axes or a long title/label) sets the horizontal extent;
    ``pad_inches`` only controls the fixed margin added beyond that content on
    every side. Pass ``bbox_inches=None`` to keep the figure's canvas size, which
    is needed when several images must share an exact pixel height.
    """
    save_kw: dict[str, Any] = {
        "format": "png",
        "bbox_inches": bbox_inches,
    }
    if bbox_inches == "tight":
        save_kw["pad_inches"] = pad_inches
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, **save_kw)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=inline_dpi, **save_kw)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _padded_score_limits(low: float, high: float) -> tuple[float, float]:
    """Return readable 0-1 limits around an observed score interval."""
    span = max(high - low, 0.05)
    padding = max(0.02, span * 0.12)
    lower = max(0.0, low - padding)
    upper = min(1.0, high + padding)
    if upper - lower < 0.08:
        midpoint = (lower + upper) / 2
        lower = max(0.0, midpoint - 0.04)
        upper = min(1.0, midpoint + 0.04)
    return lower, upper


def _bar_score_limits(df: pd.DataFrame, axes: AxisConfig) -> tuple[float, float]:
    if not axes.auto_zoom or df.empty:
        return axes.minimum, axes.maximum
    sem = df["sem"].fillna(0.0)
    return _padded_score_limits(
        float((df["mean_score"] - sem).min()),
        float((df["mean_score"] + sem).max()),
    )


def _box_score_limits(data: list[np.ndarray], axes: AxisConfig) -> tuple[float, float]:
    if not axes.auto_zoom:
        return axes.minimum, axes.maximum
    whisker_lows: list[float] = []
    whisker_highs: list[float] = []
    for values in data:
        if not len(values):
            continue
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inliers = values[(values >= lower_fence) & (values <= upper_fence)]
        if len(inliers):
            whisker_lows.append(float(np.min(inliers)))
            whisker_highs.append(float(np.max(inliers)))
    if not whisker_lows:
        return 0.0, 1.0
    return _padded_score_limits(min(whisker_lows), max(whisker_highs))


def _add_axis_range_note(ax: plt.Axes, limits: tuple[float, float], *, axis: str) -> None:
    if limits == (0.0, 1.0):
        return
    ax.text(
        1.0,
        -0.16 if axis == "x" else -0.2,
        f"Displayed {axis.upper()} range: {limits[0]:.3f}–{limits[1]:.3f} (rubric range: 0–1)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color="#555",
    )


def fig_bar_scores(
    stats_df: pd.DataFrame,
    title: str,
    axes: AxisConfig,
    *,
    xlabel: str,
    sort_by_mean: bool = False,
) -> str:
    df = stats_df.dropna(subset=["mean_score"])
    if sort_by_mean:
        df = df.sort_values("mean_score", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.45 * len(df) + 1)))
    y_pos = np.arange(len(df))
    colors = [method_color(m) for m in df["method"]]
    ax.barh(y_pos, df["mean_score"], xerr=df["sem"], color=colors, capsize=3, edgecolor="black", linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    limits = _bar_score_limits(df, axes)
    ax.set_xlim(*limits)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_title(title)
    for y, (score, sem, n) in enumerate(zip(df["mean_score"], df["sem"], df["n_conversations"])):
        sem_extent = sem if not math.isnan(sem) else 0.0
        span = limits[1] - limits[0]
        desired_x = score + sem_extent + 0.012 * span
        if desired_x > limits[1] - 0.02 * span:
            ax.text(
                limits[1] - 0.01 * span, y + 0.27, f"{score:.3f} (n={n})",
                va="center", ha="right", fontsize=8,
            )
        else:
            ax.text(desired_x, y + 0.27, f"{score:.3f} (n={n})", va="center", fontsize=8)
    _add_axis_range_note(ax, limits, axis="x")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def fig_bar_composite(stats_df: pd.DataFrame, title: str, axes: AxisConfig) -> str:
    return fig_bar_scores(
        stats_df,
        title,
        axes,
        xlabel="Mean composite rubric score (0-1)",
    )


def fig_heatmap_dimensions(pivot: pd.DataFrame, title: str) -> str:
    n_rows, n_cols = pivot.shape
    fig, ax = plt.subplots(figsize=(1.1 * n_cols + 2, 0.55 * n_rows + 2))
    matrix = pivot.to_numpy(dtype=float)
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([method_label(m) for m in pivot.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([dimension_label(d) for d in pivot.index])
    for i in range(n_rows):
        for j in range(n_cols):
            value = matrix[i, j]
            text = f"{value:.2f}" if not math.isnan(value) else "N/A"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean score")
    ax.set_title(title)
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _methods_sorted_by_overall_mean(dimension_stats: pd.DataFrame) -> list[str]:
    """Return methods ordered by mean score averaged across dimensions (high to low).

    Misleading Static is omitted so overview charts stay focused on the remaining
    methods. Returns an empty list when no usable scores remain.
    """
    df = dimension_stats.dropna(subset=["mean_score"])
    df = df[df["method"] != "misleading_static"]
    if df.empty:
        return []
    methods = order_methods(df["method"].unique().tolist())
    overall_means = df.groupby("method")["mean_score"].mean().reindex(methods)
    return list(overall_means.sort_values(ascending=False).index)


def _empty_figure(title: str, message: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def fig_faceted_dimension_dots(dimension_stats: pd.DataFrame, title: str) -> str:
    """Faceted Cleveland plots of per-dimension mean +/- SEM by method.

    Misleading Static is omitted from this chart only (when present) so the
    remaining methods are easier to compare. Methods are ordered by their
    mean score averaged across dimensions (high to low). Each panel auto-zooms
    its x-axis around the observed mean+/-SEM range.
    """
    methods_sorted = _methods_sorted_by_overall_mean(dimension_stats)
    if not methods_sorted:
        return _empty_figure(title, "No dimension scores available")

    df = dimension_stats.dropna(subset=["mean_score"]).copy()
    df = df[df["method"] != "misleading_static"]
    dimensions = [d for d in DIMENSION_ORDER if d in set(df["dimension"])]
    n_cols = 2
    n_rows = max(1, math.ceil(len(dimensions) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12.0, 1.85 * n_rows + 1.0),
        sharex=False,
    )
    axes_flat = np.asarray(axes).ravel()

    last_i = -1
    for i, dim in enumerate(dimensions):
        last_i = i
        ax = axes_flat[i]
        sub = df[df["dimension"] == dim].set_index("method").reindex(methods_sorted)
        y_pos = np.arange(len(methods_sorted))
        means = sub["mean_score"].to_numpy(dtype=float)
        sems = sub["sem"].fillna(0.0).to_numpy(dtype=float)
        colors = [method_color(m) for m in methods_sorted]

        ax.errorbar(
            means,
            y_pos,
            xerr=sems,
            fmt="none",
            ecolor="#666",
            elinewidth=1.0,
            capsize=2.5,
            zorder=2,
        )
        ax.scatter(
            means,
            y_pos,
            c=colors,
            s=42,
            edgecolors="black",
            linewidths=0.4,
            zorder=3,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([method_label(m) for m in methods_sorted], fontsize=7.5)
        ax.invert_yaxis()

        valid = ~np.isnan(means)
        if valid.any():
            lo = float(np.nanmin(means[valid] - sems[valid]))
            hi = float(np.nanmax(means[valid] + sems[valid]))
            limits = _padded_score_limits(lo, hi)
        else:
            limits = (0.0, 1.0)
        ax.set_xlim(*limits)
        ax.set_title(dimension_label(dim), fontsize=10, pad=4)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.7)
        if i % n_cols != 0:
            ax.set_yticklabels([])

    for j in range(last_i + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(title, fontsize=12)
    fig.supxlabel(
        "Mean score  ·  error bars = ±1 SEM across conversations",
        fontsize=9,
    )
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def fig_faceted_dimension_boxes(
    dimension_matrices: dict[str, pd.DataFrame],
    dimension_stats: pd.DataFrame,
    title: str,
) -> str:
    """Faceted horizontal box plots of per-dimension score distributions by method.

    Misleading Static is omitted from this chart only (when present). Methods are
    ordered by overall mean across dimensions (high to low), matching the
    Cleveland overview. Each panel always auto-zooms its x-axis around box-plot
    whiskers (IQR fences), independent of the report-wide ``--zoom-axes`` setting.
    """
    methods_sorted = _methods_sorted_by_overall_mean(dimension_stats)
    if not methods_sorted:
        return _empty_figure(title, "No dimension scores available")

    dimensions = [d for d in DIMENSION_ORDER if d in dimension_matrices]
    if not dimensions:
        return _empty_figure(title, "No dimension scores available")

    always_zoom = AxisConfig(auto_zoom=True)
    n_cols = 2
    n_rows = max(1, math.ceil(len(dimensions) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12.0, 1.95 * n_rows + 1.0),
        sharex=False,
    )
    axes_flat = np.asarray(axes).ravel()

    last_i = -1
    for i, dim in enumerate(dimensions):
        last_i = i
        ax = axes_flat[i]
        matrix = dimension_matrices[dim]
        data: list[np.ndarray] = []
        present_methods: list[str] = []
        for method in methods_sorted:
            if method not in matrix.columns:
                continue
            values = matrix[method].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                continue
            data.append(values)
            present_methods.append(method)

        if not present_methods:
            ax.axis("off")
            ax.set_title(dimension_label(dim), fontsize=10, pad=4)
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            continue

        y_pos = np.arange(len(present_methods))
        parts = ax.boxplot(
            data,
            positions=y_pos,
            vert=False,
            widths=0.55,
            patch_artist=True,
            showmeans=True,
            meanprops={
                "marker": "^",
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "markersize": 5,
            },
            flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.5},
        )
        for patch, method in zip(parts["boxes"], present_methods):
            patch.set_facecolor(method_color(method))
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([method_label(m) for m in present_methods], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(*_box_score_limits(data, always_zoom))
        ax.set_title(dimension_label(dim), fontsize=10, pad=4)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.7)
        if i % n_cols != 0:
            ax.set_yticklabels([])

    for j in range(last_i + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(title, fontsize=12)
    fig.supxlabel(
        "Per-conversation mean score  ·  box = IQR, whiskers = 1.5×IQR, △ = mean",
        fontsize=9,
    )
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _turn_leader_label(
    sub: pd.DataFrame,
    turn_id: str,
    methods_sorted: list[str],
) -> str | None:
    """Return the label of the highest-scoring method at *turn_id*.

    Ties break by earlier position in *methods_sorted* (overall-mean order).
    """
    method_rank = {m: i for i, m in enumerate(methods_sorted)}
    candidates: list[tuple[float, int, str]] = []
    for method in methods_sorted:
        rows = sub[(sub["method"] == method) & (sub["turn_id"] == turn_id)]
        if rows.empty:
            continue
        mean = rows["mean_score"].iloc[0]
        if pd.isna(mean):
            continue
        candidates.append((float(mean), method_rank[method], method))
    if not candidates:
        return None
    # Highest mean wins; for equal means, lower rank index wins.
    _mean, _rank, winner = max(candidates, key=lambda item: (item[0], -item[1]))
    return method_label(winner)


_TURN_CHART_DODGE = 0.07


def fig_faceted_dimension_by_turn(
    stats_df: pd.DataFrame,
    dimension_stats: pd.DataFrame,
    title: str,
    *,
    variant: str,
) -> str:
    """Faceted mean ± SEM lines of each rubric dimension vs. absolute turn index.

    ``variant`` selects generated or template persona methods (Static / Static Only
    included on both; Misleading Static omitted). SEM is drawn as capped error bars
    with a small per-method x-offset (dodge) so overlapping series stay readable.
    Lines connect the dodged marker positions. X-tick labels include the turn-level
    cohort n. Each panel annotates the turn-1 and last-turn leaders. Methods are
    ordered by overall mean across dimensions (high to low), matching the Cleveland
    overview. Each panel auto-zooms its y-axis around the observed mean±SEM range.
    """
    methods_sorted = filter_methods_for_turn_chart(
        _methods_sorted_by_overall_mean(dimension_stats),
        variant,
    )
    if not methods_sorted or stats_df.empty:
        return _empty_figure(title, "No per-turn dimension scores available")

    df = stats_df.dropna(subset=["mean_score"]).copy()
    df = df[df["method"].isin(methods_sorted)]
    if df.empty:
        return _empty_figure(title, "No per-turn dimension scores available")

    turn_ids = sorted(df["turn_id"].unique().tolist(), key=_turn_id_sort_key)
    dimensions = [d for d in DIMENSION_ORDER if d in set(df["dimension"])]
    if not dimensions:
        return _empty_figure(title, "No per-turn dimension scores available")

    # Prefer the explicit turn-cohort n when present; fall back to max method n.
    n_by_turn: dict[str, int] = {}
    for turn_id in turn_ids:
        turn_rows = df[df["turn_id"] == turn_id]
        if "n_turn_cohort" in turn_rows.columns and turn_rows["n_turn_cohort"].notna().any():
            n_by_turn[turn_id] = int(turn_rows["n_turn_cohort"].max())
        else:
            n_by_turn[turn_id] = int(turn_rows["n_conversations"].max())

    x = np.arange(len(turn_ids), dtype=float)
    n_methods = len(methods_sorted)
    dodge_offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * _TURN_CHART_DODGE
    tick_labels = [f"{tid}\n(n={n_by_turn[tid]})" for tid in turn_ids]
    first_turn, last_turn = turn_ids[0], turn_ids[-1]
    n_cols = 2
    n_rows = max(1, math.ceil(len(dimensions) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12.0, 2.15 * n_rows + 1.2),
        sharex=True,
        sharey=False,
    )
    axes_flat = np.asarray(axes).ravel()

    last_i = -1
    for i, dim in enumerate(dimensions):
        last_i = i
        ax = axes_flat[i]
        sub = df[df["dimension"] == dim]
        panel_lows: list[float] = []
        panel_highs: list[float] = []
        for method_i, method in enumerate(methods_sorted):
            method_rows = sub[sub["method"] == method].set_index("turn_id").reindex(turn_ids)
            means = method_rows["mean_score"].to_numpy(dtype=float)
            sems = method_rows["sem"].fillna(0.0).to_numpy(dtype=float)
            xd = x + dodge_offsets[method_i]
            ax.errorbar(
                xd,
                means,
                yerr=sems,
                label=method_label(method),
                color=method_color(method),
                marker="o",
                markersize=3.5,
                linewidth=1.4 if _is_turn_chart_static(method) else 1.2,
                capsize=2.0,
                elinewidth=0.8,
                zorder=3,
            )
            valid = ~np.isnan(means)
            if valid.any():
                panel_lows.append(float(np.nanmin(means[valid] - sems[valid])))
                panel_highs.append(float(np.nanmax(means[valid] + sems[valid])))

        if panel_lows:
            ax.set_ylim(*_padded_score_limits(min(panel_lows), max(panel_highs)))
        else:
            ax.set_ylim(0.0, 1.0)

        t1_leader = _turn_leader_label(sub, first_turn, methods_sorted)
        last_leader = _turn_leader_label(sub, last_turn, methods_sorted)
        leader_bits = []
        if t1_leader is not None:
            leader_bits.append(f"T1: {t1_leader}")
        if last_leader is not None:
            leader_bits.append(f"Last: {last_leader}")
        if leader_bits:
            ax.text(
                0.02,
                0.02,
                "\n".join(leader_bits),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=6.5,
                color="#333",
                linespacing=1.25,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "white",
                    "edgecolor": "#ccc",
                    "alpha": 0.85,
                },
                zorder=4,
            )

        ax.set_title(dimension_label(dim), fontsize=10, pad=4)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)

    for j in range(last_i + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=12)
    fig.supxlabel("Turn index (n = conversations with that turn)", fontsize=9)
    fig.supylabel(
        "Mean score  ·  dodged error bars = ±1 SEM across conversations",
        fontsize=9,
    )
    # Use the full figure width for the facet grid. Place the legend just below
    # the axes; savefig(bbox_inches="tight") includes it without a right margin.
    # Prefer fewer columns when labels are long so the legend does not force
    # extra horizontal padding around the facet grid.
    fig.tight_layout()
    if handles:
        max_label_len = max(len(label) for label in labels)
        ncol = 2 if max_label_len > 24 else min(len(handles), 3)
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=ncol,
            fontsize=7.5,
            frameon=False,
            columnspacing=1.2,
            handlelength=2.0,
        )
    return _fig_to_data_uri(fig)


def fig_box_scores(
    matrix: pd.DataFrame,
    methods: list[str],
    title: str,
    axes: AxisConfig,
    *,
    ylabel: str,
) -> str:
    data = [matrix[m].dropna().to_numpy() for m in methods]
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(methods) + 2), 5))
    positions = np.arange(len(methods))
    parts = ax.boxplot(
        data, positions=positions, widths=0.6, patch_artist=True, showmeans=True,
    )
    for patch, method in zip(parts["boxes"], methods):
        patch.set_facecolor(method_color(method))
        patch.set_alpha(0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels([method_label(m) for m in methods], rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    limits = _box_score_limits(data, axes)
    ax.set_ylim(*limits)
    ax.set_title(title)
    _add_axis_range_note(ax, limits, axis="y")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def fig_box_composite(
    matrix: pd.DataFrame, methods: list[str], title: str, axes: AxisConfig
) -> str:
    return fig_box_scores(
        matrix,
        methods,
        title,
        axes,
        ylabel="Per-conversation mean composite score",
    )


def fig_delta_bars(df: pd.DataFrame, title: str, *, label_column: str) -> str:
    """Draw horizontal mean-delta bars with a zero reference line."""
    plot_df = df.dropna(subset=["mean_delta"]).sort_values("mean_delta", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(3, 0.42 * len(plot_df) + 1.5)))
    y_pos = np.arange(len(plot_df))
    colors = ["#55A868" if value >= 0 else "#C44E52" for value in plot_df["mean_delta"]]
    ax.barh(
        y_pos,
        plot_df["mean_delta"],
        xerr=plot_df["sem"],
        color=colors,
        capsize=3,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df[label_column])
    ax.invert_yaxis()
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("Paired mean score difference")
    ax.set_title(title)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    for y, row in enumerate(plot_df.itertuples()):
        ax.text(
            row.mean_delta,
            y + 0.28,
            f"{row.mean_delta:+.3f} (n={row.n_paired})",
            ha="left" if row.mean_delta >= 0 else "right",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def fig_pairwise_heatmap(rate: pd.DataFrame, methods: list[str], title: str) -> str:
    n = len(methods)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2, 1.1 * n + 2))
    matrix = rate.reindex(index=methods, columns=methods).to_numpy(dtype=float)
    im = ax.imshow(matrix, cmap="coolwarm", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels([method_label(m) for m in methods], rotation=45, ha="right")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([method_label(m) for m in methods])
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            text = f"{value:.2f}" if not math.isnan(value) else "-"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Row's win rate vs. column")
    ax.set_title(title)
    fig.tight_layout()
    return _fig_to_data_uri(fig)


# ---------------------------------------------------------------------------
# Per-level processing
# ---------------------------------------------------------------------------


@dataclass
class LevelResult:
    level: Level
    methods: list[str]
    composite_matrix: pd.DataFrame
    composite_stats: pd.DataFrame
    dimension_stats: pd.DataFrame
    dimension_pivot: pd.DataFrame
    dimension_matrices: dict[str, pd.DataFrame]
    dimension_winners: pd.DataFrame
    baseline_dimension_deltas: pd.DataFrame | None
    generated_template_deltas: dict[str, pd.DataFrame]
    win_rate_table: pd.DataFrame
    null_rate_table: pd.DataFrame
    significance_table: pd.DataFrame
    pairwise_win_rates: pd.DataFrame | None
    conversation_token_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    dimension_by_turn_stats: pd.DataFrame | None = None
    skipped_dimension_turns: list[str] = field(default_factory=list)
    dimension_by_turn_early_late_deltas: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)


def process_level(
    level: Level,
    *,
    alpha: float,
    axes: AxisConfig,
    include_dimension_breakdowns: bool,
    baseline_method: str,
    min_conversations: int = DEFAULT_MIN_CONVERSATIONS_PER_GROUP,
) -> LevelResult:
    methods = order_methods({m for rec in level.cohort for m in rec.methods})
    composite_matrix = build_composite_matrix(level.cohort, methods)
    composite_stats = compute_composite_stats(composite_matrix, methods)
    dimension_stats = compute_dimension_stats(level.cohort, methods, DIMENSION_ORDER)
    dimension_pivot = pivot_dimension_matrix(dimension_stats, methods, DIMENSION_ORDER)
    dimension_matrices = {
        dimension: build_dimension_matrix(level.cohort, methods, dimension)
        for dimension in DIMENSION_ORDER
    }
    dimension_winners = compute_dimension_winners(dimension_stats)
    baseline_dimension_deltas = None
    generated_template_deltas: dict[str, pd.DataFrame] = {}
    dimension_by_turn_stats: pd.DataFrame | None = None
    skipped_dimension_turns: list[str] = []
    dimension_by_turn_early_late_deltas: dict[str, pd.DataFrame] = {}
    if include_dimension_breakdowns:
        baseline_dimension_deltas = compute_baseline_dimension_deltas(
            level.cohort, methods, baseline_method
        )
        generated_template_deltas = compute_generated_template_deltas(level.cohort, methods)
        dimension_by_turn_stats, skipped_dimension_turns = compute_dimension_by_turn_stats(
            level.cohort,
            methods,
            DIMENSION_ORDER,
            min_conversations=min_conversations,
        )
        methods_by_overall = _methods_sorted_by_overall_mean(dimension_stats)
        for variant in ("generated", "template"):
            variant_methods = filter_methods_for_turn_chart(methods_by_overall, variant)
            dimension_by_turn_early_late_deltas[variant] = compute_early_late_dimension_deltas(
                dimension_by_turn_stats,
                variant_methods,
            )
    win_rate_table = compute_win_rate_table(level.cohort, methods)
    null_rate_table = compute_null_rate_table(level.cohort, methods, DIMENSION_ORDER)
    significance_table = compute_significance_table(composite_matrix, methods, alpha)
    pairwise_win_rates = aggregate_pairwise_win_rates(level.cohort, methods)
    conversation_token_stats = compute_conversation_token_stats(level.cohort, methods)

    figures = {
        "bar": fig_bar_composite(
            composite_stats, f"Composite Score by Method — {level.title}", axes
        ),
        "heatmap": fig_heatmap_dimensions(
            dimension_pivot, f"Rubric Dimension Scores by Method — {level.title}"
        ),
        "dimension_dots": fig_faceted_dimension_dots(
            dimension_stats,
            f"Rubric Dimension Scores by Method (mean ± SEM) — {level.title}",
        ),
        "dimension_box_facets": fig_faceted_dimension_boxes(
            dimension_matrices,
            dimension_stats,
            f"Rubric Dimension Score Distributions — {level.title}",
        ),
        "box": fig_box_composite(
            composite_matrix, methods, f"Score Distribution by Method — {level.title}", axes
        ),
    }
    if include_dimension_breakdowns:
        assert dimension_by_turn_stats is not None
        figures["dimension_by_turn_generated"] = fig_faceted_dimension_by_turn(
            dimension_by_turn_stats,
            dimension_stats,
            (
                f"Rubric Dimension Scores vs. Turn Index — Generated methods "
                f"(+ Static) — {level.title}"
            ),
            variant="generated",
        )
        figures["dimension_by_turn_template"] = fig_faceted_dimension_by_turn(
            dimension_by_turn_stats,
            dimension_stats,
            (
                f"Rubric Dimension Scores vs. Turn Index — Template methods "
                f"(+ Static) — {level.title}"
            ),
            variant="template",
        )
        figures["dimension_bars"] = {}
        figures["dimension_boxes"] = {}
        for dimension in DIMENSION_ORDER:
            dim_stats = dimension_stats[dimension_stats["dimension"] == dimension]
            label = dimension_label(dimension)
            figures["dimension_bars"][dimension] = fig_bar_scores(
                dim_stats,
                f"{label} by Method — {level.title}",
                axes,
                xlabel=f"Mean {label.lower()} score (0-1)",
                sort_by_mean=True,
            )
            figures["dimension_boxes"][dimension] = fig_box_scores(
                dimension_matrices[dimension],
                methods,
                f"{label} Distribution by Method — {level.title}",
                axes,
                ylabel=f"Per-conversation mean {label.lower()} score",
            )
        assert baseline_dimension_deltas is not None
        figures["baseline_deltas"] = {
            dimension: fig_delta_bars(
                baseline_dimension_deltas[
                    baseline_dimension_deltas["dimension"] == dimension
                ],
                (
                    f"{dimension_label(dimension)} Deltas vs. "
                    f"{method_label(baseline_method)} — {level.title}"
                ),
                label_column="label",
            )
            for dimension in DIMENSION_ORDER
        }
        figures["generated_template_deltas"] = {
            family: fig_delta_bars(
                delta_df,
                f"{family.title()}: Generated − Template by Dimension — {level.title}",
                label_column="dimension_label",
            )
            for family, delta_df in generated_template_deltas.items()
        }
    if pairwise_win_rates is not None:
        # Use the columns actually present in pairwise_win_rates (methods with no
        # real pairwise participation are already excluded there), not the full
        # per-level `methods` list, or reindexing would reintroduce an empty
        # row/column for them.
        pairwise_methods = [m for m in methods if m in pairwise_win_rates.columns]
        figures["pairwise"] = fig_pairwise_heatmap(
            pairwise_win_rates, pairwise_methods, f"Pairwise Judge Win Rate — {level.title}"
        )

    return LevelResult(
        level=level,
        methods=methods,
        composite_matrix=composite_matrix,
        composite_stats=composite_stats,
        dimension_stats=dimension_stats,
        dimension_pivot=dimension_pivot,
        dimension_matrices=dimension_matrices,
        dimension_winners=dimension_winners,
        baseline_dimension_deltas=baseline_dimension_deltas,
        generated_template_deltas=generated_template_deltas,
        win_rate_table=win_rate_table,
        null_rate_table=null_rate_table,
        significance_table=significance_table,
        pairwise_win_rates=pairwise_win_rates,
        conversation_token_stats=conversation_token_stats,
        dimension_by_turn_stats=dimension_by_turn_stats,
        skipped_dimension_turns=skipped_dimension_turns,
        dimension_by_turn_early_late_deltas=dimension_by_turn_early_late_deltas,
        figures=figures,
    )


# ---------------------------------------------------------------------------
# Saving underlying data (CSV + JSON per figure/table)
# ---------------------------------------------------------------------------


def _save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    df.to_json(out_dir / f"{name}.json", orient="records", indent=2)


def save_level_tables(level_result: LevelResult, tables_root: Path) -> None:
    out_dir = tables_root / level_result.level.key
    _save_table(level_result.composite_matrix, out_dir, "composite_matrix_per_conversation")
    _save_table(level_result.composite_stats, out_dir, "composite_stats")
    _save_table(level_result.dimension_stats, out_dir, "dimension_stats")
    _save_table(
        level_result.dimension_pivot.reset_index().rename(columns={"dimension": "dimension"}),
        out_dir,
        "dimension_pivot",
    )
    _save_table(level_result.dimension_winners, out_dir, "dimension_winners")
    for dimension, matrix in level_result.dimension_matrices.items():
        _save_table(matrix, out_dir / "dimension_distributions", dimension)
    if level_result.baseline_dimension_deltas is not None:
        _save_table(
            level_result.baseline_dimension_deltas,
            out_dir,
            "baseline_dimension_deltas",
        )
    for family, delta_df in level_result.generated_template_deltas.items():
        _save_table(
            delta_df,
            out_dir / "generated_template_deltas",
            family,
        )
    _save_table(level_result.win_rate_table, out_dir, "win_rate_table")
    _save_table(level_result.null_rate_table, out_dir, "judge_data_quality")
    if not level_result.conversation_token_stats.empty:
        _save_table(level_result.conversation_token_stats, out_dir, "conversation_token_stats")
    _save_table(level_result.significance_table, out_dir, "significance_tests")
    if level_result.pairwise_win_rates is not None:
        _save_table(
            level_result.pairwise_win_rates.reset_index().rename(columns={"index": "method"}),
            out_dir,
            "pairwise_win_rates",
        )
    if level_result.dimension_by_turn_stats is not None:
        _save_table(level_result.dimension_by_turn_stats, out_dir, "dimension_by_turn_stats")
    for variant, delta_df in level_result.dimension_by_turn_early_late_deltas.items():
        _save_table(
            delta_df,
            out_dir / "dimension_by_turn_early_late_deltas",
            variant,
        )


# ---------------------------------------------------------------------------
# Key findings (auto-generated highlights)
# ---------------------------------------------------------------------------


def build_key_findings(overall: LevelResult) -> list[str]:
    findings: list[str] = []
    stats = overall.composite_stats.dropna(subset=["mean_score"])
    if stats.empty:
        return ["No composite scores were available to summarize."]

    best = stats.iloc[0]
    worst = stats.iloc[-1]
    findings.append(
        f"Best-performing method overall: <strong>{escape(best['label'])}</strong> "
        f"(mean composite score {best['mean_score']:.3f} ± {best['sem']:.3f} SEM, "
        f"n={int(best['n_conversations'])} conversations)."
    )
    if worst["method"] != best["method"]:
        findings.append(
            f"Lowest-performing method overall: <strong>{escape(worst['label'])}</strong> "
            f"(mean composite score {worst['mean_score']:.3f} ± {worst['sem']:.3f} SEM)."
        )

    by_method = stats.set_index("method")["mean_score"]
    deltas = []
    for family in _GENERATED_TEMPLATE_FAMILIES:
        generated = f"{family}_persona_and_history"
        template = f"{family}_persona_and_history_template"
        if generated in by_method.index and template in by_method.index:
            deltas.append((family, by_method[generated] - by_method[template]))
    if deltas:
        avg_delta = float(np.mean([d for _, d in deltas]))
        direction = "outperform" if avg_delta > 0 else "underperform"
        findings.append(
            f"On average across the {len(deltas)} generated/template pairs, LLM-generated "
            f"persona summaries {direction} their fixed-template counterparts by "
            f"{abs(avg_delta):.3f} composite-score points "
            f"({', '.join(f'{f}: {d:+.3f}' for f, d in deltas)})."
        )

    sig = overall.significance_table
    n_sig = int(sig["significant"].sum()) if "significant" in sig else 0
    n_total = len(sig)
    findings.append(
        f"{n_sig} of {n_total} pairwise method comparisons are statistically significant "
        f"after Holm-Bonferroni correction (paired Wilcoxon signed-rank, α=0.05)."
    )
    return findings


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------


_CSS = """
body { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; margin: 0; color: #1a1a1a; background: #fafafa; }
.container { max-width: 1200px; margin: 0 auto; padding: 24px 32px 80px; }
header.report-header { background: #1f2d3d; color: white; padding: 32px; }
header.report-header h1 { margin: 0 0 8px; font-size: 1.8em; }
header.report-header p { margin: 2px 0; color: #cbd5e1; font-size: 0.92em; }
nav.toc { background: white; border: 1px solid #e2e2e2; border-radius: 8px; padding: 16px 20px; margin: 24px 0; }
nav.toc ul { margin: 6px 0; padding-left: 20px; }
nav.toc a { color: #1f5fa8; text-decoration: none; }
nav.toc a:hover { text-decoration: underline; }
section.level { background: white; border: 1px solid #e2e2e2; border-radius: 8px; padding: 24px 28px; margin: 28px 0; }
section.level h2 { border-bottom: 2px solid #1f5fa8; padding-bottom: 8px; }
h3.subhead { margin-top: 32px; color: #1f2d3d; }
h4.subhead { margin-top: 20px; margin-bottom: 8px; color: #334455; font-size: 1.05rem; }
.figure-block { text-align: center; margin: 16px 0; }
.figure-block img { max-width: 100%; border: 1px solid #e2e2e2; border-radius: 4px; }
.chart-details { border: 1px solid #d8dee6; border-radius: 6px; margin: 10px 0; background: #fcfdff; }
.chart-details summary { cursor: pointer; padding: 10px 14px; font-weight: 600; color: #1f2d3d; }
.chart-details[open] summary { border-bottom: 1px solid #d8dee6; }
.chart-details .details-body { padding: 4px 14px 14px; }
.interp { background: #f0f4f8; border-left: 4px solid #1f5fa8; padding: 10px 16px; margin: 10px 0; font-size: 0.92em; color: #333; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 0.85em; }
table th, table td { border: 1px solid #ddd; padding: 5px 8px; text-align: right; }
table th { background: #1f2d3d; color: white; position: sticky; top: 0; }
table td:first-child, table th:first-child { text-align: left; }
.table-scroll { overflow-x: auto; max-height: 480px; overflow-y: auto; }
.metadata-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 16px 0; }
.metadata-card { background: #f7f9fb; border: 1px solid #e2e2e2; border-radius: 6px; padding: 10px 14px; }
.metadata-card .label { font-size: 0.75em; color: #666; text-transform: uppercase; letter-spacing: 0.03em; }
.metadata-card .value { font-size: 1.05em; font-weight: 600; margin-top: 2px; }
.key-findings { background: #eef7ee; border: 1px solid #bfe3bf; border-radius: 8px; padding: 16px 20px; margin: 24px 0; }
.key-findings li { margin: 6px 0; }
.badge-warn { display: inline-block; background: #fff3cd; border: 1px solid #ffe69c; color: #664d03; padding: 8px 12px; border-radius: 6px; font-size: 0.85em; margin: 6px 0; }
.footer-note { color: #888; font-size: 0.8em; margin-top: 40px; border-top: 1px solid #e2e2e2; padding-top: 16px; }
"""

_INTERPRETATION = {
    "bar": (
        "Bar length is the mean composite rubric score for that method, averaged first "
        "within each conversation and then across conversations (so long conversations "
        "don't dominate). Error bars show ±1 standard error of the mean (SEM) across "
        "conversations — a narrower bar with fewer error indicates a more precisely "
        "estimated method mean, not necessarily a better one. Compare against the "
        "statistical significance table below before concluding one method is truly better."
    ),
    "heatmap": (
        "Each cell is the mean score (0-1) for one rubric dimension, for one method, "
        "averaged per-conversation then across conversations; darker green is better, "
        "red is worse. 'N/A' means no conversation produced a non-null score for that "
        "dimension/method pair (e.g. preference_alignment is null when the user profile "
        "states no explicit preferences — this is expected, not a judge failure)."
    ),
    "dimension_dots": (
        "Each panel is one rubric dimension. Points are per-method means (averaged "
        "per-conversation then across conversations); horizontal whiskers show ±1 SEM. "
        "Methods are ordered by overall mean across dimensions (high to low). Misleading "
        "Static is omitted from this chart only so the remaining methods are easier to "
        "compare. Each panel auto-zooms its x-axis around the observed mean±SEM range "
        "(still within the rubric's 0–1 scale)."
    ),
    "dimension_box_facets": (
        "Each panel is one rubric dimension. Boxes show the distribution of "
        "per-conversation mean scores (IQR box, 1.5×IQR whiskers, outliers as points; "
        "the triangle marks the mean). Method order and Misleading Static exclusion "
        "match the mean±SEM overview above. Each panel always auto-zooms its x-axis "
        "around box-plot whiskers (independent of --zoom-axes)."
    ),
    "dimension_by_turn": (
        "Two figures split generated and template persona methods; both include Static "
        "(and Static Only when present). Misleading Static is omitted. Each panel is one "
        "rubric dimension. Lines show that dimension's mean score at each absolute turn "
        "index; capped error bars are ±1 SEM across conversations that include that turn, "
        "with a small per-method x-offset (dodge) so overlapping series stay readable. "
        "X-tick labels show the turn-level cohort n. Later turns draw only from longer "
        "conversations. Panel annotations name the turn-1 and last-turn leaders (ties "
        "break by overall mean order). Methods are ordered by overall mean across "
        "dimensions (high to low). Each panel auto-zooms its y-axis around the observed "
        "mean±SEM range. Turns with fewer than --min-conversations-per-group contributing "
        "conversations are skipped. The early→late Δ tables report last-turn mean minus "
        "first-turn mean for each method × dimension (with separate n at each end)."
    ),
    "dimension_by_turn_delta": (
        "Δ = mean score at the last retained turn minus mean score at the first retained "
        "turn for that method and dimension. Positive values mean the method scored higher "
        "at later turns; negative values mean it scored lower. n_first and n_last are the "
        "conversation counts at those turns (often declining), so treat late-turn changes "
        "cautiously when n_last is small."
    ),
    "dimension_bar": (
        "Each chart isolates one rubric dimension and sorts methods by mean score. "
        "Error bars show ±1 SEM across conversations, and n is always shown because "
        "nullable dimensions can have different sample sizes."
    ),
    "dimension_box": (
        "Each chart shows the per-conversation score distribution for one dimension. "
        "When automatic zoom is enabled, limits are based on box-plot quartiles and "
        "whiskers; extreme outliers may fall outside the displayed range."
    ),
    "dimension_winners": (
        "For each dimension, this table identifies the highest-scoring method and the "
        "unadjusted margin over the runner-up. It is descriptive, not a significance test."
    ),
    "baseline_delta": (
        "Values are paired per-conversation mean differences from the selected baseline. "
        "Positive values favor the method; negative values favor the baseline. Error bars "
        "show ±1 SEM of the paired differences."
    ),
    "generated_template": (
        "Each family chart shows generated-persona score minus fixed-template score, "
        "paired by conversation. Positive values favor generated summaries; negative "
        "values favor templates. Error bars show ±1 SEM."
    ),
    "box": (
        "Each box shows the distribution (median, IQR, whiskers, and outliers) of "
        "per-conversation mean composite scores for that method; the triangle marks the "
        "mean. Wide boxes indicate the method's performance is inconsistent across "
        "conversations even if its average (bar chart) looks competitive."
    ),
    "significance": (
        "Paired Wilcoxon signed-rank tests compare two methods using only conversations "
        "where both were evaluated (paired by conversation). Because many pairs are "
        "tested at once, raw p-values are Holm-Bonferroni corrected (p_adj) to control the "
        "false-positive rate; use p_adj, not p_value, to judge significance. Comparisons "
        "flagged low_power (n < 6 paired conversations) should be treated as suggestive only."
    ),
    "win_rate": (
        "For each conversation, every method's answers are ranked 1 (best) through k "
        "(worst) at each turn by the rubric judge's composite score; rank_N_rate is the "
        "average fraction of turns a method finished in rank N, averaged per-conversation "
        "then across conversations. mean_rank summarizes overall standing (lower is better) "
        "and is more robust to score-scale differences than the raw composite score."
    ),
    "null_rate": (
        "null_rate is the fraction of judge calls for that method/dimension that returned "
        "no numeric score. This is expected behavior (not a defect) for the nullable "
        "preference_alignment dimension when a user profile states no preferences. "
        "parse_error_rate is the fraction where the judge's raw output could not be parsed "
        "as valid JSON — a high parse_error_rate indicates judge-model reliability issues "
        "rather than anything about the system prompting method itself."
    ),
    "pairwise": (
        "Cell (row, column) is the fraction of head-to-head pairwise judge comparisons "
        "the row method won against the column method (0.5 = even; ties count as half a "
        "win each). This is an independent corroboration of the rubric-based ranking above "
        "— large disagreements between the two judging approaches are worth investigating."
    ),
}


def _df_to_html(df: pd.DataFrame, *, float_cols: list[str] | None = None) -> str:
    styled = df.copy()
    if float_cols:
        for col in float_cols:
            if col in styled:
                styled[col] = styled[col].map(lambda v: "-" if pd.isna(v) else f"{v:.4f}")
    return styled.to_html(index=False, classes="data-table", border=0, na_rep="-")


def render_level_section(level_result: LevelResult) -> str:
    lvl = level_result.level
    parts: list[str] = [f'<section class="level" id="{escape(lvl.key)}">']
    parts.append(f"<h2>{escape(lvl.title)}</h2>")
    parts.append(f"<p>{escape(lvl.description)}</p>")
    if not level_result.conversation_token_stats.empty:
        parts.append(
            '<h3 class="subhead">Total Tokens per Conversation by Method</h3>'
            f'<div class="interp">Approximate total tokens (tiktoken {escape(_TOKEN_ENCODING_NAME)}) '
            "consumed per conversation under each method — that method's system prompt "
            "plus every evaluated turn's query and generated response, summed across "
            "turns.</div>"
        )
        parts.append('<div class="table-scroll">')
        parts.append(
            _df_to_html(
                level_result.conversation_token_stats.drop(columns=["method"]),
                float_cols=["mean_tokens", "min_tokens", "max_tokens"],
            )
        )
        parts.append("</div>")

    parts.append('<h3 class="subhead">Average Performance by Method</h3>')
    parts.append(f'<div class="figure-block"><img src="{level_result.figures["bar"]}" alt="Bar chart"></div>')
    parts.append(f'<div class="interp">{_INTERPRETATION["bar"]}</div>')
    parts.append('<div class="table-scroll">')
    parts.append(_df_to_html(level_result.composite_stats, float_cols=["mean_score", "sem", "std"]))
    parts.append("</div>")

    parts.append('<h3 class="subhead">Rubric Dimension Heat Map</h3>')
    parts.append(f'<div class="figure-block"><img src="{level_result.figures["heatmap"]}" alt="Heatmap"></div>')
    parts.append(f'<div class="interp">{_INTERPRETATION["heatmap"]}</div>')

    parts.append('<h3 class="subhead">Rubric Dimension Scores (mean ± SEM)</h3>')
    parts.append(
        f'<div class="figure-block"><img src="{level_result.figures["dimension_dots"]}" '
        f'alt="Faceted dimension mean SEM plot"></div>'
    )
    parts.append(f'<div class="interp">{_INTERPRETATION["dimension_dots"]}</div>')

    parts.append('<h3 class="subhead">Rubric Dimension Score Distributions</h3>')
    parts.append(
        f'<div class="figure-block"><img src="{level_result.figures["dimension_box_facets"]}" '
        f'alt="Faceted dimension score distribution box plots"></div>'
    )
    parts.append(f'<div class="interp">{_INTERPRETATION["dimension_box_facets"]}</div>')

    if (
        "dimension_by_turn_generated" in level_result.figures
        or "dimension_by_turn_template" in level_result.figures
    ):
        parts.append('<h3 class="subhead">Rubric Dimension Scores vs. Turn Index</h3>')
        if level_result.skipped_dimension_turns:
            parts.append(
                f'<div class="badge-warn">⚠ Skipped turn index(es) with too few '
                f'conversations (below --min-conversations-per-group): '
                f'{escape(", ".join(level_result.skipped_dimension_turns))}</div>'
            )
        if "dimension_by_turn_generated" in level_result.figures:
            parts.append('<h4 class="subhead">Generated methods (+ Static)</h4>')
            parts.append(
                f'<div class="figure-block">'
                f'<img src="{level_result.figures["dimension_by_turn_generated"]}" '
                f'alt="Faceted dimension scores versus turn index (generated methods)"></div>'
            )
            generated_deltas = level_result.dimension_by_turn_early_late_deltas.get(
                "generated"
            )
            if generated_deltas is not None and not generated_deltas.empty:
                parts.append(
                    '<h4 class="subhead">Early → Late Δ (Generated + Static)</h4>'
                )
                parts.append(f'<div class="interp">{_INTERPRETATION["dimension_by_turn_delta"]}</div>')
                parts.append('<div class="table-scroll">')
                parts.append(
                    _df_to_html(
                        generated_deltas.drop(columns=["dimension", "method"]),
                        float_cols=["mean_first", "mean_last", "delta"],
                    )
                )
                parts.append("</div>")
        if "dimension_by_turn_template" in level_result.figures:
            parts.append('<h4 class="subhead">Template methods (+ Static)</h4>')
            parts.append(
                f'<div class="figure-block">'
                f'<img src="{level_result.figures["dimension_by_turn_template"]}" '
                f'alt="Faceted dimension scores versus turn index (template methods)"></div>'
            )
            template_deltas = level_result.dimension_by_turn_early_late_deltas.get(
                "template"
            )
            if template_deltas is not None and not template_deltas.empty:
                parts.append(
                    '<h4 class="subhead">Early → Late Δ (Template + Static)</h4>'
                )
                parts.append(f'<div class="interp">{_INTERPRETATION["dimension_by_turn_delta"]}</div>')
                parts.append('<div class="table-scroll">')
                parts.append(
                    _df_to_html(
                        template_deltas.drop(columns=["dimension", "method"]),
                        float_cols=["mean_first", "mean_last", "delta"],
                    )
                )
                parts.append("</div>")
        parts.append(f'<div class="interp">{_INTERPRETATION["dimension_by_turn"]}</div>')

    parts.append('<h3 class="subhead">Dimension Winners</h3>')
    parts.append(f'<div class="interp">{_INTERPRETATION["dimension_winners"]}</div>')
    parts.append('<div class="table-scroll">')
    winners_display = level_result.dimension_winners.drop(
        columns=["dimension", "winner", "runner_up"]
    )
    parts.append(
        _df_to_html(
            winners_display,
            float_cols=["winner_mean", "runner_up_mean", "margin"],
        )
    )
    parts.append("</div>")

    if "dimension_bars" in level_result.figures:
        parts.append('<h3 class="subhead">Per-Dimension Performance</h3>')
        parts.append(f'<div class="interp">{_INTERPRETATION["dimension_bar"]}</div>')
        for dimension in DIMENSION_ORDER:
            label = dimension_label(dimension)
            parts.append('<details class="chart-details">')
            parts.append(f"<summary>{escape(label)}</summary>")
            parts.append('<div class="details-body">')
            parts.append(
                f'<div class="figure-block"><img src="'
                f'{level_result.figures["dimension_bars"][dimension]}" '
                f'alt="{escape(label)} bar chart"></div>'
            )
            parts.append("</div></details>")

        parts.append('<h3 class="subhead">Per-Dimension Score Distributions</h3>')
        parts.append(f'<div class="interp">{_INTERPRETATION["dimension_box"]}</div>')
        for dimension in DIMENSION_ORDER:
            label = dimension_label(dimension)
            parts.append('<details class="chart-details">')
            parts.append(f"<summary>{escape(label)}</summary>")
            parts.append('<div class="details-body">')
            parts.append(
                f'<div class="figure-block"><img src="'
                f'{level_result.figures["dimension_boxes"][dimension]}" '
                f'alt="{escape(label)} box plot"></div>'
            )
            parts.append("</div></details>")

        baseline_deltas = level_result.baseline_dimension_deltas
        assert baseline_deltas is not None
        baseline_label = (
            baseline_deltas["baseline_label"].iloc[0]
            if not baseline_deltas.empty
            else "baseline"
        )
        parts.append(
            f'<h3 class="subhead">Dimension Deltas vs. {escape(str(baseline_label))}</h3>'
        )
        parts.append(f'<div class="interp">{_INTERPRETATION["baseline_delta"]}</div>')
        for dimension in DIMENSION_ORDER:
            label = dimension_label(dimension)
            parts.append('<details class="chart-details">')
            parts.append(f"<summary>{escape(label)}</summary>")
            parts.append('<div class="details-body">')
            parts.append(
                f'<div class="figure-block"><img src="'
                f'{level_result.figures["baseline_deltas"][dimension]}" '
                f'alt="{escape(label)} baseline deltas"></div>'
            )
            parts.append("</div></details>")

        if level_result.figures["generated_template_deltas"]:
            parts.append('<h3 class="subhead">Generated vs. Template Deltas</h3>')
            parts.append(f'<div class="interp">{_INTERPRETATION["generated_template"]}</div>')
            for family, image in level_result.figures["generated_template_deltas"].items():
                parts.append('<details class="chart-details">')
                parts.append(f"<summary>{escape(family.title())}</summary>")
                parts.append('<div class="details-body">')
                parts.append(
                    f'<div class="figure-block"><img src="{image}" '
                    f'alt="{escape(family)} generated versus template deltas"></div>'
                )
                parts.append("</div></details>")

    parts.append('<h3 class="subhead">Score Distributions</h3>')
    parts.append(f'<div class="figure-block"><img src="{level_result.figures["box"]}" alt="Box plot"></div>')
    parts.append(f'<div class="interp">{_INTERPRETATION["box"]}</div>')

    parts.append('<h3 class="subhead">Statistical Significance (Pairwise, Holm-Corrected)</h3>')
    parts.append(f'<div class="interp">{_INTERPRETATION["significance"]}</div>')
    parts.append('<div class="table-scroll">')
    sig_display = level_result.significance_table.copy()
    sig_display = sig_display[[
        "label_a", "label_b", "n_paired", "mean_a", "mean_b", "mean_diff",
        "p_value", "p_adj", "significant", "low_power",
    ]]
    parts.append(_df_to_html(sig_display, float_cols=["mean_a", "mean_b", "mean_diff", "p_value", "p_adj"]))
    parts.append("</div>")

    parts.append('<h3 class="subhead">Ranking / Win-Rate Table</h3>')
    parts.append(f'<div class="interp">{_INTERPRETATION["win_rate"]}</div>')
    parts.append('<div class="table-scroll">')
    win_display = level_result.win_rate_table.drop(columns=["method"])
    rank_cols = [c for c in win_display.columns if c.startswith("rank_") or c == "mean_rank"]
    parts.append(_df_to_html(win_display, float_cols=rank_cols))
    parts.append("</div>")

    parts.append('<h3 class="subhead">Judge Data-Quality Diagnostics</h3>')
    parts.append(f'<div class="interp">{_INTERPRETATION["null_rate"]}</div>')
    parts.append('<div class="table-scroll">')
    null_display = level_result.null_rate_table.drop(columns=["method", "dimension"])
    parts.append(_df_to_html(null_display, float_cols=["null_rate", "parse_error_rate"]))
    parts.append("</div>")

    if level_result.pairwise_win_rates is not None:
        parts.append('<h3 class="subhead">Pairwise Judge Win Rates</h3>')
        parts.append(f'<div class="figure-block"><img src="{level_result.figures["pairwise"]}" alt="Pairwise heatmap"></div>')
        parts.append(f'<div class="interp">{_INTERPRETATION["pairwise"]}</div>')

    parts.append("</section>")
    return "\n".join(parts)


def render_metadata_section(metadata: dict[str, Any]) -> str:
    cards = []
    simple_fields = [
        ("Generated", metadata["generated_at"]),
        ("Input files aggregated", metadata["n_files"]),
        ("Conversations analyzed", metadata["n_conversations"]),
        ("Datasets included", ", ".join(metadata["datasets"]) or "unknown"),
        ("Conversation lengths (turns)", ", ".join(str(x) for x in metadata["conversation_lengths"])),
        ("Methods evaluated", metadata["n_methods"]),
        ("Judge model(s)", ", ".join(metadata["judge_models"]) or "unknown"),
        ("Generation model(s)", ", ".join(metadata["generation_models"]) or "unknown"),
        ("Judge mode(s)", ", ".join(metadata["judge_modes"]) or "unknown"),
        ("Score axis mode", metadata["score_axis_mode"]),
        ("Dimension delta baseline", method_label(metadata["baseline_method"])),
        ("Selection mode", metadata["selection_mode"]),
    ]
    for label, value in simple_fields:
        cards.append(
            f'<div class="metadata-card"><div class="label">{escape(str(label))}</div>'
            f'<div class="value">{escape(str(value))}</div></div>'
        )
    html = ['<div class="metadata-grid">'] + cards + ["</div>"]

    if metadata["conversation_token_stats_by_length"]:
        html.append(
            '<h3 class="subhead">Total Tokens per Conversation by Method, by Conversation Length '
            "(approx. tokens)</h3>"
            '<div class="interp">System prompt + queries + generated responses, summed across '
            "a conversation's turns, per method.</div>"
        )
        for length_title, rows in metadata["conversation_token_stats_by_length"].items():
            rows_html = "\n".join(
                f"<tr><td>{escape(str(row['label']))}</td><td>{row['n_conversations']}</td>"
                f"<td>{row['mean_tokens']:.1f}</td><td>{row['min_tokens']:.0f}</td>"
                f"<td>{row['max_tokens']:.0f}</td></tr>"
                for row in rows
            )
            html.append(
                f'<h4 class="subhead">{escape(str(length_title))}</h4>'
                '<div class="table-scroll"><table class="data-table">'
                "<thead><tr><th>Method</th><th>n conversations</th>"
                "<th>Mean total tokens</th><th>Min total tokens</th><th>Max total tokens</th></tr></thead>"
                f"<tbody>{rows_html}</tbody></table></div>"
            )

    if metadata["static_only_methods"]:
        labels = ", ".join(method_label(m) for m in metadata["static_only_methods"])
        html.append(
            f'<div class="badge-warn">ℹ Includes static_only baseline(s) not present in the '
            f"personalized-method runs: {escape(labels)}. Their per-conversation scores were "
            "truncated to match the paired personalized run's evaluated turn count where "
            "applicable.</div>"
        )
    if metadata["mixed_config_warning"]:
        html.append(f'<div class="badge-warn">⚠ {escape(metadata["mixed_config_warning"])}</div>')
    for group, entries in metadata["skipped_groups"].items():
        if entries:
            html.append(
                f'<div class="badge-warn">⚠ Skipped {escape(group)} group(s) with too few '
                f'conversations (below --min-conversations-per-group): {escape(", ".join(entries))}</div>'
            )
    return "\n".join(html)


def build_html_report(
    level_results: list[LevelResult],
    metadata: dict[str, Any],
    key_findings: list[str],
) -> str:
    toc_items = "\n".join(
        f'<li><a href="#{escape(lr.level.key)}">{escape(lr.level.title)}</a></li>'
        for lr in level_results
    )
    findings_html = "\n".join(f"<li>{f}</li>" for f in key_findings)
    sections_html = "\n".join(render_level_section(lr) for lr in level_results)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Biomedical Persona Eval — Analysis Report</title>
<style>{_CSS}</style>
</head>
<body>
<header class="report-header">
  <h1>Biomedical Persona-History System Prompt Evaluation — Analysis Report</h1>
  <p>Generated {escape(metadata["generated_at"])}</p>
  <p>{metadata["n_conversations"]} conversations · {metadata["n_methods"]} methods · {escape(metadata["selection_mode"])}</p>
</header>
<div class="container">

  <h2>Run Metadata</h2>
  {render_metadata_section(metadata)}

  <div class="key-findings">
    <h3>Key Findings</h3>
    <ul>{findings_html}</ul>
  </div>

  <nav class="toc">
    <strong>Contents</strong>
    <ul>{toc_items}</ul>
  </nav>

  {sections_html}

  <div class="footer-note">
    Generated by <code>spikes/biomedical_persona_eval_analysis.py</code>.
    Aggregation unit: per-conversation means, weighted equally regardless of turn count.
    Error bars: standard error of the mean (SEM) across conversations.
  </div>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Metadata assembly
# ---------------------------------------------------------------------------


def build_metadata(
    records: list[ConversationRecord],
    files: list[Path],
    *,
    explicit_dir: bool,
    skipped_groups: dict[str, list[str]],
    axis_config: AxisConfig,
    baseline_method: str,
    level_results: list[LevelResult] | None = None,
) -> dict[str, Any]:
    configs = [rec.config for rec in records]
    signatures = {_config_signature(c) for c in configs}
    mixed_warning = None
    if explicit_dir and len(signatures) > 1:
        mixed_warning = (
            f"Aggregated files span {len(signatures)} distinct run configurations "
            "(different model/judge/judge_mode settings). Results below are pooled "
            "across all of them; treat comparisons with care."
        )

    datasets = sorted({rec.dataset for rec in records})
    lengths = sorted({rec.num_turns for rec in records})
    methods = sorted({m for rec in records for m in rec.methods})
    judge_models = sorted({c.get("judge_model", "?") for c in configs})
    generation_models = sorted({c.get("model", "?") for c in configs})
    judge_modes = sorted({c.get("judge_mode", "?") for c in configs})
    static_only_methods = sorted(m for m in methods if is_static_only_method(m))

    conversation_token_stats_by_length: dict[str, list[dict[str, Any]]] = {}
    for lr in level_results or []:
        if not lr.level.key.startswith("length_") or lr.conversation_token_stats.empty:
            continue
        conversation_token_stats_by_length[lr.level.title] = [
            {
                "method": row["method"],
                "label": row["label"],
                "n_conversations": int(row["n_conversations"]),
                "mean_tokens": row["mean_tokens"],
                "min_tokens": row["min_tokens"],
                "max_tokens": row["max_tokens"],
            }
            for row in lr.conversation_token_stats.to_dict("records")
        ]

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(files),
        "n_conversations": len(records),
        "datasets": datasets,
        "conversation_lengths": lengths,
        "n_methods": len(methods),
        "methods": order_methods(methods),
        "judge_models": judge_models,
        "generation_models": generation_models,
        "judge_modes": judge_modes,
        "selection_mode": (
            "explicit --results-dir aggregation" if explicit_dir else "most recent evaluation run"
        ),
        "score_axis_mode": (
            "automatic zoom"
            if axis_config.auto_zoom
            else f"fixed {axis_config.minimum:g}–{axis_config.maximum:g}"
        ),
        "baseline_method": baseline_method,
        "mixed_config_warning": mixed_warning,
        "skipped_groups": skipped_groups,
        "static_only_methods": static_only_methods,
        "conversation_token_stats_by_length": conversation_token_stats_by_length,
        "source_files": [str(p) for p in files],
    }


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a comprehensive HTML + CSV/JSON analysis report from "
            "biomedical_persona_eval.py result files."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        action="append",
        default=None,
        metavar="DIR",
        help=(
            "Directory to aggregate all conforming result files from (recursively, "
            "skipping dump/ and conversations/ trees). Repeat to combine runs "
            "(e.g. Hermes and Gemma eval folders); generation models are never "
            "pooled. When omitted, the most recent evaluation run in "
            f"{DEFAULT_RESULTS_DIR} is used automatically (including "
            f"{DEFAULT_RESULTS_DIR / 'evaluations'}). Any static_only run result "
            "files found are automatically included as extra, model-qualified methods."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory to write the report, figures, and tables to. Defaults to a "
            f"timestamped subdirectory under {DEFAULT_OUTPUT_ROOT}."
        ),
    )
    parser.add_argument(
        "--min-conversations-per-group",
        type=int,
        default=DEFAULT_MIN_CONVERSATIONS_PER_GROUP,
        metavar="N",
        help=(
            "Minimum number of conversations required to report a conversation-length, "
            "dataset, or absolute turn-index subgroup "
            f"(default: {DEFAULT_MIN_CONVERSATIONS_PER_GROUP})."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        metavar="ALPHA",
        help=f"Significance threshold for Holm-corrected pairwise tests (default: {DEFAULT_ALPHA}).",
    )
    parser.add_argument(
        "--axis-min",
        type=float,
        default=None,
        metavar="SCORE",
        help=(
            "Minimum displayed score on non-heat-map score axes (default: 0). "
            "Ignored when --zoom-axes is set."
        ),
    )
    parser.add_argument(
        "--axis-max",
        type=float,
        default=None,
        metavar="SCORE",
        help=(
            "Maximum displayed score on non-heat-map score axes (default: 1). "
            "Ignored when --zoom-axes is set."
        ),
    )
    parser.add_argument(
        "--zoom-axes",
        action="store_true",
        help=(
            "Automatically zoom non-heat-map score axes to the observed data. Bar limits "
            "include SEM; box-plot limits use quartiles and whiskers."
        ),
    )
    parser.add_argument(
        "--baseline-method",
        default="static",
        metavar="METHOD",
        help=(
            "Method key used for paired baseline-relative dimension charts "
            "(default: static)."
        ),
    )
    parser.add_argument(
        "--paper-only",
        action="store_true",
        help=(
            "Write only the paper report (paper.html, figures/paper, tables/paper) "
            "and skip the exploratory all-method HTML report."
        ),
    )
    parser.add_argument(
        "--no-paper-figures",
        action="store_true",
        help="Skip the paper report and write only the exploratory HTML report.",
    )
    parser.add_argument(
        "--dataset-source",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Generation input JSONL used for the paper's dataset tables. Result files "
            "keep only the retrieved-document count, so the context text is read back "
            "from here to report context token counts. Defaults to the 'input' path "
            "recorded in the result files' config, then "
            "spikes/biomedical/biomedical-reference.jsonl. When none of those resolve, "
            "the context-token columns are omitted."
        ),
    )
    parser.add_argument(
        "--freeze-model",
        default=None,
        metavar="MODEL",
        help=(
            "Generation-model id (full HuggingFace id or the trailing name) used to "
            "freeze the representative spotlight. When omitted, each model votes "
            "equally via the unweighted mean of per-model RQ1 scores."
        ),
    )
    return parser


def _resolve_freeze_model(
    value: str | None,
    model_cohorts: dict[str, list[ConversationRecord]],
) -> str | None:
    """Resolve --freeze-model to a generation-model key present in *model_cohorts*."""
    if value is None:
        return None
    if value in model_cohorts:
        return value
    matches = [
        model
        for model in model_cohorts
        if model.endswith(value) or short_model_label(model) == value
    ]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(model_cohorts) or "(none)"
    raise SystemExit(
        f"--freeze-model {value!r} did not uniquely match a generation model. "
        f"Available: {available}"
    )


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.paper_only and args.no_paper_figures:
        raise SystemExit("Cannot combine --paper-only with --no-paper-figures.")

    files, explicit_dir = resolve_input_files(args.results_dir)
    logger.info("Aggregating %d result file(s)%s.", len(files), " from --results-dir" if explicit_dir else " (most recent run)")

    records = load_records(files)
    if not records:
        raise SystemExit("No usable evaluation data found in the selected result files.")

    validate_judge_mode_compatibility(records)
    if explicit_dir:
        records = relabel_static_only_records(records)

    if args.zoom_axes and (args.axis_min is not None or args.axis_max is not None):
        logger.warning("--axis-min/--axis-max are ignored because --zoom-axes is set.")
    axis_min = 0.0 if args.axis_min is None else args.axis_min
    axis_max = 1.0 if args.axis_max is None else args.axis_max
    if not args.zoom_axes and not (0.0 <= axis_min < axis_max <= 1.0):
        raise SystemExit(
            "--axis-min and --axis-max must satisfy 0 <= axis-min < axis-max <= 1."
        )
    axis_config = AxisConfig(
        minimum=axis_min,
        maximum=axis_max,
        auto_zoom=args.zoom_axes,
    )

    model_cohorts = group_records_by_generation_model(records)
    if not model_cohorts:
        raise SystemExit("No personalized-run records found to analyze.")

    overall_methods = order_methods({m for rec in records for m in rec.methods})
    if args.baseline_method not in overall_methods:
        raise SystemExit(
            f"--baseline-method {args.baseline_method!r} was not found. "
            f"Available methods: {', '.join(overall_methods)}"
        )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_root = output_dir / "tables"

    if not args.no_paper_figures:
        try:
            from spikes.biomedical_persona_eval_paper import (
                build_paper_report,
                write_paper_report,
            )
        except ModuleNotFoundError:
            from biomedical_persona_eval_paper import (  # type: ignore
                build_paper_report,
                write_paper_report,
            )
        freeze_model = _resolve_freeze_model(args.freeze_model, model_cohorts)
        logger.info(
            "Building paper report for %d generation model(s): %s",
            len(model_cohorts),
            ", ".join(short_model_label(m) for m in model_cohorts),
        )
        paper_report = build_paper_report(
            model_cohorts,
            baseline=args.baseline_method,
            alpha=args.alpha,
            min_conversations=args.min_conversations_per_group,
            freeze_model=freeze_model,
            figure_dir=output_dir / "figures" / "paper",
            dataset_source=args.dataset_source,
        )
        paper_path = write_paper_report(paper_report, output_dir)
        print(f"Paper report written to {paper_path}")
        print(f"Paper figures written under {output_dir / 'figures' / 'paper'}/")
        print(
            "Spotlight methods: "
            + ", ".join(method_label(m) for m in paper_report.selection.spotlight)
        )

    if args.paper_only:
        return

    # Never pool generation models: same conversation_id from Hermes and Gemma
    # would otherwise be averaged together.
    level_results: list[LevelResult] = []
    skipped_groups: dict[str, list[str]] = {
        "by_length": [],
        "by_dataset": [],
        "by_turn": [],
    }
    for model, cohort in model_cohorts.items():
        levels, skipped = build_levels(
            cohort, min_conversations=args.min_conversations_per_group
        )
        prefix = short_model_label(model)
        slug = prefix.replace("/", "_").replace(" ", "_")
        multi_model = len(model_cohorts) > 1
        for index, level in enumerate(levels):
            if multi_model:
                level.key = f"{slug}_{level.key}"
                level.title = f"{prefix}: {level.title}"
            level_results.append(
                process_level(
                    level,
                    alpha=args.alpha,
                    axes=axis_config,
                    include_dimension_breakdowns=(index == 0),
                    baseline_method=args.baseline_method,
                    min_conversations=args.min_conversations_per_group,
                )
            )
        for group, entries in skipped.items():
            skipped_groups.setdefault(group, []).extend(
                f"{prefix}: {entry}" if multi_model else entry for entry in entries
            )

    metadata = build_metadata(
        records,
        files,
        explicit_dir=explicit_dir,
        skipped_groups=skipped_groups,
        axis_config=axis_config,
        baseline_method=args.baseline_method,
        level_results=level_results,
    )
    key_findings = build_key_findings(level_results[0])

    for level_result in level_results:
        save_level_tables(level_result, tables_root)

    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    html = build_html_report(level_results, metadata, key_findings)
    report_path = output_dir / "report.html"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"Analyzed {len(records)} conversation(s) across {len(level_results)} aggregation level(s).")
    print(f"Report written to {report_path}")
    print(f"Underlying tables written under {tables_root}/")


if __name__ == "__main__":
    main()
