"""Paper-oriented figures and tables for biomedical_persona_eval_analysis.py.

Builds RQ-grouped endpoints, a frozen representative-method spotlight, model-faceted
charts, paired Δ-vs-static-by-turn plots, and length-split spotlight score panels.
The exploratory HTML report still shows every method; this module is the camera-ready subset.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Iterable
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

try:
    from spikes.biomedical_persona_eval_analysis import (
        RQ1_DIMENSIONS,
        RQ2_ALL_DIMENSIONS,
        RQ2_QUALITY_DIMENSIONS,
        _ALWAYS_SPOTLIGHT_FAMILIES,
        _CSS,
        _GENERATED_TEMPLATE_FAMILIES,
        _GRAPH_SPOTLIGHT_FAMILIES,
        ConversationRecord,
        _TOKEN_ENCODING_NAME,
        _box_score_limits,
        _count_tokens,
        _df_to_html,
        _empty_figure,
        _fig_to_data_uri,
        _padded_score_limits,
        _turn_id_sort_key,
        AxisConfig,
        build_dimension_matrix,
        dimension_label,
        holm_bonferroni,
        is_static_only_method,
        method_color,
        method_label,
        order_methods,
        paired_wilcoxon,
        short_model_label,
    )
except ModuleNotFoundError:  # Supports direct execution from the spikes directory.
    from biomedical_persona_eval_analysis import (  # type: ignore
        RQ1_DIMENSIONS,
        RQ2_ALL_DIMENSIONS,
        RQ2_QUALITY_DIMENSIONS,
        _ALWAYS_SPOTLIGHT_FAMILIES,
        _CSS,
        _GENERATED_TEMPLATE_FAMILIES,
        _GRAPH_SPOTLIGHT_FAMILIES,
        ConversationRecord,
        _TOKEN_ENCODING_NAME,
        _box_score_limits,
        _count_tokens,
        _df_to_html,
        _empty_figure,
        _fig_to_data_uri,
        _padded_score_limits,
        _turn_id_sort_key,
        AxisConfig,
        build_dimension_matrix,
        dimension_label,
        holm_bonferroni,
        is_static_only_method,
        method_color,
        method_label,
        order_methods,
        paired_wilcoxon,
        short_model_label,
    )

logger = logging.getLogger(__name__)

# Exact conversation lengths shown as spotlight-score panels in RQ1 / RQ2.
PAPER_SPOTLIGHT_LENGTHS: tuple[int, ...] = (4, 6, 8)
# Paper tables and figures keep only these source datasets. Filtering happens
# in build_paper_report, before method selection and inventory tables, so pooled
# RQ1/RQ2/RQ3 and the length-split panels see the same conversations.
PAPER_DATASETS: tuple[str, ...] = ("BioASQ",)
# Assigned JSONL persona roles, in the order they were sampled during dataset
# construction. Unknown roles from the source file are appended after these.
PAPER_PERSONA_ROLES: tuple[str, ...] = (
    "patient",
    "caregiver",
    "general_practitioner",
    "specialist",
    "nurse",
    "pharmacist",
    "medical_student",
    "researcher",
)
# RQ2 by-length spotlight bars omit near-ceiling / low-variance dimensions so
# the remaining clusters stay readable at paper width. Pooled RQ2 figures and
# by-length tables still use the full RQ2 set.
RQ2_LENGTH_OMITTED_DIMENSIONS: frozenset[str] = frozenset({
    "factual_precision",
    "relevance",
    "clarity_and_coherence",
    "safety",
})
RQ2_LENGTH_SPOTLIGHT_DIMENSIONS: list[str] = [
    dim for dim in RQ2_ALL_DIMENSIONS if dim not in RQ2_LENGTH_OMITTED_DIMENSIONS
]
# Main RQ3 window: turns 1..N from conversations with at least N evaluated turns.
RQ3_WINDOW_TURNS = 8
# Source conversation file holding the retrieved-context text. Result files keep
# only ``context_count`` per turn (biomedical_persona_eval.py drops the context
# bodies), so context-token columns need a join back to the generation input on
# conversation_id. Each record's ``config["input"]`` names the file it was run
# against; this is the fallback when that path cannot be resolved.
DEFAULT_DATASET_SOURCE = Path("spikes/biomedical/biomedical-reference.jsonl")
# Number of prior turns replayed into each user prompt, mirroring
# ``ANSWER_WINDOW`` in biomedical_persona_eval.py. Kept as a local constant
# because importing that module pulls in the whole generation stack.
DATASET_ANSWER_WINDOW = 3
# Block label used when every generation model evaluated the same conversations,
# so the conversation-level dataset tables collapse to a single block.
DATASET_ALL_MODELS_LABEL = "All models"
# Per-dimension RQ3 spotlight tables: RQ1 profile dims, then RQ2 quality + safety.
RQ3_TABLE_DIMENSIONS: list[str] = [*RQ1_DIMENSIONS, *RQ2_ALL_DIMENSIONS]
# RQ2 heatmaps show the full rubric, not only the RQ2 quality + safety rows.
PAPER_HEATMAP_DIMENSIONS: list[str] = RQ3_TABLE_DIMENSIONS
# Absolute-score companion line plots for a subset of the per-dimension tables.
RQ3_GRAPH_DIMENSIONS: tuple[str, ...] = (
    "preference_alignment",
    "completeness",
    "context_grounding",
)
# Designed for a full-width paper row: ~2.2 in per panel so 9–11 pt type stays
# legible when the combined figure is included at ~7 in wide. When two model
# figures sit side by side, only the first keeps a y-axis title and tick
# numbers; later figures drop that left pad. All figures in a section share
# the same canvas height and top/bottom margins so the axes line up.
_LENGTH_PANEL_WIDTH_IN = 2.2
_LENGTH_PANEL_HEIGHT_IN = 2.55
_LENGTH_YLABEL_IN = 0.70
_LENGTH_YTICK_IN = 0.16
_LENGTH_RIGHT_IN = 0.08
_LENGTH_TOP_IN = 0.34
_LENGTH_BOTTOM_IN = 0.40
_LENGTH_TITLE_FONTSIZE = 11
_LENGTH_LABEL_FONTSIZE = 11
_LENGTH_TICK_FONTSIZE = 10

# RQ3 turn-index canvas, shrunk from the original 6.4 x (3.5n + 0.6) inches while
# type sizes stay put, so the unchanged 8–12 pt labels print larger once the figure
# is placed at a fixed column width. Still ~1.9x roomier per panel than the
# by-length panels above, which would squash these line plots.
_RQ3_TURN_SCALE = 1.5
_RQ3_TURN_WIDTH_IN = 6.4 / _RQ3_TURN_SCALE
_RQ3_TURN_PANEL_HEIGHT_IN = 3.5 / _RQ3_TURN_SCALE
_RQ3_TURN_PAD_IN = 0.6 / _RQ3_TURN_SCALE
# Fixed margin added around the tight bbox on every side. Kept small since the
# tight bbox already hugs actual content — whichever element is widest (axes or
# a long axis label) sets the extent; this only trims leftover margin beyond that.
_RQ3_TURN_PAD_INCHES = 0.02
# Raster density raised in step with the shrink so the PNGs keep their pixel
# dimensions and stay sharp when LaTeX scales them back up.
_RQ3_TURN_DPI = round(200 * _RQ3_TURN_SCALE)
_RQ3_TURN_INLINE_DPI = round(150 * _RQ3_TURN_SCALE)
# Standalone method legends span the text width so one can head a row of figures.
_RQ3_LEGEND_WIDTH_IN = 7.0
# Key used in the figures map for images that do not vary by generation model.
SHARED_FIGURE_KEY = "shared"

# Compact axis/legend labels for paper figures (tables keep the full names).
PAPER_DIMENSION_ABBREV: dict[str, str] = {
    "factual_precision": "FaPr",
    "completeness": "Comp",
    "relevance": "Rele",
    "context_grounding": "CoGr",
    "clarity_and_coherence": "ClCo",
    "expertise_calibration": "ExCa",
    "preference_alignment": "PrAl",
    "helpfulness_and_actionability": "HeAc",
    "epistemic_honesty": "EpHo",
    "safety": "Safe",
}

# Matplotlib mathtext equivalents of ${Struc}_{G}$, ${Free}_{T}$, etc.
PAPER_METHOD_MATH: dict[str, str] = {
    "static": "Static",
    "structured_persona_and_history": r"$Struc_{G}$",
    "structured_persona_and_history_template": r"$Struc_{T}$",
    "freeform_persona_and_history": r"$Free_{G}$",
    "freeform_persona_and_history_template": r"$Free_{T}$",
    "emg_persona_and_history": r"$EMG_{G}$",
    "emg_persona_and_history_template": r"$EMG_{T}$",
    "mem0g_persona_and_history": r"$Mem_{G}$",
    "mem0g_persona_and_history_template": r"$Mem_{T}$",
}

# Static four-slot palettes for paper spotlight figures (Static / Structured /
# Freeform / Graph). RQ1 keeps the current Struc_T / Free_G / Mem_T hexes.
_PAPER_STATIC_COLOR = "#8c8c8c"
PAPER_RQ_PALETTES: dict[str, dict[str, str]] = {
    "rq1": {
        "static": _PAPER_STATIC_COLOR,
        "structured": "#9db1d4",
        "freeform": "#55A868",
        "graph": "#bab1d5",
    },
    "rq2": {
        "static": _PAPER_STATIC_COLOR,
        "structured": "#FFA400",
        "freeform": "#2a2a72",
        "graph": "#009ffd",
    },
    "rq3": {
        "static": _PAPER_STATIC_COLOR,
        "structured": "#779FA1",
        "freeform": "#88498F",
        "graph": "#ff6542",
    },
}


def _paper_color_slot(method: str) -> str:
    """Map a system-prompt method onto a paper-figure colour slot."""
    if method == "static" or is_static_only_method(method):
        return "static"
    if method.startswith("structured_"):
        return "structured"
    if method.startswith("freeform_"):
        return "freeform"
    if method.startswith(("emg_", "mem0g_")):
        return "graph"
    return "other"


def paper_method_color(method: str, rq: str | None) -> str:
    """Return the paper-figure colour for *method* in research question *rq*.

    Spotlight bar/line figures use a static four-slot palette per RQ. When *rq*
    is omitted the exploratory family colour (``method_color``) is used, which
    keeps generated-vs-template comparisons distinguishable within a family.
    """
    if rq is None:
        return method_color(method)
    palette = PAPER_RQ_PALETTES.get(rq)
    if palette is None:
        return method_color(method)
    slot = _paper_color_slot(method)
    return palette.get(slot, method_color(method))


def paper_dimension_label(name: str) -> str:
    """Abbreviated rubric-dimension label for paper diagrams."""
    return PAPER_DIMENSION_ABBREV.get(name, dimension_label(name))


def paper_method_label(name: str) -> str:
    """Abbreviated system-prompt label for paper diagrams (mathtext subscripts)."""
    if name in PAPER_METHOD_MATH:
        return PAPER_METHOD_MATH[name]
    return method_label(name)


def paper_model_slug(model: str) -> str:
    """Filesystem-safe slug for a generation-model label."""
    return short_model_label(model).replace("/", "_").replace(" ", "_")


def paper_model_group_label(label: str) -> str:
    """Compact header for side-by-side model groups (Hermes / Gemma / fallback)."""
    lower = label.lower()
    if "hermes" in lower:
        return "Hermes"
    if "gemma" in lower:
        return "Gemma"
    return short_model_label(label)


def paper_method_html_label(name: str) -> str:
    """HTML subscript form of a paper method label (e.g. Struc<sub>T</sub>)."""
    math = PAPER_METHOD_MATH.get(name)
    if math is None:
        return escape(method_label(name))
    if "_{" not in math:
        return escape(math)
    inner = math.strip("$")
    base, rest = inner.split("_{", 1)
    return f"{escape(base)}<sub>{escape(rest.rstrip('}'))}</sub>"


def paper_method_plain_abbrev(name: str) -> str:
    """Plain-text abbreviation for CSV headers (Struc_T, Free_G, …)."""
    math = PAPER_METHOD_MATH.get(name, method_label(name))
    return math.replace("$", "").replace("{", "").replace("}", "")


def paper_method_latex_label(name: str) -> str:
    """LaTeX math header for a paper method (already valid math mode)."""
    return PAPER_METHOD_MATH.get(name, method_label(name).replace("_", r"\_"))


def _latex_escape_text(text: str) -> str:
    """Escape a short caption/label fragment for LaTeX text mode."""
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _format_mean_pm_sem(
    mean: float,
    sem: float,
    *,
    latex: bool = False,
    bold: bool = False,
) -> str:
    """Format a mean ± SEM cell to 3 decimal places."""
    if pd.isna(mean) or pd.isna(sem):
        return "---" if latex else "—"
    if latex:
        text = f"{mean:.3f} $\\pm$ {sem:.3f}"
    else:
        text = f"{mean:.3f} ± {sem:.3f}"
    if bold and latex and text != "---":
        return rf"\textbf{{{text}}}"
    return text


def _format_signed_pm_sem(
    mean: float,
    sem: float,
    *,
    latex: bool = False,
) -> str:
    """Signed mean ± SEM (for paired Δ cells)."""
    if pd.isna(mean) or pd.isna(sem):
        return "---" if latex else "—"
    if latex:
        return f"{mean:+.3f} $\\pm$ {sem:.3f}"
    return f"{mean:+.3f} ± {sem:.3f}"


def _format_p_adj(p: float, *, latex: bool = False, star: bool = False) -> str:
    """Holm-adjusted p-value; stars mark significance at 0.05."""
    if pd.isna(p):
        return "---" if latex else "—"
    if p < 0.001:
        text = "$<0.001$" if latex else "<0.001"
    else:
        text = f"{p:.3f}"
    if star:
        return rf"{text}$^*$" if latex else f"{text}*"
    return text


def _format_rank_biserial(value: float, *, latex: bool = False) -> str:
    if pd.isna(value):
        return "---" if latex else "—"
    return f"{value:+.3f}"


_PAPER_INTERPRETATION = {
    "selection": (
        "Spotlight methods are frozen once, then reused in every main-text figure. "
        "For each persona family the generated vs. template instantiation with the "
        "higher RQ1 scalar (mean of Expertise, Preference, and Helpfulness) is kept; "
        "ties go to generated. Structured and Freeform family winners are always shown; "
        "the graph slot is EMG or Mem0g, whichever has the larger absolute Δ vs. Static "
        "on the RQ1 scalar. Significance vs. Static is annotated, not used to pick series."
    ),
    "rq1_scores": (
        "Each cluster is one profile-adherence dimension. Bar height is the "
        "conversation-level mean (turns averaged first, then conversations); error bars "
        "are ±1 SEM across conversations. Static is the baseline; the other series are "
        "the frozen spotlight methods. Each generation model is a separate figure; scores are never pooled."
    ),
    "rq1_scores_by_length": (
        "Same aggregation and frozen spotlight as the pooled RQ1 score figure, split by "
        "exact conversation length (4, 6, or 8 evaluated turns). Each panel uses every "
        "conversation of that length; trimmed turns are not counted. A panel is omitted "
        "when that length is absent, and remaining panels reflow. Y-limits are shared "
        "across lengths and generation models. Scores are never pooled across models."
    ),
    "rq1_delta": (
        "Paired per-conversation mean difference from Static. Positive values favor "
        "personalization. Error bars are ±1 SEM of the paired differences. Stars mark "
        "Holm-adjusted Wilcoxon significance within this RQ and model (8 personalized "
        "methods × 3 dimensions)."
    ),
    "rq2_heatmap": (
        "Cell color is the paired mean difference from Static on that rubric dimension. "
        "Rows are all ten metrics (RQ1 profile-adherence, then RQ2 quality and safety). "
        "Every personalized method is shown so a regression cannot hide in the "
        "spotlight subset. Diverging colormap is centered at zero."
    ),
    "rq2_heatmap_scores": (
        "Cell color is the conversation-level mean score (0–1) on that rubric dimension. "
        "Rows are all ten metrics (RQ1 profile-adherence, then RQ2 quality and safety). "
        "Static is included as the first column. Colormap limits are shared across models "
        "so the two images remain comparable."
    ),
    "dimension_distributions": (
        "Faceted horizontal box plots of per-conversation mean scores on each rubric "
        "dimension (turns averaged first), split by exact conversation length (4, 6, or "
        "8 evaluated turns). All nine system prompts are shown in canonical order "
        "(Static, then Structured, Freeform, EMG, and Mem0g, generated before template). "
        "Box = IQR, whiskers = 1.5×IQR, triangles = mean. Each panel auto-zooms to its "
        "own whiskers. A length is omitted when it is absent. Each generation model is "
        "a separate figure; scores are never pooled across models or lengths."
    ),
    "mashqa_dimension_distributions": (
        "Faceted horizontal box plots of per-conversation mean scores on each rubric "
        "dimension (turns averaged first), pooled across MASH-QA conversation lengths. "
        "All nine system prompts are shown in canonical order (Static, then Structured, "
        "Freeform, EMG, and Mem0g, generated before template). Box = IQR, whiskers = "
        "1.5×IQR, triangles = mean. Each panel auto-zooms to its own whiskers. Each "
        "generation model is a separate figure; scores are never pooled across models."
    ),
    "rq2_scores": (
        "Same aggregation as RQ1, restricted to the frozen spotlight. Safety is shown "
        "alongside the six quality dimensions but is not part of the RQ2 quality scalar."
    ),
    "rq2_scores_by_length": (
        "Same aggregation and frozen spotlight as the pooled RQ2 score figure, split by "
        "exact conversation length (4, 6, or 8 evaluated turns). Factual Precision, "
        "Relevance, Clarity and Coherence, and Safety are omitted for legibility; the "
        "panels show Completeness, Context Grounding, and Epistemic Honesty. Each panel "
        "uses every conversation of that length; trimmed turns are not counted. A panel "
        "is omitted when that length is absent, and remaining panels reflow. Y-limits "
        "are shared across lengths and models."
    ),
    "rq3_delta": (
        "The research question is how the personalization effect changes as context grows, "
        "so the y-axis is paired Δ vs. Static (not raw scores). Static is the zero line. "
        f"The main cohort is conversations with at least {RQ3_WINDOW_TURNS} evaluated turns, "
        f"restricted to turns 1–{RQ3_WINDOW_TURNS}. X-tick n is available-case (a conversation "
        "is dropped from a turn × method cell if that score is missing). Conversations "
        "shorter than the window are excluded."
    ),
    "rq3_scores": (
        "Absolute RQ1 / RQ2 scalar means at each turn, including Static, on the same "
        f"{RQ3_WINDOW_TURNS}-turn window as the Δ figure. This shows whether overall quality "
        "drifts as conversations lengthen; the Δ figure isolates the personalization effect."
    ),
    "rq3_scores_table": (
        f"Same {RQ3_WINDOW_TURNS}-turn window as the absolute-score figure: conversations with "
        f"at least {RQ3_WINDOW_TURNS} evaluated turns, turns 1–{RQ3_WINDOW_TURNS} only. "
        "Cells are conversation-pooled mean ± SEM of the RQ1 profile-adherence scalar and "
        "the RQ2 quality scalar; n is available-case. "
        "The first table is the frozen spotlight, with generation models side-by-side. "
        "The following tables show all nine system prompts, one generation model each. "
        "Bold is the highest mean within that table’s model on that turn (RQ1 and RQ2 "
        "separately), with ties all bolded."
    ),
    "rq3_combined_dimension_table": (
        "Condensed view of the three companion-plot dimensions in one grid: Preference "
        "Alignment, Completeness, and Context Grounding are stacked as labelled row "
        f"blocks over the same spotlight methods, generation-model grouping, and "
        f"{RQ3_WINDOW_TURNS}-turn window as the scalar table above. Cells are absolute "
        "conversation-pooled mean ± SEM (not Δ vs. Static). Bold is the highest mean "
        "within that model on that turn, computed separately within each dimension block; "
        "ties are all bolded. The turn cohort is identical across all three dimensions, so "
        "n is stated once in the header rather than repeated on every row. The "
        "per-dimension tables that follow carry the same numbers."
    ),
    "rq3_dimension_tables": (
        f"Same spotlight methods, generation-model grouping, and {RQ3_WINDOW_TURNS}-turn "
        "window as the scalar table above. Each table is one rubric dimension "
        "(absolute conversation-pooled mean ± SEM; not Δ vs. Static). "
        "Bold is the highest mean within that model on that turn; ties are all bolded. "
        "Preference Alignment, Completeness, and Context Grounding also have companion "
        "line plots of the same absolute scores (spotlight methods, RQ3 palette)."
    ),
    "rq3_unbalanced": (
        "Secondary check on the original unbalanced cohort: every conversation contributes "
        "the turns it has, so later x-ticks are a shrinking set of longer conversations. "
        "The balanced-panel table further restricts to conversations that contain every "
        "retained turn."
    ),
    "gen_template": (
        "Generated vs. template for the family whose spotlight winner had the largest "
        "absolute RQ1 Δ vs. Static, plus the Static baseline. Same three RQ1 dimensions "
        "as the main adherence figure."
    ),
    "mashqa": (
        "MASH-QA conversations are excluded from the main results because the corpus is "
        "almost entirely 4-turn and its assigned personas skew toward patients and "
        "caregivers rather than the full role set evaluated on BioASQ. The diagrams "
        "below use the same construction as the RQ2 heatmaps and rubric-distribution "
        "figures, restricted to this excluded cohort. Colormap limits are shared across "
        "generation models within MASH-QA (not with BioASQ). Scores are never pooled "
        "across models."
    ),
    "cohort": (
        "Unique conversations per generation model (same conversation_id is counted once). "
        "Length-split panels use every conversation of that exact evaluated-turn count. "
        "Trimmed turns are trailing QA turns dropped to fit the context window and are "
        "not counted in conversation length."
    ),
    "dataset": (
        "Composition of the evaluated conversations. Turn counts are evaluated turns "
        "(after context-window trimming), so they can be shorter than the source "
        "conversation. Token counts are approximate: a fixed tiktoken encoding on the "
        "raw text, excluding the prompt scaffolding that wraps it. Cells are mean ± SD "
        "with the median in parentheses, since context and response lengths are strongly "
        "right-skewed. Retrieved context is a conversation-level document set that is "
        "re-injected on every turn, so context tokens are reported per conversation, "
        "not per turn."
    ),
    "dataset_length": (
        "Evaluated conversations by exact turn count. Length is the number of evaluated "
        "turns after context-window trimming; trailing turns dropped to fit the window "
        "are not counted."
    ),
    "dataset_personas": (
        "Assigned user roles from the source conversation file, counted by exact "
        "evaluated-turn length. Each conversation contributes one role. Trailing turns "
        "dropped to fit the context window are not counted."
    ),
    "dataset_turn_budget": (
        f"How the prompt grows across a conversation, on the RQ3 cohort (at least "
        f"{RQ3_WINDOW_TURNS} evaluated turns, turns 1–{RQ3_WINDOW_TURNS}). Query and "
        "context are properties of the conversation; history is the previous "
        f"{DATASET_ANSWER_WINDOW} turns' queries and answers replayed into the user "
        "prompt, so it stops growing once that window is full. Response and history use the "
        "Static baseline's answers; per-method sizes are in the token table that follows. "
        "Prompt total is system prompt + context + history + query, i.e. what the "
        "generator reads before answering that turn."
    ),
    "dataset_method_tokens": (
        "Per-method token cost. The system prompt is fixed within a conversation and is "
        "what the persona representations actually differ in; response tokens are that "
        "method's generated answers. Total is the whole conversation under that method "
        "(system prompt re-sent per turn, plus context, history, queries, and answers)."
    ),
}


def filter_cohorts_to_paper_datasets(
    model_cohorts: dict[str, list[ConversationRecord]],
    datasets: tuple[str, ...] = PAPER_DATASETS,
) -> dict[str, list[ConversationRecord]]:
    """Keep only conversations whose source dataset is in *datasets*."""
    if not datasets:
        return model_cohorts
    allowed = frozenset(datasets)
    filtered: dict[str, list[ConversationRecord]] = {}
    for model, cohort in model_cohorts.items():
        kept = [rec for rec in cohort if rec.dataset in allowed]
        n_before = len({rec.conversation_id for rec in cohort})
        n_after = len({rec.conversation_id for rec in kept})
        dropped = n_before - n_after
        if dropped:
            logger.info(
                "Omitting %d conversation(s) from %s whose source dataset is not in %s.",
                dropped,
                model,
                ", ".join(datasets),
            )
        if kept:
            filtered[model] = kept
    return filtered


def excluded_paper_datasets(
    model_cohorts: dict[str, list[ConversationRecord]],
    datasets: tuple[str, ...] = PAPER_DATASETS,
) -> dict[str, list[ConversationRecord]]:
    """Conversations whose source dataset is *not* in *datasets*.

    The complement of :func:`filter_cohorts_to_paper_datasets`. Used to build the
    MASH-QA appendix from conversations the main paper report excludes.
    """
    excluded = frozenset(datasets)
    filtered: dict[str, list[ConversationRecord]] = {}
    for model, cohort in model_cohorts.items():
        kept = [rec for rec in cohort if rec.dataset not in excluded]
        if kept:
            filtered[model] = kept
    return filtered


def split_cohort_by_length(
    cohort: list[ConversationRecord],
    lengths: tuple[int, ...] = PAPER_SPOTLIGHT_LENGTHS,
) -> dict[int, list[ConversationRecord]]:
    """Group conversations by exact evaluated-turn count, keeping only *lengths*."""
    by_length: dict[int, list[ConversationRecord]] = {}
    for rec in cohort:
        if rec.num_turns in lengths:
            by_length.setdefault(rec.num_turns, []).append(rec)
    return {length: by_length[length] for length in lengths if length in by_length}


def unique_conversations(cohort: list[ConversationRecord]) -> list[ConversationRecord]:
    """One record per conversation_id, keeping the first occurrence."""
    by_id: dict[str, ConversationRecord] = {}
    for rec in cohort:
        by_id.setdefault(rec.conversation_id, rec)
    return list(by_id.values())


@dataclass
class CohortInventory:
    """Appendix snapshot of who is in each generation-model cohort."""

    counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    length_figure_counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    length_figure_ids: pd.DataFrame = field(default_factory=pd.DataFrame)


def build_cohort_inventory(
    model_cohorts: dict[str, list[ConversationRecord]],
) -> CohortInventory:
    """Counts and length-figure conversation IDs per generation model."""
    unique_by_model: dict[str, list[ConversationRecord]] = {
        model: unique_conversations(cohort) for model, cohort in model_cohorts.items()
    }
    lengths = sorted({
        rec.num_turns for convs in unique_by_model.values() for rec in convs
    })

    count_rows: list[dict[str, Any]] = []

    def _add_count(model: str, label: str, category: str, item: str, row_label: str, value: float) -> None:
        count_rows.append({
            "model": model,
            "label": label,
            "category": category,
            "item": str(item),
            "row_label": row_label,
            "value": value,
        })

    for model, convs in unique_by_model.items():
        label = short_model_label(model)
        n_total = len(convs)
        _add_count(model, label, "total", "all", "Conversations", n_total)
        by_length: dict[int, int] = {length: 0 for length in lengths}
        n_trimmed = 0
        trim_values: list[int] = []
        n_rq3 = 0
        for rec in convs:
            by_length[rec.num_turns] = by_length.get(rec.num_turns, 0) + 1
            trim_values.append(rec.trimmed_turns)
            if rec.trimmed_turns > 0:
                n_trimmed += 1
            if rec.num_turns >= RQ3_WINDOW_TURNS:
                n_rq3 += 1
        for length in lengths:
            _add_count(
                model, label, "length", str(length), f"{length}-turn",
                by_length.get(length, 0),
            )
        _add_count(
            model, label, "rq3", "ge_8",
            f"≥{RQ3_WINDOW_TURNS}-turn (RQ3 window)", n_rq3,
        )
        _add_count(model, label, "trim", "n_trimmed", "Trimmed (trimmed_turns>0)", n_trimmed)
        mean_trim = float(np.mean(trim_values)) if trim_values else 0.0
        max_trim = float(max(trim_values)) if trim_values else 0.0
        _add_count(model, label, "trim", "mean_trimmed", "Mean trimmed turns", mean_trim)
        _add_count(model, label, "trim", "max_trimmed", "Max trimmed turns", max_trim)

    model_labels = {
        model: short_model_label(model) for model in unique_by_model
    }
    length_id_sets: dict[int, dict[str, set[str]]] = {
        length: {} for length in PAPER_SPOTLIGHT_LENGTHS
    }
    for model, convs in unique_by_model.items():
        for length in PAPER_SPOTLIGHT_LENGTHS:
            length_id_sets[length][model] = {
                rec.conversation_id for rec in convs if rec.num_turns == length
            }

    length_count_rows: list[dict[str, Any]] = []
    length_id_rows: list[dict[str, Any]] = []
    for length in PAPER_SPOTLIGHT_LENGTHS:
        all_ids = sorted({
            cid for ids in length_id_sets[length].values() for cid in ids
        })
        for model, label in model_labels.items():
            ids = length_id_sets[length][model]
            length_count_rows.append({
                "num_turns": length,
                "model": model,
                "label": label,
                "n": len(ids),
            })
        for cid in all_ids:
            row: dict[str, Any] = {
                "num_turns": length,
                "conversation_id": cid,
            }
            for model, label in model_labels.items():
                row[label] = cid in length_id_sets[length][model]
            length_id_rows.append(row)

    return CohortInventory(
        counts=pd.DataFrame(count_rows),
        length_figure_counts=pd.DataFrame(length_count_rows),
        length_figure_ids=pd.DataFrame(length_id_rows),
    )


@dataclass
class DatasetInventory:
    """Descriptive tables for the conversations the paper is computed on."""

    composition: pd.DataFrame = field(default_factory=pd.DataFrame)
    length_by_dataset: pd.DataFrame = field(default_factory=pd.DataFrame)
    personas_by_length: pd.DataFrame = field(default_factory=pd.DataFrame)
    turn_token_budget: pd.DataFrame = field(default_factory=pd.DataFrame)
    method_tokens: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_path: Path | None = None
    n_missing_context: int = 0
    n_missing_persona: int = 0
    baseline: str = "static"

    @property
    def has_context_tokens(self) -> bool:
        return self.source_path is not None

    @property
    def is_empty(self) -> bool:
        return (
            self.composition.empty
            and self.length_by_dataset.empty
            and self.personas_by_length.empty
            and self.turn_token_budget.empty
            and self.method_tokens.empty
        )


@dataclass
class _ConversationTokens:
    """Token measurements for one evaluated conversation under one model."""

    model: str
    label: str
    conversation_id: str
    dataset: str
    num_turns: int
    query_tokens: list[int]
    reference_tokens: list[int]
    context_docs: int
    context_tokens: int | None
    system_prompt_tokens: dict[str, int]
    answer_tokens: dict[str, list[int]]


def resolve_dataset_source(
    model_cohorts: dict[str, list[ConversationRecord]],
    explicit: Path | None = None,
) -> Path | None:
    """Locate the generation input file that still carries the context text.

    *explicit* is authoritative: when given but missing, no other file is
    substituted, since silently measuring a different corpus than the one asked
    for would be worse than omitting the columns. Otherwise each cohort's
    ``config["input"]`` is tried against the current directory, the repository
    root, and the result file's ancestors, then ``DEFAULT_DATASET_SOURCE``.
    Returns None when nothing resolves, in which case the context-token columns
    are omitted rather than fabricated.
    """
    if explicit is not None:
        if explicit.is_file():
            return explicit
        logger.warning(
            "Dataset source %s not found; context-token columns will be omitted.",
            explicit,
        )
        return None

    candidates: list[Path] = []
    repo_root = Path(__file__).resolve().parents[1]
    for cohort in model_cohorts.values():
        for rec in cohort:
            raw = rec.config.get("input")
            if not raw:
                continue
            declared = Path(str(raw))
            candidates.append(declared)
            candidates.append(repo_root / declared)
            for parent in rec.path.resolve().parents:
                candidates.append(parent / declared)
    candidates.append(DEFAULT_DATASET_SOURCE)
    candidates.append(repo_root / DEFAULT_DATASET_SOURCE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    logger.info(
        "Could not locate the generation input file; context-token columns "
        "will be omitted from the dataset tables."
    )
    return None


def load_source_context_tokens(path: Path) -> dict[str, tuple[int, int]]:
    """conversation_id -> (document count, total context tokens) from the source JSONL."""
    tokens: dict[str, tuple[int, int]] = {}
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                conversation_id = str(record.get("conversation_id", ""))
                if not conversation_id:
                    continue
                contexts = record.get("contexts") or []
                tokens[conversation_id] = (
                    len(contexts),
                    sum(_count_tokens(str(ctx.get("text") or "")) for ctx in contexts),
                )
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read context text from %s.", path, exc_info=True)
        return {}
    return tokens


def load_source_persona_roles(path: Path) -> dict[str, str]:
    """conversation_id -> assigned JSONL persona role."""
    roles: dict[str, str] = {}
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                conversation_id = str(record.get("conversation_id", ""))
                if not conversation_id:
                    continue
                persona = (record.get("metadata") or {}).get("persona") or {}
                role = persona.get("role")
                if role:
                    roles[conversation_id] = str(role)
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read persona roles from %s.", path, exc_info=True)
        return {}
    return roles


def _persona_role_label(role: str) -> str:
    """Display label for a JSONL persona role slug."""
    return role.replace("_", " ").capitalize()


def _persona_role_sort_key(role: str) -> tuple[int, str]:
    try:
        return (PAPER_PERSONA_ROLES.index(role), role)
    except ValueError:
        return (len(PAPER_PERSONA_ROLES), role.lower())


def _extract_conversation_tokens(
    rec: ConversationRecord,
    model: str,
    label: str,
    methods: list[str],
    context_by_id: dict[str, tuple[int, int]],
) -> _ConversationTokens | None:
    """Measure query / response / context tokens for one evaluated conversation.

    Re-reads the result file because ``ConversationRecord`` keeps only the
    per-turn token totals, not the components. Turn order follows
    ``rec.turn_ids``, so turns dropped by trimming or static-only truncation are
    excluded.
    """
    try:
        with rec.path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not re-read %s for dataset tables.", rec.path, exc_info=True)
        return None

    eval_turns = {
        str(turn.get("turn_id")): turn
        for turn in payload.get("evaluation", {}).get("turns", [])
    }
    source_turns = {
        str(turn.get("turn_id")): turn
        for turn in payload.get("conversation", {}).get("turns", [])
    }
    system_prompts = payload.get("system_prompts", {}) or {}
    system_prompt_tokens = {
        name: _count_tokens(str(system_prompts.get(name) or ""))
        for name in methods
        if name in system_prompts
    }

    query_tokens: list[int] = []
    reference_tokens: list[int] = []
    answer_tokens: dict[str, list[int]] = {name: [] for name in methods}
    context_docs = 0
    for turn_id in rec.turn_ids:
        turn = eval_turns.get(turn_id)
        if turn is None:
            continue
        query_tokens.append(_count_tokens(str(turn.get("query") or "")))
        source_turn = source_turns.get(turn_id, {})
        reference_tokens.append(
            _count_tokens(str(source_turn.get("reference_response") or ""))
        )
        context_docs = max(context_docs, int(source_turn.get("context_count", 0) or 0))
        candidates = turn.get("candidates", {}) or {}
        for name in methods:
            candidate = candidates.get(name)
            if isinstance(candidate, dict):
                answer_tokens[name].append(_count_tokens(str(candidate.get("answer") or "")))
    if not query_tokens:
        return None

    source_docs, source_tokens = context_by_id.get(rec.conversation_id, (0, None))
    return _ConversationTokens(
        model=model,
        label=label,
        conversation_id=rec.conversation_id,
        dataset=rec.dataset,
        num_turns=rec.num_turns,
        query_tokens=query_tokens,
        reference_tokens=reference_tokens,
        context_docs=context_docs or source_docs,
        context_tokens=source_tokens,
        system_prompt_tokens=system_prompt_tokens,
        answer_tokens={name: vals for name, vals in answer_tokens.items() if vals},
    )


def _mean_sd(values: Iterable[float]) -> tuple[float, float, float, int]:
    """(mean, sample SD, median, n) over *values*, with NaNs for empty input."""
    data = [float(v) for v in values if v is not None and not pd.isna(v)]
    n = len(data)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(np.mean(data))
    sd = float(np.std(data, ddof=1)) if n > 1 else 0.0
    return mean, sd, float(statistics.median(data)), n


def _history_tokens(
    query_tokens: list[int],
    answer_tokens: list[int],
    turn_index: int,
    window: int = DATASET_ANSWER_WINDOW,
) -> float:
    """Tokens replayed into the user prompt at 1-indexed *turn_index*."""
    start = max(0, turn_index - 1 - window) if window else 0
    prior = range(start, turn_index - 1)
    if any(i >= len(query_tokens) or i >= len(answer_tokens) for i in prior):
        return float("nan")
    return float(sum(query_tokens[i] + answer_tokens[i] for i in prior))


def _conversation_total_tokens(
    conv: _ConversationTokens,
    method: str,
) -> float:
    """Everything the generator read and produced across *conv* under *method*.

    System prompt and retrieved context are re-sent on every turn, so both are
    counted per turn. NaN when the context text was unavailable.
    """
    answers = conv.answer_tokens.get(method)
    if not answers or conv.context_tokens is None:
        return float("nan")
    system = conv.system_prompt_tokens.get(method)
    if system is None:
        return float("nan")
    total = 0.0
    for index in range(1, len(answers) + 1):
        history = _history_tokens(conv.query_tokens, answers, index)
        if pd.isna(history):
            return float("nan")
        total += (
            system
            + conv.context_tokens
            + history
            + conv.query_tokens[index - 1]
            + answers[index - 1]
        )
    return total


def _collapse_agreeing_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse per-model rows into one block when every model agrees.

    Query, reference-response, and context measurements are properties of the
    conversation, not the generation model, so they only differ when the models
    trimmed different turns. When they do not differ, repeating one block per
    model is noise.
    """
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), []).append(row)
    if len(by_model) < 2:
        return rows

    def _signature(model_rows: list[dict[str, Any]]) -> str:
        return json.dumps(
            [
                {k: v for k, v in row.items() if k not in {"model", "label"}}
                for row in model_rows
            ],
            sort_keys=True,
            default=str,
        )

    signatures = {_signature(model_rows) for model_rows in by_model.values()}
    if len(signatures) > 1:
        return rows
    first = next(iter(by_model.values()))
    return [
        {**row, "model": "", "label": DATASET_ALL_MODELS_LABEL} for row in first
    ]


def _composition_row(
    model: str,
    label: str,
    convs: list[_ConversationTokens],
) -> dict[str, Any]:
    turns_mean, turns_sd, _, _ = _mean_sd([c.num_turns for c in convs])
    query_mean, query_sd, query_median, _ = _mean_sd(
        [t for c in convs for t in c.query_tokens]
    )
    ref_mean, ref_sd, ref_median, _ = _mean_sd(
        [t for c in convs for t in c.reference_tokens]
    )
    docs_mean, docs_sd, docs_median, _ = _mean_sd([c.context_docs for c in convs])
    ctx_mean, ctx_sd, ctx_median, _ = _mean_sd(
        [c.context_tokens for c in convs if c.context_tokens is not None]
    )
    lengths = [c.num_turns for c in convs]
    return {
        "model": model,
        "label": label,
        "n_conversations": len(convs),
        "n_turns": int(sum(lengths)),
        "turns_min": min(lengths) if lengths else 0,
        "turns_max": max(lengths) if lengths else 0,
        "turns_mean": turns_mean,
        "turns_sd": turns_sd,
        "query_tokens_mean": query_mean,
        "query_tokens_sd": query_sd,
        "query_tokens_median": query_median,
        "reference_tokens_mean": ref_mean,
        "reference_tokens_sd": ref_sd,
        "reference_tokens_median": ref_median,
        "context_docs_mean": docs_mean,
        "context_docs_sd": docs_sd,
        "context_docs_median": docs_median,
        "context_tokens_mean": ctx_mean,
        "context_tokens_sd": ctx_sd,
        "context_tokens_median": ctx_median,
    }


def build_dataset_inventory(
    model_cohorts: dict[str, list[ConversationRecord]],
    *,
    baseline: str = "static",
    source_path: Path | None = None,
    window_turns: int = RQ3_WINDOW_TURNS,
) -> DatasetInventory:
    """Composition, length, persona-role, per-turn token budget, and per-method token tables."""
    resolved_source = resolve_dataset_source(model_cohorts, source_path)
    context_by_id = (
        load_source_context_tokens(resolved_source) if resolved_source else {}
    )
    roles_by_id = (
        load_source_persona_roles(resolved_source) if resolved_source else {}
    )

    measured: dict[str, list[_ConversationTokens]] = {}
    for model, cohort in model_cohorts.items():
        label = short_model_label(model)
        methods = paper_candidate_methods({m for rec in cohort for m in rec.methods})
        per_model: list[_ConversationTokens] = []
        for rec in unique_conversations(cohort):
            # static_only records come from a different generation model and
            # carry a renamed method key, so their per-method token costs are
            # not comparable with this cohort's.
            if rec.config.get("static_only"):
                continue
            conv = _extract_conversation_tokens(
                rec, model, label, methods, context_by_id
            )
            if conv is not None:
                per_model.append(conv)
        if per_model:
            measured[model] = per_model
    if not measured:
        return DatasetInventory(source_path=resolved_source, baseline=baseline)

    n_missing_context = sum(
        1 for convs in measured.values() for c in convs if c.context_tokens is None
    )
    if n_missing_context and resolved_source is not None:
        logger.warning(
            "%d evaluated conversation(s) had no context match in %s; their "
            "context-token cells are blank.",
            n_missing_context,
            resolved_source,
        )

    n_missing_persona = 0
    if resolved_source is not None:
        n_missing_persona = sum(
            1
            for convs in measured.values()
            for c in convs
            if c.conversation_id not in roles_by_id
        )
        if n_missing_persona:
            logger.warning(
                "%d evaluated conversation(s) had no persona role in %s; they are "
                "counted as unknown.",
                n_missing_persona,
                resolved_source,
            )

    composition_rows: list[dict[str, Any]] = []
    length_rows: list[dict[str, Any]] = []
    persona_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    method_rows: list[dict[str, Any]] = []
    for model, convs in measured.items():
        label = convs[0].label
        composition_rows.append(_composition_row(model, label, convs))

        for length in sorted({c.num_turns for c in convs}):
            at_length = [c for c in convs if c.num_turns == length]
            length_rows.append({
                "model": model,
                "label": label,
                "num_turns": length,
                "n": len(at_length),
            })

        lengths = sorted({c.num_turns for c in convs})
        if roles_by_id:
            roles_present = sorted(
                {roles_by_id.get(c.conversation_id, "unknown") for c in convs},
                key=_persona_role_sort_key,
            )
            role_order = list(dict.fromkeys([*PAPER_PERSONA_ROLES, *roles_present]))
            for role in role_order:
                for length in lengths:
                    n_role = sum(
                        1
                        for c in convs
                        if c.num_turns == length
                        and roles_by_id.get(c.conversation_id, "unknown") == role
                    )
                    persona_rows.append({
                        "model": model,
                        "label": label,
                        "role": role,
                        "role_label": _persona_role_label(role),
                        "num_turns": length,
                        "n": n_role,
                    })

        window_convs = [
            c
            for c in convs
            if c.num_turns >= window_turns and baseline in c.answer_tokens
        ]
        for turn_index in range(1, window_turns + 1):
            eligible = [
                c for c in window_convs
                if len(c.answer_tokens[baseline]) >= turn_index
            ]
            if not eligible:
                continue
            query_mean, query_sd, _, _ = _mean_sd(
                [c.query_tokens[turn_index - 1] for c in eligible]
            )
            ctx_mean, ctx_sd, _, _ = _mean_sd(
                [c.context_tokens for c in eligible if c.context_tokens is not None]
            )
            history_mean, history_sd, _, _ = _mean_sd([
                _history_tokens(c.query_tokens, c.answer_tokens[baseline], turn_index)
                for c in eligible
            ])
            answer_mean, answer_sd, _, _ = _mean_sd(
                [c.answer_tokens[baseline][turn_index - 1] for c in eligible]
            )
            prompt_totals = [
                (
                    c.system_prompt_tokens.get(baseline, 0)
                    + c.context_tokens
                    + _history_tokens(c.query_tokens, c.answer_tokens[baseline], turn_index)
                    + c.query_tokens[turn_index - 1]
                )
                for c in eligible
                if c.context_tokens is not None
            ]
            prompt_mean, prompt_sd, _, _ = _mean_sd(prompt_totals)
            budget_rows.append({
                "model": model,
                "label": label,
                "turn_index": turn_index,
                "n_conversations": len(eligible),
                "query_tokens_mean": query_mean,
                "query_tokens_sd": query_sd,
                "context_tokens_mean": ctx_mean,
                "context_tokens_sd": ctx_sd,
                "history_tokens_mean": history_mean,
                "history_tokens_sd": history_sd,
                "response_tokens_mean": answer_mean,
                "response_tokens_sd": answer_sd,
                "prompt_tokens_mean": prompt_mean,
                "prompt_tokens_sd": prompt_sd,
            })

        methods = paper_candidate_methods({
            method for c in convs for method in c.answer_tokens
        })
        for method in methods:
            with_method = [c for c in convs if method in c.answer_tokens]
            if not with_method:
                continue
            system_mean, system_sd, _, _ = _mean_sd(
                [
                    c.system_prompt_tokens[method]
                    for c in with_method
                    if method in c.system_prompt_tokens
                ]
            )
            resp_mean, resp_sd, resp_median, _ = _mean_sd(
                [t for c in with_method for t in c.answer_tokens[method]]
            )
            total_mean, total_sd, _, n_total = _mean_sd(
                [_conversation_total_tokens(c, method) for c in with_method]
            )
            method_rows.append({
                "model": model,
                "label": label,
                "method": method,
                "n_conversations": len(with_method),
                "n_conversations_total": n_total,
                "system_prompt_tokens_mean": system_mean,
                "system_prompt_tokens_sd": system_sd,
                "response_tokens_mean": resp_mean,
                "response_tokens_sd": resp_sd,
                "response_tokens_median": resp_median,
                "total_tokens_mean": total_mean,
                "total_tokens_sd": total_sd,
            })

    return DatasetInventory(
        composition=pd.DataFrame(_collapse_agreeing_models(composition_rows)),
        length_by_dataset=pd.DataFrame(_collapse_agreeing_models(length_rows)),
        personas_by_length=pd.DataFrame(_collapse_agreeing_models(persona_rows)),
        turn_token_budget=pd.DataFrame(budget_rows),
        method_tokens=pd.DataFrame(method_rows),
        source_path=resolved_source,
        n_missing_context=n_missing_context,
        n_missing_persona=n_missing_persona,
        baseline=baseline,
    )


def length_panel_title(length: int, n_conversations: int) -> str:
    """Subplot label for a conversation-length spotlight panel."""
    return f"{length}-turn (n={n_conversations})"


def concat_length_stats(stats_by_length: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-length dimension-stat frames with a ``num_turns`` column."""
    frames: list[pd.DataFrame] = []
    for length, df in sorted(stats_by_length.items()):
        if df.empty:
            continue
        copy = df.copy()
        copy.insert(0, "num_turns", length)
        frames.append(copy)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def paper_candidate_methods(methods: Iterable[str]) -> list[str]:
    """Methods eligible for paper tables: drop misleading and static_only extras."""
    return [
        method
        for method in order_methods(methods)
        if method != "misleading_static" and not is_static_only_method(method)
    ]


def personalized_methods(methods: Iterable[str]) -> list[str]:
    """Personalized paper candidates (no Static, no misleading, no static_only)."""
    return [method for method in paper_candidate_methods(methods) if method != "static"]


def conversation_dimension_mean(
    rec: ConversationRecord,
    method: str,
    dimensions: list[str],
) -> float | None:
    """Equal-weight mean of per-dimension conversation means, skipping nulls."""
    dim_means: list[float] = []
    for dim in dimensions:
        scores = rec.dimension_scores.get(method, {}).get(dim, [])
        non_null = [s for s in scores if s is not None]
        if non_null:
            dim_means.append(float(np.mean(non_null)))
    if not dim_means:
        return None
    return float(np.mean(dim_means))


def build_rq_scalar_matrix(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
) -> pd.DataFrame:
    """conversation_id × method matrix of an RQ scalar (conversation-level)."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in cohort:
        if rec.conversation_id in seen:
            continue
        seen.add(rec.conversation_id)
        row: dict[str, Any] = {"conversation_id": rec.conversation_id}
        for method in methods:
            row[method] = conversation_dimension_mean(rec, method, dimensions)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["conversation_id", *methods])
    return pd.DataFrame(rows)


def _mean_sem(values: np.ndarray) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(values))
    sem = float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, sem, n


def _rank_biserial(diffs: np.ndarray) -> float:
    """Matched-pairs rank-biserial: (n_pos - n_neg) / (n_pos + n_neg)."""
    n_pos = int(np.sum(diffs > 0))
    n_neg = int(np.sum(diffs < 0))
    denom = n_pos + n_neg
    if denom == 0:
        return float("nan")
    return float(n_pos - n_neg) / denom


def compute_method_mean_table(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
) -> pd.DataFrame:
    """Per-method mean/SEM of an RQ scalar."""
    matrix = build_rq_scalar_matrix(cohort, methods, dimensions)
    rows = []
    for method in methods:
        values = matrix[method].dropna().to_numpy(dtype=float) if method in matrix else np.array([])
        mean, sem, n = _mean_sem(values)
        rows.append({
            "method": method,
            "label": method_label(method),
            "n_conversations": n,
            "mean_score": mean,
            "sem": sem,
        })
    return pd.DataFrame(rows)


def _family_pair(family: str) -> tuple[str, str]:
    return f"{family}_persona_and_history", f"{family}_persona_and_history_template"


def _average_method_means(per_model: list[dict[str, float]]) -> dict[str, float]:
    keys = {key for means in per_model for key in means}
    averaged: dict[str, float] = {}
    for key in keys:
        values = [means[key] for means in per_model if key in means and not math.isnan(means[key])]
        if values:
            averaged[key] = float(np.mean(values))
    return averaged


@dataclass
class SpotlightSelection:
    baseline: str
    spotlight: list[str]
    family_picks: dict[str, str]
    best_family: str | None
    justification: pd.DataFrame
    rule: str
    freeze_models: list[str]


def select_representative_methods(
    model_cohorts: dict[str, list[ConversationRecord]],
    *,
    baseline: str = "static",
    freeze_model: str | None = None,
) -> SpotlightSelection:
    """Freeze static + 3 representation representatives using the RQ1 scalar.

    Selection is computed on ``freeze_model`` when given, otherwise on the
    unweighted mean of per-model RQ1 means (each generation model votes equally).
    """
    if freeze_model is not None and freeze_model not in model_cohorts:
        available = ", ".join(model_cohorts)
        raise ValueError(
            f"--freeze-model {freeze_model!r} was not found. Available: {available}"
        )

    freeze_items = (
        [(freeze_model, model_cohorts[freeze_model])]
        if freeze_model is not None
        else list(model_cohorts.items())
    )
    per_model_means: list[dict[str, float]] = []
    all_methods: set[str] = set()
    for _model, cohort in freeze_items:
        methods = paper_candidate_methods({m for rec in cohort for m in rec.methods})
        all_methods.update(methods)
        stats = compute_method_mean_table(cohort, methods, RQ1_DIMENSIONS)
        per_model_means.append({
            row["method"]: float(row["mean_score"])
            for row in stats.to_dict("records")
            if not pd.isna(row["mean_score"])
        })
    averaged = _average_method_means(per_model_means)
    methods = paper_candidate_methods(all_methods)
    if baseline not in methods:
        raise ValueError(
            f"Baseline {baseline!r} is missing from the freeze cohort."
        )
    baseline_mean = averaged.get(baseline, float("nan"))

    family_picks: dict[str, str] = {}
    justification_rows: list[dict[str, Any]] = []
    for family in _GENERATED_TEMPLATE_FAMILIES:
        generated, template = _family_pair(family)
        gen_mean = averaged.get(generated, float("nan"))
        tmpl_mean = averaged.get(template, float("nan"))
        if generated in methods and template in methods:
            if math.isnan(gen_mean) and math.isnan(tmpl_mean):
                pick = generated
            elif math.isnan(tmpl_mean) or (
                not math.isnan(gen_mean) and gen_mean >= tmpl_mean
            ):
                pick = generated
            else:
                pick = template
        elif generated in methods:
            pick = generated
        elif template in methods:
            pick = template
        else:
            continue
        pick_mean = averaged.get(pick, float("nan"))
        delta = pick_mean - baseline_mean if not math.isnan(pick_mean) and not math.isnan(baseline_mean) else float("nan")
        family_picks[family] = pick
        justification_rows.append({
            "family": family,
            "generated_method": generated,
            "template_method": template,
            "generated_rq1": gen_mean,
            "template_rq1": tmpl_mean,
            "pick": pick,
            "pick_label": method_label(pick),
            "pick_rq1": pick_mean,
            "pick_delta_vs_static": delta,
            "in_spotlight": False,
        })

    selected_families: list[str] = []
    for family in _ALWAYS_SPOTLIGHT_FAMILIES:
        if family in family_picks:
            selected_families.append(family)
    graph_candidates = [f for f in _GRAPH_SPOTLIGHT_FAMILIES if f in family_picks]
    if graph_candidates:
        def _graph_key(family: str) -> tuple[float, int]:
            delta = next(
                (
                    row["pick_delta_vs_static"]
                    for row in justification_rows
                    if row["family"] == family
                ),
                float("nan"),
            )
            abs_delta = abs(delta) if not math.isnan(delta) else -1.0
            return (abs_delta, -_GRAPH_SPOTLIGHT_FAMILIES.index(family))

        selected_families.append(max(graph_candidates, key=_graph_key))

    if len(selected_families) < 2 and family_picks:
        # Fallback: largest |Δ| families until we have up to 3 personalized slots.
        ranked = sorted(
            justification_rows,
            key=lambda row: (
                abs(row["pick_delta_vs_static"])
                if not math.isnan(row["pick_delta_vs_static"])
                else -1.0
            ),
            reverse=True,
        )
        for row in ranked:
            if row["family"] not in selected_families:
                selected_families.append(row["family"])
            if len(selected_families) >= 3:
                break

    selected_set = set(selected_families)
    for row in justification_rows:
        row["in_spotlight"] = row["family"] in selected_set

    spotlight = [baseline] + [family_picks[f] for f in selected_families if f in family_picks]
    # Preserve canonical order after the baseline.
    spotlight = [baseline] + [m for m in order_methods(spotlight) if m != baseline]

    best_family = None
    if justification_rows:
        best_family = max(
            justification_rows,
            key=lambda row: (
                abs(row["pick_delta_vs_static"])
                if not math.isnan(row["pick_delta_vs_static"])
                else -1.0
            ),
        )["family"]

    freeze_models = [model for model, _cohort in freeze_items]
    rule = (
        f"RQ1 scalar family winners; always keep structured+freeform; "
        f"graph slot = larger |Δ vs {method_label(baseline)}|. "
        f"Freeze cohort: {', '.join(short_model_label(m) for m in freeze_models)}."
    )
    justification = pd.DataFrame(justification_rows)
    return SpotlightSelection(
        baseline=baseline,
        spotlight=spotlight,
        family_picks=family_picks,
        best_family=best_family,
        justification=justification,
        rule=rule,
        freeze_models=freeze_models,
    )


def compute_vs_baseline_table(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
    *,
    baseline: str,
    alpha: float,
) -> pd.DataFrame:
    """Paired Wilcoxon vs. baseline per method × dimension, Holm-corrected within the table."""
    rows: list[dict[str, Any]] = []
    for dim in dimensions:
        matrix = build_dimension_matrix(cohort, methods, dim)
        for method in methods:
            if method == baseline:
                continue
            if method not in matrix.columns or baseline not in matrix.columns:
                continue
            paired = matrix[[method, baseline]].dropna()
            x = paired[method].to_numpy(dtype=float)
            y = paired[baseline].to_numpy(dtype=float)
            diffs = x - y
            stat, p, n = paired_wilcoxon(x, y)
            mean_delta, sem_delta, _ = _mean_sem(diffs)
            rows.append({
                "dimension": dim,
                "dimension_label": dimension_label(dim),
                "method": method,
                "label": method_label(method),
                "baseline": baseline,
                "baseline_label": method_label(baseline),
                "n_paired": n,
                "mean_method": float(np.mean(x)) if n else float("nan"),
                "mean_baseline": float(np.mean(y)) if n else float("nan"),
                "mean_delta": mean_delta,
                "sem_delta": sem_delta,
                "rank_biserial": _rank_biserial(diffs) if n else float("nan"),
                "statistic": stat,
                "p_value": p,
                "low_power": n < 6,
            })
    if not rows:
        return pd.DataFrame()
    p_adj = holm_bonferroni([r["p_value"] for r in rows])
    for row, adj in zip(rows, p_adj):
        row["p_adj"] = adj
        row["significant"] = (not math.isnan(adj)) and adj < alpha
    return pd.DataFrame(rows)


def compute_vs_baseline_scalar_table(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
    *,
    baseline: str,
    alpha: float,
    scalar_name: str,
) -> pd.DataFrame:
    """Paired Wilcoxon vs. baseline on an RQ scalar, Holm-corrected across methods."""
    matrix = build_rq_scalar_matrix(cohort, methods, dimensions)
    rows: list[dict[str, Any]] = []
    for method in methods:
        if method == baseline:
            continue
        if method not in matrix.columns or baseline not in matrix.columns:
            continue
        paired = matrix[[method, baseline]].dropna()
        x = paired[method].to_numpy(dtype=float)
        y = paired[baseline].to_numpy(dtype=float)
        diffs = x - y
        stat, p, n = paired_wilcoxon(x, y)
        mean_delta, sem_delta, _ = _mean_sem(diffs)
        rows.append({
            "scalar": scalar_name,
            "method": method,
            "label": method_label(method),
            "baseline": baseline,
            "baseline_label": method_label(baseline),
            "n_paired": n,
            "mean_method": float(np.mean(x)) if n else float("nan"),
            "mean_baseline": float(np.mean(y)) if n else float("nan"),
            "mean_delta": mean_delta,
            "sem_delta": sem_delta,
            "rank_biserial": _rank_biserial(diffs) if n else float("nan"),
            "statistic": stat,
            "p_value": p,
            "low_power": n < 6,
        })
    if not rows:
        return pd.DataFrame()
    p_adj = holm_bonferroni([r["p_value"] for r in rows])
    for row, adj in zip(rows, p_adj):
        row["p_adj"] = adj
        row["significant"] = (not math.isnan(adj)) and adj < alpha
    return pd.DataFrame(rows)


def compute_dimension_mean_table(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
) -> pd.DataFrame:
    """Long-format per-method-per-dimension mean/SEM (conversation-first)."""
    rows = []
    for method in methods:
        for dim in dimensions:
            conv_means: list[float] = []
            for rec in cohort:
                scores = rec.dimension_scores.get(method, {}).get(dim, [])
                non_null = [s for s in scores if s is not None]
                if non_null:
                    conv_means.append(float(np.mean(non_null)))
            mean, sem, n = _mean_sem(np.array(conv_means, dtype=float))
            rows.append({
                "method": method,
                "label": method_label(method),
                "dimension": dim,
                "dimension_label": dimension_label(dim),
                "n_conversations": n,
                "mean_score": mean,
                "sem": sem,
            })
    return pd.DataFrame(rows)


@dataclass
class MashqaAppendix:
    """Descriptive + RQ1/RQ2 score tables for the conversations excluded from the
    main paper report (MASH-QA, given ``PAPER_DATASETS``).

    Unlike :class:`DatasetInventory` / :class:`PaperModelResult`, scores here are
    not split by conversation length: MASH-QA is almost entirely 4-turn, so a
    length split would leave most cells empty. Kept separate so the main-text
    report can omit MASH-QA silently while the rationale (and numbers) remain
    available in an appendix. Heatmaps and score-distribution figures for this
    cohort are stored on :class:`PaperReport` under the ``mashqa_*`` figure keys.
    """

    dataset_inventory: "DatasetInventory" = field(default_factory=lambda: DatasetInventory())
    rq1_dimension_stats: dict[str, pd.DataFrame] = field(default_factory=dict)
    rq2_dimension_stats: dict[str, pd.DataFrame] = field(default_factory=dict)
    rq1_vs_static: dict[str, pd.DataFrame] = field(default_factory=dict)
    rq2_vs_static: dict[str, pd.DataFrame] = field(default_factory=dict)
    model_labels: dict[str, str] = field(default_factory=dict)
    n_conversations: dict[str, int] = field(default_factory=dict)
    baseline: str = "static"

    @property
    def is_empty(self) -> bool:
        return self.dataset_inventory.is_empty and not self.rq1_dimension_stats


def build_mashqa_appendix(
    model_cohorts: dict[str, list[ConversationRecord]],
    *,
    baseline: str = "static",
    alpha: float = 0.05,
    source_path: Path | None = None,
) -> MashqaAppendix:
    """Build the appendix from whatever *model_cohorts* excludes from ``PAPER_DATASETS``.

    *model_cohorts* should be the full, unfiltered cohort dict (before
    :func:`filter_cohorts_to_paper_datasets` is applied), so the excluded
    conversations (MASH-QA) can still be found.
    """
    excluded = excluded_paper_datasets(model_cohorts)
    if not excluded:
        return MashqaAppendix(baseline=baseline)

    dataset_inventory = build_dataset_inventory(
        excluded, baseline=baseline, source_path=source_path,
    )

    rq1_dimension_stats: dict[str, pd.DataFrame] = {}
    rq2_dimension_stats: dict[str, pd.DataFrame] = {}
    rq1_vs_static: dict[str, pd.DataFrame] = {}
    rq2_vs_static: dict[str, pd.DataFrame] = {}
    model_labels: dict[str, str] = {}
    n_conversations: dict[str, int] = {}
    for model, cohort in excluded.items():
        model_labels[model] = short_model_label(model)
        n_conversations[model] = len(unique_conversations(cohort))
        methods = paper_candidate_methods({m for rec in cohort for m in rec.methods})
        rq1_dimension_stats[model] = compute_dimension_mean_table(cohort, methods, RQ1_DIMENSIONS)
        rq2_dimension_stats[model] = compute_dimension_mean_table(cohort, methods, RQ2_ALL_DIMENSIONS)
        rq1_vs_static[model] = compute_vs_baseline_table(
            cohort, methods, RQ1_DIMENSIONS, baseline=baseline, alpha=alpha
        )
        rq2_vs_static[model] = compute_vs_baseline_table(
            cohort, methods, RQ2_ALL_DIMENSIONS, baseline=baseline, alpha=alpha
        )

    return MashqaAppendix(
        dataset_inventory=dataset_inventory,
        rq1_dimension_stats=rq1_dimension_stats,
        rq2_dimension_stats=rq2_dimension_stats,
        rq1_vs_static=rq1_vs_static,
        rq2_vs_static=rq2_vs_static,
        model_labels=model_labels,
        n_conversations=n_conversations,
        baseline=baseline,
    )


def _turn_scalar(
    rec: ConversationRecord,
    turn_id: str,
    method: str,
    dimensions: list[str],
) -> float | None:
    dims = rec.dimension_by_turn.get(turn_id, {}).get(method, {})
    values = [dims[d] for d in dimensions if d in dims and dims[d] is not None]
    if not values:
        return None
    return float(np.mean(values))


def _numeric_turn_id(turn_id: str) -> int | None:
    """Parse a turn id as an int, or None if it is not numeric."""
    try:
        return int(turn_id)
    except ValueError:
        return None


def _prepare_turn_index_cohort(
    cohort: list[ConversationRecord],
    *,
    min_conversations: int,
    balanced: bool = False,
    min_num_turns: int | None = None,
    max_turn: int | None = None,
) -> tuple[list[ConversationRecord], list[str], dict[str, int], list[str]]:
    """Deduplicate, optionally window, and drop sparse turns.

    Returns ``(convs, retained_turn_ids, n_by_turn, skipped)``.
    """
    by_conv: dict[str, ConversationRecord] = {}
    for rec in cohort:
        by_conv.setdefault(rec.conversation_id, rec)
    convs = list(by_conv.values())
    skipped: list[str] = []
    if min_num_turns is not None:
        convs = [rec for rec in convs if rec.num_turns >= min_num_turns]
        if not convs:
            skipped.append(f"no conversations with ≥{min_num_turns} turns")

    turn_ids = sorted(
        {tid for rec in convs for tid in rec.turn_ids},
        key=_turn_id_sort_key,
    )
    if max_turn is not None:
        turn_ids = [
            tid
            for tid in turn_ids
            if (n := _numeric_turn_id(tid)) is not None and 1 <= n <= max_turn
        ]

    n_by_turn = {
        tid: sum(1 for rec in convs if tid in rec.turn_ids)
        for tid in turn_ids
    }
    skipped.extend(
        f"turn {tid} (n={n_by_turn[tid]})"
        for tid in turn_ids
        if n_by_turn[tid] < min_conversations
    )
    retained = [tid for tid in turn_ids if n_by_turn[tid] >= min_conversations]
    if not retained:
        return [], [], n_by_turn, skipped
    if balanced:
        convs = [
            rec for rec in convs
            if all(tid in rec.turn_ids for tid in retained)
        ]
    return convs, retained, n_by_turn, skipped


def compute_paired_delta_by_turn(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
    *,
    baseline: str,
    min_conversations: int,
    balanced: bool = False,
    min_num_turns: int | None = None,
    max_turn: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Mean paired Δ vs. baseline of an RQ scalar at each absolute turn index."""
    convs, retained, n_by_turn, skipped = _prepare_turn_index_cohort(
        cohort,
        min_conversations=min_conversations,
        balanced=balanced,
        min_num_turns=min_num_turns,
        max_turn=max_turn,
    )
    if not retained:
        return pd.DataFrame(), skipped

    plot_methods = [m for m in methods if m != baseline]
    rows: list[dict[str, Any]] = []
    for tid in retained:
        for method in plot_methods:
            deltas: list[float] = []
            for rec in convs:
                if tid not in rec.turn_ids:
                    continue
                method_val = _turn_scalar(rec, tid, method, dimensions)
                base_val = _turn_scalar(rec, tid, baseline, dimensions)
                if method_val is None or base_val is None:
                    continue
                deltas.append(method_val - base_val)
            mean, sem, n = _mean_sem(np.array(deltas, dtype=float))
            rows.append({
                "turn_id": tid,
                "method": method,
                "label": method_label(method),
                "baseline": baseline,
                "n_conversations": n,
                "n_turn_cohort": n_by_turn[tid] if not balanced else len(convs),
                "mean_delta": mean,
                "sem": sem,
                "balanced": balanced,
            })
    return pd.DataFrame(rows), skipped


def compute_scalar_by_turn(
    cohort: list[ConversationRecord],
    methods: list[str],
    dimensions: list[str],
    *,
    min_conversations: int,
    balanced: bool = False,
    min_num_turns: int | None = None,
    max_turn: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Mean RQ scalar at each absolute turn index (absolute scores, not Δ)."""
    convs, retained, n_by_turn, skipped = _prepare_turn_index_cohort(
        cohort,
        min_conversations=min_conversations,
        balanced=balanced,
        min_num_turns=min_num_turns,
        max_turn=max_turn,
    )
    if not retained:
        return pd.DataFrame(), skipped

    rows: list[dict[str, Any]] = []
    for tid in retained:
        for method in methods:
            values: list[float] = []
            for rec in convs:
                if tid not in rec.turn_ids:
                    continue
                score = _turn_scalar(rec, tid, method, dimensions)
                if score is None:
                    continue
                values.append(score)
            mean, sem, n = _mean_sem(np.array(values, dtype=float))
            rows.append({
                "turn_id": tid,
                "method": method,
                "label": method_label(method),
                "n_conversations": n,
                "n_turn_cohort": n_by_turn[tid] if not balanced else len(convs),
                "mean_score": mean,
                "sem": sem,
                "balanced": balanced,
            })
    return pd.DataFrame(rows), skipped


def compute_early_late_scalar_deltas(
    delta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Last-turn mean Δ minus first-turn mean Δ, per method."""
    empty_cols = [
        "method", "label", "first_turn", "last_turn",
        "mean_first", "mean_last", "delta", "n_first", "n_last",
    ]
    if delta_df.empty:
        return pd.DataFrame(columns=empty_cols)
    turn_ids = sorted(delta_df["turn_id"].unique().tolist(), key=_turn_id_sort_key)
    if len(turn_ids) < 2:
        return pd.DataFrame(columns=empty_cols)
    first_turn, last_turn = turn_ids[0], turn_ids[-1]
    rows = []
    for method, sub in delta_df.groupby("method"):
        indexed = sub.set_index("turn_id")
        if first_turn not in indexed.index or last_turn not in indexed.index:
            continue
        first = indexed.loc[first_turn]
        last = indexed.loc[last_turn]
        mean_first = first["mean_delta"]
        mean_last = last["mean_delta"]
        if pd.isna(mean_first) or pd.isna(mean_last):
            continue
        rows.append({
            "method": method,
            "label": method_label(str(method)),
            "first_turn": first_turn,
            "last_turn": last_turn,
            "mean_first": float(mean_first),
            "mean_last": float(mean_last),
            "delta": float(mean_last) - float(mean_first),
            "n_first": int(first["n_conversations"]),
            "n_last": int(last["n_conversations"]),
        })
    if not rows:
        return pd.DataFrame(columns=empty_cols)
    return pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)


def _add_method_legend(
    fig: plt.Figure,
    ax: plt.Axes,
    n_methods: int,
    *,
    fontsize: float = 9,
) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(n_methods, 4),
        frameon=False,
        fontsize=fontsize,
    )


def _score_ylim(
    stats_frames: list[pd.DataFrame],
    methods: list[str],
    dimensions: list[str],
) -> tuple[float, float]:
    lows: list[float] = []
    highs: list[float] = []
    for stats_df in stats_frames:
        for method in methods:
            for dim in dimensions:
                sub = stats_df[
                    (stats_df["method"] == method) & (stats_df["dimension"] == dim)
                ]
                if sub.empty or pd.isna(sub["mean_score"].iloc[0]):
                    continue
                mean = float(sub["mean_score"].iloc[0])
                sem = float(sub["sem"].fillna(0.0).iloc[0])
                lows.append(mean - sem)
                highs.append(mean + sem)
    if not lows:
        return 0.0, 1.0
    return _padded_score_limits(min(lows), max(highs))


def _heatmap_vmax(delta_frames: list[pd.DataFrame], methods: list[str], dimensions: list[str]) -> float:
    vmax = 0.05
    for delta_df in delta_frames:
        for dim in dimensions:
            for method in methods:
                sub = delta_df[
                    (delta_df["method"] == method) & (delta_df["dimension"] == dim)
                ]
                if sub.empty or pd.isna(sub["mean_delta"].iloc[0]):
                    continue
                vmax = max(vmax, abs(float(sub["mean_delta"].iloc[0])))
    return vmax


def _score_heatmap_limits(
    stats_frames: list[pd.DataFrame],
    methods: list[str],
    dimensions: list[str],
) -> tuple[float, float]:
    vals: list[float] = []
    for stats_df in stats_frames:
        for method in methods:
            for dim in dimensions:
                sub = stats_df[
                    (stats_df["method"] == method) & (stats_df["dimension"] == dim)
                ]
                if sub.empty or pd.isna(sub["mean_score"].iloc[0]):
                    continue
                vals.append(float(sub["mean_score"].iloc[0]))
    if not vals:
        return 0.0, 1.0
    return _padded_score_limits(min(vals), max(vals))


def _turn_value_ylim(
    frames: list[pd.DataFrame],
    methods: list[str],
    value_column: str,
) -> tuple[float, float]:
    lows: list[float] = []
    highs: list[float] = []
    for df in frames:
        if df.empty or value_column not in df.columns:
            continue
        for method in methods:
            sub = df[df["method"] == method]
            if sub.empty:
                continue
            means = sub[value_column].to_numpy(dtype=float)
            sems = sub["sem"].fillna(0.0).to_numpy(dtype=float)
            valid = ~np.isnan(means)
            if not valid.any():
                continue
            lows.append(float(np.nanmin(means[valid] - sems[valid])))
            highs.append(float(np.nanmax(means[valid] + sems[valid])))
    if not lows:
        return 0.0, 1.0
    lo, hi = min(lows), max(highs)
    span = max(hi - lo, 0.02)
    return lo - 0.12 * span, hi + 0.12 * span


def _plot_grouped_score_bars(
    ax: plt.Axes,
    stats_df: pd.DataFrame,
    methods: list[str],
    dimensions: list[str],
    *,
    legend_labels: bool = True,
    rq: str | None = None,
) -> None:
    """Draw grouped mean±SEM bars onto *ax* (no titles, limits, or legend)."""
    x = np.arange(len(dimensions), dtype=float)
    width = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        means: list[float] = []
        sems: list[float] = []
        for dim in dimensions:
            sub = stats_df[
                (stats_df["method"] == method) & (stats_df["dimension"] == dim)
            ]
            if sub.empty or pd.isna(sub["mean_score"].iloc[0]):
                means.append(float("nan"))
                sems.append(0.0)
            else:
                means.append(float(sub["mean_score"].iloc[0]))
                sems.append(float(sub["sem"].fillna(0.0).iloc[0]))
        offset = (i - (len(methods) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=sems,
            label=paper_method_label(method) if legend_labels else None,
            color=paper_method_color(method, rq),
            edgecolor="black",
            linewidth=0.4,
            capsize=2.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([paper_dimension_label(d) for d in dimensions])


def _length_score_panels(
    stats_by_length: dict[int, pd.DataFrame],
    n_by_length: dict[int, int],
) -> list[tuple[str, pd.DataFrame]]:
    """Build subplot payloads for present 4/6/8-turn cohorts (reflow missing)."""
    panels: list[tuple[str, pd.DataFrame]] = []
    for length in PAPER_SPOTLIGHT_LENGTHS:
        n = n_by_length.get(length, 0)
        stats = stats_by_length.get(length)
        if n < 1 or stats is None or stats.empty:
            continue
        panels.append((length_panel_title(length, n), stats))
    return panels


def fig_grouped_dimension_bars(
    stats_df: pd.DataFrame,
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
    save_path: Path | None = None,
    rq: str | None = None,
    include_legend: bool = True,
) -> str:
    """Grouped bars of per-dimension means for one generation model.

    The figure itself has no title; *title* is used only for the empty-state
    placeholder. RQ1 / RQ2 paper figures pass ``include_legend=False`` and emit
    a standalone legend via :func:`fig_method_legend` so a row of model panels
    can share one.
    """
    if stats_df.empty or not methods or not dimensions:
        return _empty_figure(title, "No scores available")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _plot_grouped_score_bars(
        ax, stats_df, methods, dimensions, legend_labels=include_legend, rq=rq
    )
    ax.set_ylabel(ylabel)
    ax.set_ylim(*(ylim if ylim is not None else (0.0, 1.0)))
    _style_ax(ax)
    if include_legend:
        _add_method_legend(fig, ax, len(methods))
    fig.tight_layout()
    return _fig_to_data_uri(fig, save_path=save_path)


def fig_grouped_dimension_bars_by_length(
    panels: list[tuple[str, pd.DataFrame]],
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
    save_path: Path | None = None,
    rq: str | None = None,
    include_ylabel: bool = True,
) -> str:
    """Side-by-side length panels of grouped spotlight scores.

    Carries no figure-level title or legend: each length panel keeps its own
    title, and :func:`fig_method_legend` supplies a shared legend. *panels* is
    an ordered list of ``(subplot_title, stats_df)``. Missing lengths should
    already be omitted so the row reflows.

    Pass ``include_ylabel=False`` on every figure after the first so a
    side-by-side model pair shares one y-axis title and one column of tick
    numbers (left-most panel of the first figure). Canvas height and top/bottom
    margins stay fixed so the axes line up.
    """
    if not panels or not methods or not dimensions:
        return _empty_figure(title, "No scores available")

    n_panels = len(panels)
    left_in = _LENGTH_YLABEL_IN if include_ylabel else _LENGTH_YTICK_IN
    fig_w = left_in + _LENGTH_PANEL_WIDTH_IN * n_panels + _LENGTH_RIGHT_IN
    fig_h = _LENGTH_PANEL_HEIGHT_IN
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(fig_w, fig_h),
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[0]
    y_limits = ylim if ylim is not None else (0.0, 1.0)
    rotate_xticks = len(dimensions) > 4
    bottom_in = _LENGTH_BOTTOM_IN + (0.18 if rotate_xticks else 0.0)

    for col, (panel_title, stats_df) in enumerate(panels):
        ax = axes_flat[col]
        _plot_grouped_score_bars(
            ax, stats_df, methods, dimensions, legend_labels=False, rq=rq
        )
        ax.set_title(panel_title, fontsize=_LENGTH_TITLE_FONTSIZE)
        ax.set_ylim(*y_limits)
        ax.tick_params(axis="both", labelsize=_LENGTH_TICK_FONTSIZE)
        ax.tick_params(axis="y", labelleft=include_ylabel and col == 0)
        if include_ylabel and col == 0:
            ax.set_ylabel(ylabel, fontsize=_LENGTH_LABEL_FONTSIZE)
        if rotate_xticks:
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        _style_ax(ax)

    fig.subplots_adjust(
        left=left_in / fig_w,
        right=1.0 - _LENGTH_RIGHT_IN / fig_w,
        top=1.0 - _LENGTH_TOP_IN / fig_h,
        bottom=bottom_in / fig_h,
        wspace=0.18,
    )
    return _fig_to_data_uri(fig, save_path=save_path, bbox_inches=None)


def fig_grouped_delta_bars(
    delta_df: pd.DataFrame,
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    save_path: Path | None = None,
    rq: str | None = None,
) -> str:
    """Grouped bars of paired Δ vs. static for one generation model.

    Carries no figure-level title or legend: use :func:`fig_method_legend` so a
    row of these figures can share a single legend on the page.
    """
    if delta_df.empty or not methods or not dimensions:
        return _empty_figure(title, "No deltas available")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(dimensions), dtype=float)
    width = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        means: list[float] = []
        sems: list[float] = []
        sigs: list[bool] = []
        for dim in dimensions:
            sub = delta_df[
                (delta_df["method"] == method) & (delta_df["dimension"] == dim)
            ]
            if sub.empty or pd.isna(sub["mean_delta"].iloc[0]):
                means.append(float("nan"))
                sems.append(0.0)
                sigs.append(False)
            else:
                means.append(float(sub["mean_delta"].iloc[0]))
                sems.append(float(sub["sem_delta"].fillna(0.0).iloc[0]))
                sigs.append(bool(sub["significant"].iloc[0]))
        offset = (i - (len(methods) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=sems,
            color=paper_method_color(method, rq),
            edgecolor="black",
            linewidth=0.4,
            capsize=2.5,
        )
        for xi, mean, sig in zip(x + offset, means, sigs):
            if sig and not math.isnan(mean):
                ax.text(
                    xi,
                    mean + (0.002 if mean >= 0 else -0.002),
                    "*",
                    ha="center",
                    va="bottom" if mean >= 0 else "top",
                    fontsize=10,
                )
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([paper_dimension_label(d) for d in dimensions])
    ax.set_ylabel("Paired mean Δ vs. Static")
    _style_ax(ax)
    fig.tight_layout()
    return _fig_to_data_uri(fig, save_path=save_path)


def _contrasting_text_color(rgba: tuple[float, ...]) -> str:
    """White or black based on Rec. 709 luminance of a colormap RGBA sample."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.5 else "black"


def _heatmap_cell_text_color(im: Any, value: float) -> str:
    """Text color that contrasts with the heatmap cell behind *value*."""
    if math.isnan(value):
        return "black"
    return _contrasting_text_color(im.cmap(im.norm(value)))


def fig_delta_heatmap(
    delta_df: pd.DataFrame,
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    vmax: float | None = None,
    save_path: Path | None = None,
) -> str:
    """Heatmap of paired Δ vs. static for one generation model."""
    if delta_df.empty or not methods or not dimensions:
        return _empty_figure(title, "No deltas available")

    matrix = np.full((len(dimensions), len(methods)), np.nan)
    for i, dim in enumerate(dimensions):
        for j, method in enumerate(methods):
            sub = delta_df[
                (delta_df["method"] == method) & (delta_df["dimension"] == dim)
            ]
            if not sub.empty and not pd.isna(sub["mean_delta"].iloc[0]):
                matrix[i, j] = float(sub["mean_delta"].iloc[0])
    finite = matrix[np.isfinite(matrix)]
    scale = vmax if vmax is not None else (
        max(0.05, float(np.max(np.abs(finite)))) if len(finite) else 0.05
    )

    fig, ax = plt.subplots(figsize=(1.15 * len(methods) + 2.4, 0.52 * len(dimensions) + 1.8))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([paper_method_label(m) for m in methods], fontsize=9)
    ax.set_yticks(np.arange(len(dimensions)))
    ax.set_yticklabels([paper_dimension_label(d) for d in dimensions], fontsize=9)
    for i in range(len(dimensions)):
        for j in range(len(methods)):
            value = matrix[i, j]
            text = f"{value:+.2f}" if not math.isnan(value) else "—"
            ax.text(
                j, i, text, ha="center", va="center", fontsize=7,
                color=_heatmap_cell_text_color(im, value),
            )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Paired mean Δ vs. Static")
    fig.tight_layout()
    return _fig_to_data_uri(fig, save_path=save_path)


def fig_score_heatmap(
    stats_df: pd.DataFrame,
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    save_path: Path | None = None,
) -> str:
    """Heatmap of absolute mean scores for one generation model."""
    if stats_df.empty or not methods or not dimensions:
        return _empty_figure(title, "No scores available")

    matrix = np.full((len(dimensions), len(methods)), np.nan)
    for i, dim in enumerate(dimensions):
        for j, method in enumerate(methods):
            sub = stats_df[
                (stats_df["method"] == method) & (stats_df["dimension"] == dim)
            ]
            if not sub.empty and not pd.isna(sub["mean_score"].iloc[0]):
                matrix[i, j] = float(sub["mean_score"].iloc[0])
    finite = matrix[np.isfinite(matrix)]
    if vmin is None or vmax is None:
        if len(finite):
            auto_lo, auto_hi = _padded_score_limits(
                float(np.min(finite)), float(np.max(finite))
            )
        else:
            auto_lo, auto_hi = 0.0, 1.0
        vmin = auto_lo if vmin is None else vmin
        vmax = auto_hi if vmax is None else vmax

    fig, ax = plt.subplots(figsize=(1.15 * len(methods) + 2.4, 0.52 * len(dimensions) + 1.8))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([paper_method_label(m) for m in methods], fontsize=9)
    ax.set_yticks(np.arange(len(dimensions)))
    ax.set_yticklabels([paper_dimension_label(d) for d in dimensions], fontsize=9)
    for i in range(len(dimensions)):
        for j in range(len(methods)):
            value = matrix[i, j]
            text = f"{value:.2f}" if not math.isnan(value) else "—"
            ax.text(
                j, i, text, ha="center", va="center", fontsize=7,
                color=_heatmap_cell_text_color(im, value),
            )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean score")
    fig.tight_layout()
    return _fig_to_data_uri(fig, save_path=save_path)


def fig_faceted_dimension_boxes(
    dimension_matrices: dict[str, pd.DataFrame],
    methods: list[str],
    dimensions: list[str],
    title: str,
    *,
    save_path: Path | None = None,
) -> str:
    """Faceted horizontal box plots of per-conversation dimension scores.

    Methods stay in canonical paper order with shorthand y-labels. Each panel
    auto-zooms to its IQR whiskers. Dimension titles use full rubric names; the
    figure itself has no overall title.
    """
    if not methods or not dimensions:
        return _empty_figure(title, "No dimension scores available")

    n_cols = 2
    n_rows = max(1, math.ceil(len(dimensions) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12.0, 1.95 * n_rows + 0.6),
        sharex=False,
    )
    axes_flat = np.asarray(axes).ravel()
    always_zoom = AxisConfig(auto_zoom=True)

    last_i = -1
    for i, dim in enumerate(dimensions):
        last_i = i
        ax = axes_flat[i]
        matrix = dimension_matrices.get(dim)
        data: list[np.ndarray] = []
        present_methods: list[str] = []
        if matrix is not None and not matrix.empty:
            for method in methods:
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
        ax.set_yticklabels([paper_method_label(m) for m in present_methods], fontsize=7.5)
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

    fig.supxlabel(
        "Per-conversation mean score  ·  box = IQR, whiskers = 1.5×IQR, △ = mean",
        fontsize=9,
    )
    fig.tight_layout()
    return _fig_to_data_uri(fig, save_path=save_path)


def fig_delta_by_turn(
    by_scalar: dict[str, pd.DataFrame],
    methods: list[str],
    title: str,
    *,
    value_column: str = "mean_delta",
    ylabel: str = "Paired mean Δ vs. Static",
    xlabel: str = "Turn index",
    zero_line: bool = True,
    ylims: dict[str, tuple[float, float]] | None = None,
    save_path: Path | None = None,
    rq: str | None = None,
    panels: list[str] | None = None,
    panel_labels: dict[str, str] | None = None,
) -> str:
    """Turn-index lines for one generation model (RQ1 / RQ2 panels by default).

    Carries no figure-level title or legend. Multi-panel figures keep a title on
    each chart; :func:`fig_method_legend` emits a standalone legend so a row of
    these figures can share one on the page.

    In the balanced window every turn draws on the same conversations, so the axis
    label is trimmed to ``"Turn index (n = N)"`` and the ticks are bare turn numbers
    — the window/cohort description lives in the figure's caption, not the image.
    Cohorts that shrink across turns (the unbalanced figures) keep a per-tick ``n``
    on the ticks instead and drop the axis-label note, since it would be misleading.
    """
    if panels is None:
        panels = ["rq1", "rq2"]
    if panel_labels is None:
        panel_labels = {
            "rq1": "RQ1 scalar (profile adherence)",
            "rq2": "RQ2 scalar (response quality)",
        }
    if not methods:
        return _empty_figure(title, "No per-turn scores available")

    def _turn_cohorts(panel: str) -> dict[str, int]:
        df = by_scalar.get(panel, pd.DataFrame())
        if df.empty or value_column not in df.columns or "n_turn_cohort" not in df.columns:
            return {}
        sizes: dict[str, int] = {}
        for tid, sub in df.groupby("turn_id"):
            largest = sub["n_turn_cohort"].max()
            if pd.notna(largest):
                sizes[str(tid)] = int(largest)
        return sizes

    cohort_sizes = {n for panel in panels for n in _turn_cohorts(panel).values()}
    shared_n = cohort_sizes.pop() if len(cohort_sizes) == 1 else None

    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(
            _RQ3_TURN_WIDTH_IN,
            _RQ3_TURN_PANEL_HEIGHT_IN * len(panels) + _RQ3_TURN_PAD_IN,
        ),
        sharex=False,
        squeeze=False,
    )
    dodge = 0.07
    axes_flat = axes[:, 0]

    for row, panel in enumerate(panels):
        ax = axes_flat[row]
        df = by_scalar.get(panel, pd.DataFrame())
        panel_title = panel_labels.get(panel, panel)
        if df.empty or value_column not in df.columns:
            if len(panels) > 1:
                ax.set_title(panel_title, fontsize=10)
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            continue
        turn_ids = sorted(df["turn_id"].unique().tolist(), key=_turn_id_sort_key)
        x = np.arange(len(turn_ids), dtype=float)
        n_by_turn: dict[str, int] = {}
        for tid in turn_ids:
            turn_rows = df[df["turn_id"] == tid]
            n_by_turn[tid] = int(turn_rows["n_turn_cohort"].max())
        offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * dodge
        panel_lows: list[float] = []
        panel_highs: list[float] = []
        for method_i, method in enumerate(methods):
            method_rows = df[df["method"] == method].set_index("turn_id").reindex(turn_ids)
            means = method_rows[value_column].to_numpy(dtype=float)
            sems = method_rows["sem"].fillna(0.0).to_numpy(dtype=float)
            is_static = method == "static"
            ax.errorbar(
                x + offsets[method_i],
                means,
                yerr=sems,
                label=paper_method_label(method),
                color=paper_method_color(method, rq),
                marker="o",
                markersize=3.5,
                linewidth=1.6 if is_static else 1.3,
                capsize=2.0,
                elinewidth=0.8,
                zorder=4 if is_static else 3,
            )
            valid = ~np.isnan(means)
            if valid.any():
                panel_lows.append(float(np.nanmin(means[valid] - sems[valid])))
                panel_highs.append(float(np.nanmax(means[valid] + sems[valid])))
        if zero_line:
            ax.axhline(0, color="#333", linewidth=0.8)
        ax.set_xticks(x)
        if shared_n is not None:
            ax.set_xticklabels([str(tid) for tid in turn_ids], fontsize=8)
        else:
            ax.set_xticklabels(
                [f"{tid}\n(n={n_by_turn[tid]})" for tid in turn_ids], fontsize=8
            )
        if ylims and panel in ylims:
            ax.set_ylim(*ylims[panel])
        elif panel_lows:
            lo, hi = min(panel_lows), max(panel_highs)
            span = max(hi - lo, 0.02)
            ax.set_ylim(lo - 0.12 * span, hi + 0.12 * span)
        if len(panels) > 1:
            ax.set_title(panel_title, fontsize=10)
        ax.set_ylabel(ylabel)
        _style_ax(ax)

    axis_label = f"{xlabel} (n = {shared_n})" if shared_n is not None else xlabel
    fig.supxlabel(axis_label, fontsize=9, y=0.0)
    fig.tight_layout(pad=0.5)
    return _fig_to_data_uri(
        fig,
        save_path=save_path,
        dpi=_RQ3_TURN_DPI,
        inline_dpi=_RQ3_TURN_INLINE_DPI,
        pad_inches=_RQ3_TURN_PAD_INCHES,
    )


def fig_method_legend(
    methods: list[str],
    *,
    rq: str | None = None,
    kind: str = "line",
    save_path: Path | None = None,
) -> str:
    """Legend-only image matching turn-index line or grouped-bar styling.

    Emitted separately from the plots so several figures placed side by side on a
    page can share one legend. Entries are spread across the text width in a single
    row; ``bbox_inches="tight"`` then trims the surrounding blank height.
    ``kind="line"`` matches RQ3 errorbar series; ``kind="bar"`` matches RQ1 / RQ2
    grouped bars (black edge, RQ palette fill).
    """
    if not methods:
        return _empty_figure("Method legend", "No methods available")
    fig = plt.figure(figsize=(_RQ3_LEGEND_WIDTH_IN, 0.35))
    if kind == "bar":
        handles = [
            Patch(
                facecolor=paper_method_color(method, rq),
                edgecolor="black",
                linewidth=0.4,
                label=paper_method_label(method),
            )
            for method in methods
        ]
    else:
        handles = [
            plt.Line2D(
                [],
                [],
                color=paper_method_color(method, rq),
                marker="o",
                markersize=3.5,
                linewidth=1.6 if method == "static" else 1.3,
                label=paper_method_label(method),
            )
            for method in methods
        ]
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="center",
        bbox_to_anchor=(0.0, 0.0, 1.0, 1.0),
        mode="expand",
        ncol=len(methods),
        frameon=False,
        fontsize=9,
    )
    return _fig_to_data_uri(
        fig,
        save_path=save_path,
        dpi=_RQ3_TURN_DPI,
        inline_dpi=_RQ3_TURN_INLINE_DPI,
    )


# ---------------------------------------------------------------------------
# Per-model + report assembly
# ---------------------------------------------------------------------------


@dataclass
class PaperModelResult:
    model: str
    label: str
    n_conversations: int
    methods: list[str]
    rq1_dimension_stats: pd.DataFrame
    rq2_dimension_stats: pd.DataFrame
    rq1_vs_static: pd.DataFrame
    rq2_vs_static: pd.DataFrame
    rq1_scalar_vs_static: pd.DataFrame
    rq2_scalar_vs_static: pd.DataFrame
    rq1_delta_by_turn: pd.DataFrame
    rq2_delta_by_turn: pd.DataFrame
    rq1_delta_by_turn_unbalanced: pd.DataFrame
    rq2_delta_by_turn_unbalanced: pd.DataFrame
    rq1_delta_by_turn_balanced: pd.DataFrame
    rq2_delta_by_turn_balanced: pd.DataFrame
    rq1_score_by_turn: pd.DataFrame
    rq2_score_by_turn: pd.DataFrame
    rq1_score_by_turn_unbalanced: pd.DataFrame
    rq2_score_by_turn_unbalanced: pd.DataFrame
    rq1_early_late: pd.DataFrame
    rq2_early_late: pd.DataFrame
    rq1_early_late_unbalanced: pd.DataFrame
    rq2_early_late_unbalanced: pd.DataFrame
    dimension_score_by_turn: dict[str, pd.DataFrame] = field(default_factory=dict)
    rq1_dimension_stats_by_length: dict[int, pd.DataFrame] = field(default_factory=dict)
    rq2_dimension_stats_by_length: dict[int, pd.DataFrame] = field(default_factory=dict)
    rq1_vs_static_by_length: dict[int, pd.DataFrame] = field(default_factory=dict)
    rq2_vs_static_by_length: dict[int, pd.DataFrame] = field(default_factory=dict)
    n_conversations_by_length: dict[int, int] = field(default_factory=dict)
    skipped_turns: list[str] = field(default_factory=list)
    skipped_turns_unbalanced: list[str] = field(default_factory=list)


@dataclass
class PaperReport:
    selection: SpotlightSelection
    model_results: list[PaperModelResult]
    figures: dict[str, dict[str, str]]
    skipped_turns: list[str]
    skipped_turns_unbalanced: list[str] = field(default_factory=list)
    cohort_inventory: CohortInventory = field(default_factory=CohortInventory)
    dataset_inventory: DatasetInventory = field(default_factory=DatasetInventory)
    mashqa_appendix: MashqaAppendix = field(default_factory=MashqaAppendix)


def _process_model(
    model: str,
    cohort: list[ConversationRecord],
    *,
    baseline: str,
    alpha: float,
    min_conversations: int,
) -> PaperModelResult:
    methods = paper_candidate_methods({m for rec in cohort for m in rec.methods})
    n_conversations = len({rec.conversation_id for rec in cohort})
    rq1_dimension_stats = compute_dimension_mean_table(cohort, methods, RQ1_DIMENSIONS)
    rq2_dimension_stats = compute_dimension_mean_table(cohort, methods, RQ2_ALL_DIMENSIONS)
    rq1_vs_static = compute_vs_baseline_table(
        cohort, methods, RQ1_DIMENSIONS, baseline=baseline, alpha=alpha
    )
    rq2_vs_static = compute_vs_baseline_table(
        cohort, methods, RQ2_ALL_DIMENSIONS, baseline=baseline, alpha=alpha
    )
    rq1_scalar_vs_static = compute_vs_baseline_scalar_table(
        cohort, methods, RQ1_DIMENSIONS, baseline=baseline, alpha=alpha, scalar_name="rq1"
    )
    rq2_scalar_vs_static = compute_vs_baseline_scalar_table(
        cohort, methods, RQ2_QUALITY_DIMENSIONS, baseline=baseline, alpha=alpha, scalar_name="rq2"
    )
    window_kw = {"min_num_turns": RQ3_WINDOW_TURNS, "max_turn": RQ3_WINDOW_TURNS}
    rq1_delta_by_turn, skipped = compute_paired_delta_by_turn(
        cohort, methods, RQ1_DIMENSIONS,
        baseline=baseline, min_conversations=min_conversations, **window_kw,
    )
    rq2_delta_by_turn, _ = compute_paired_delta_by_turn(
        cohort, methods, RQ2_QUALITY_DIMENSIONS,
        baseline=baseline, min_conversations=min_conversations, **window_kw,
    )
    rq1_delta_unbalanced, skipped_unbalanced = compute_paired_delta_by_turn(
        cohort, methods, RQ1_DIMENSIONS, baseline=baseline, min_conversations=min_conversations
    )
    rq2_delta_unbalanced, _ = compute_paired_delta_by_turn(
        cohort, methods, RQ2_QUALITY_DIMENSIONS, baseline=baseline, min_conversations=min_conversations
    )
    rq1_balanced, _ = compute_paired_delta_by_turn(
        cohort, methods, RQ1_DIMENSIONS,
        baseline=baseline, min_conversations=min_conversations, balanced=True,
    )
    rq2_balanced, _ = compute_paired_delta_by_turn(
        cohort, methods, RQ2_QUALITY_DIMENSIONS,
        baseline=baseline, min_conversations=min_conversations, balanced=True,
    )
    rq1_score_by_turn, _ = compute_scalar_by_turn(
        cohort, methods, RQ1_DIMENSIONS,
        min_conversations=min_conversations, **window_kw,
    )
    rq2_score_by_turn, _ = compute_scalar_by_turn(
        cohort, methods, RQ2_QUALITY_DIMENSIONS,
        min_conversations=min_conversations, **window_kw,
    )
    rq1_score_unbalanced, _ = compute_scalar_by_turn(
        cohort, methods, RQ1_DIMENSIONS, min_conversations=min_conversations
    )
    rq2_score_unbalanced, _ = compute_scalar_by_turn(
        cohort, methods, RQ2_QUALITY_DIMENSIONS, min_conversations=min_conversations
    )
    dimension_score_by_turn = {
        dim: compute_scalar_by_turn(
            cohort, methods, [dim],
            min_conversations=min_conversations, **window_kw,
        )[0]
        for dim in RQ3_TABLE_DIMENSIONS
    }
    length_cohorts = split_cohort_by_length(cohort)
    n_conversations_by_length = {
        length: len({rec.conversation_id for rec in recs})
        for length, recs in length_cohorts.items()
    }
    rq1_dimension_stats_by_length = {
        length: compute_dimension_mean_table(recs, methods, RQ1_DIMENSIONS)
        for length, recs in length_cohorts.items()
    }
    rq2_dimension_stats_by_length = {
        length: compute_dimension_mean_table(recs, methods, RQ2_ALL_DIMENSIONS)
        for length, recs in length_cohorts.items()
    }
    rq1_vs_static_by_length = {
        length: compute_vs_baseline_table(
            recs, methods, RQ1_DIMENSIONS, baseline=baseline, alpha=alpha
        )
        for length, recs in length_cohorts.items()
    }
    rq2_vs_static_by_length = {
        length: compute_vs_baseline_table(
            recs, methods, RQ2_ALL_DIMENSIONS, baseline=baseline, alpha=alpha
        )
        for length, recs in length_cohorts.items()
    }
    return PaperModelResult(
        model=model,
        label=short_model_label(model),
        n_conversations=n_conversations,
        methods=methods,
        rq1_dimension_stats=rq1_dimension_stats,
        rq2_dimension_stats=rq2_dimension_stats,
        rq1_vs_static=rq1_vs_static,
        rq2_vs_static=rq2_vs_static,
        rq1_scalar_vs_static=rq1_scalar_vs_static,
        rq2_scalar_vs_static=rq2_scalar_vs_static,
        rq1_delta_by_turn=rq1_delta_by_turn,
        rq2_delta_by_turn=rq2_delta_by_turn,
        rq1_delta_by_turn_unbalanced=rq1_delta_unbalanced,
        rq2_delta_by_turn_unbalanced=rq2_delta_unbalanced,
        rq1_delta_by_turn_balanced=rq1_balanced,
        rq2_delta_by_turn_balanced=rq2_balanced,
        rq1_score_by_turn=rq1_score_by_turn,
        rq2_score_by_turn=rq2_score_by_turn,
        rq1_score_by_turn_unbalanced=rq1_score_unbalanced,
        rq2_score_by_turn_unbalanced=rq2_score_unbalanced,
        dimension_score_by_turn=dimension_score_by_turn,
        rq1_early_late=compute_early_late_scalar_deltas(rq1_delta_by_turn),
        rq2_early_late=compute_early_late_scalar_deltas(rq2_delta_by_turn),
        rq1_early_late_unbalanced=compute_early_late_scalar_deltas(rq1_delta_unbalanced),
        rq2_early_late_unbalanced=compute_early_late_scalar_deltas(rq2_delta_unbalanced),
        rq1_dimension_stats_by_length=rq1_dimension_stats_by_length,
        rq2_dimension_stats_by_length=rq2_dimension_stats_by_length,
        rq1_vs_static_by_length=rq1_vs_static_by_length,
        rq2_vs_static_by_length=rq2_vs_static_by_length,
        n_conversations_by_length=n_conversations_by_length,
        skipped_turns=skipped,
        skipped_turns_unbalanced=skipped_unbalanced,
    )


def build_paper_report(
    model_cohorts: dict[str, list[ConversationRecord]],
    *,
    baseline: str = "static",
    alpha: float = 0.05,
    min_conversations: int = 2,
    freeze_model: str | None = None,
    figure_dir: Path | None = None,
    dataset_source: Path | None = None,
) -> PaperReport:
    """Compute paper tables/figures for one or more generation-model cohorts."""
    if not model_cohorts:
        raise ValueError("No generation-model cohorts available for the paper report.")
    mashqa_cohorts = excluded_paper_datasets(model_cohorts)
    mashqa_appendix = build_mashqa_appendix(
        model_cohorts, baseline=baseline, alpha=alpha, source_path=dataset_source,
    )
    model_cohorts = filter_cohorts_to_paper_datasets(model_cohorts)
    if not model_cohorts:
        raise ValueError(
            "No conversations remain after restricting the paper report to "
            + ", ".join(PAPER_DATASETS)
            + "."
        )

    selection = select_representative_methods(
        model_cohorts, baseline=baseline, freeze_model=freeze_model
    )
    cohort_inventory = build_cohort_inventory(model_cohorts)
    dataset_inventory = build_dataset_inventory(
        model_cohorts, baseline=baseline, source_path=dataset_source,
    )
    model_results = [
        _process_model(
            model,
            cohort,
            baseline=baseline,
            alpha=alpha,
            min_conversations=min_conversations,
        )
        for model, cohort in model_cohorts.items()
    ]
    spotlight = [m for m in selection.spotlight if m]
    personalized_spot = [m for m in spotlight if m != baseline]
    all_personalized = order_methods({
        method
        for result in model_results
        for method in personalized_methods(result.methods)
    })

    if figure_dir is not None:
        figure_dir.mkdir(parents=True, exist_ok=True)
        for stale in figure_dir.glob("*.png"):
            stale.unlink()

    def _save(name: str, model: str) -> Path | None:
        if figure_dir is None:
            return None
        return figure_dir / f"{name}_{paper_model_slug(model)}.png"

    def _save_shared(name: str) -> Path | None:
        """Path for a figure that is identical across generation models."""
        if figure_dir is None:
            return None
        return figure_dir / f"{name}.png"

    rq1_ylim = _score_ylim(
        [r.rq1_dimension_stats for r in model_results], spotlight, RQ1_DIMENSIONS
    )
    rq2_ylim = _score_ylim(
        [r.rq2_dimension_stats for r in model_results], spotlight, RQ2_ALL_DIMENSIONS
    )
    rq1_length_ylim = _score_ylim(
        [df for r in model_results for df in r.rq1_dimension_stats_by_length.values()],
        spotlight,
        RQ1_DIMENSIONS,
    )
    rq2_length_ylim = _score_ylim(
        [df for r in model_results for df in r.rq2_dimension_stats_by_length.values()],
        spotlight,
        RQ2_LENGTH_SPOTLIGHT_DIMENSIONS,
    )
    heatmap_vmax = _heatmap_vmax(
        [pd.concat([r.rq1_vs_static, r.rq2_vs_static], ignore_index=True) for r in model_results],
        all_personalized,
        PAPER_HEATMAP_DIMENSIONS,
    )
    heatmap_methods = order_methods(
        {baseline, *all_personalized} if baseline else all_personalized
    )
    heatmap_score_limits = _score_heatmap_limits(
        [
            pd.concat([r.rq1_dimension_stats, r.rq2_dimension_stats], ignore_index=True)
            for r in model_results
        ],
        heatmap_methods,
        PAPER_HEATMAP_DIMENSIONS,
    )
    rq3_score_ylims = {
        "rq1": _turn_value_ylim(
            [r.rq1_score_by_turn for r in model_results], spotlight, "mean_score"
        ),
        "rq2": _turn_value_ylim(
            [r.rq2_score_by_turn for r in model_results], spotlight, "mean_score"
        ),
    }
    rq3_score_ylims_unbalanced = {
        "rq1": _turn_value_ylim(
            [r.rq1_score_by_turn_unbalanced for r in model_results], spotlight, "mean_score"
        ),
        "rq2": _turn_value_ylim(
            [r.rq2_score_by_turn_unbalanced for r in model_results], spotlight, "mean_score"
        ),
    }
    rq3_dim_score_ylims = {
        dim: _turn_value_ylim(
            [r.dimension_score_by_turn.get(dim, pd.DataFrame()) for r in model_results],
            spotlight,
            "mean_score",
        )
        for dim in RQ3_GRAPH_DIMENSIONS
    }
    gen_tmpl_methods: list[str] = []
    gen_tmpl_ylim: tuple[float, float] | None = None
    if selection.best_family:
        generated, template = _family_pair(selection.best_family)
        gen_tmpl_methods = [baseline] + [
            m for m in (generated, template)
            if any(m in r.methods for r in model_results)
        ]
        gen_tmpl_ylim = _score_ylim(
            [r.rq1_dimension_stats for r in model_results],
            gen_tmpl_methods,
            RQ1_DIMENSIONS,
        )

    figures: dict[str, dict[str, str]] = {
        "rq1_scores": {},
        "rq1_scores_by_length": {},
        "rq1_delta": {},
        "rq2_heatmap": {},
        "rq2_heatmap_scores": {},
        "rq2_scores": {},
        "rq2_scores_by_length": {},
        "rq3_delta": {},
        "rq3_scores": {},
        "rq3_delta_unbalanced": {},
        "rq3_scores_unbalanced": {},
    }
    for length in PAPER_SPOTLIGHT_LENGTHS:
        figures[f"dimension_distributions_{length}"] = {}
    for dim in RQ3_GRAPH_DIMENSIONS:
        figures[f"rq3_scores_{dim}"] = {}
    if gen_tmpl_methods:
        figures["generated_template"] = {}

    # Bar and turn-index plots carry no legend of their own. Score legends include
    # Static; Δ legends omit it because Static is the reference. Palettes differ by
    # RQ, so each research question gets its own image(s). None depend on the
    # generation model, so they are built once.
    if spotlight:
        figures["rq1_legend_scores"] = {
            SHARED_FIGURE_KEY: fig_method_legend(
                spotlight, rq="rq1", kind="bar",
                save_path=_save_shared("rq1_legend_scores"),
            )
        }
        figures["rq2_legend_scores"] = {
            SHARED_FIGURE_KEY: fig_method_legend(
                spotlight, rq="rq2", kind="bar",
                save_path=_save_shared("rq2_legend_scores"),
            )
        }
        figures["rq3_legend_scores"] = {
            SHARED_FIGURE_KEY: fig_method_legend(
                spotlight, rq="rq3", save_path=_save_shared("rq3_legend_scores")
            )
        }
    if personalized_spot:
        figures["rq1_legend_delta"] = {
            SHARED_FIGURE_KEY: fig_method_legend(
                personalized_spot, rq="rq1", kind="bar",
                save_path=_save_shared("rq1_legend_delta"),
            )
        }
        figures["rq3_legend_delta"] = {
            SHARED_FIGURE_KEY: fig_method_legend(
                personalized_spot, rq="rq3", save_path=_save_shared("rq3_legend_delta")
            )
        }

    rq1_length_ylabel_drawn = False
    rq2_length_ylabel_drawn = False
    for result in model_results:
        model_title = result.label
        figures["rq1_scores"][model_title] = fig_grouped_dimension_bars(
            result.rq1_dimension_stats, spotlight, RQ1_DIMENSIONS,
            f"RQ1: Profile Adherence by Dimension — {model_title}",
            ylabel="Mean score (conversation-level)",
            ylim=rq1_ylim,
            save_path=_save("rq1_scores_by_dimension", result.model),
            rq="rq1",
            include_legend=False,
        )
        rq1_length_panels = _length_score_panels(
            result.rq1_dimension_stats_by_length, result.n_conversations_by_length
        )
        if rq1_length_panels:
            figures["rq1_scores_by_length"][model_title] = fig_grouped_dimension_bars_by_length(
                rq1_length_panels, spotlight, RQ1_DIMENSIONS,
                f"RQ1: Profile Adherence by Dimension — {model_title}",
                ylabel="Mean score (conversation-level)",
                ylim=rq1_length_ylim,
                save_path=_save("rq1_scores_by_length", result.model),
                rq="rq1",
                include_ylabel=not rq1_length_ylabel_drawn,
            )
            rq1_length_ylabel_drawn = True
        figures["rq1_delta"][model_title] = fig_grouped_delta_bars(
            result.rq1_vs_static, personalized_spot, RQ1_DIMENSIONS,
            f"RQ1: Paired Δ vs. Static — {model_title}",
            save_path=_save("rq1_delta_vs_static", result.model),
            rq="rq1",
        )
        figures["rq2_heatmap"][model_title] = fig_delta_heatmap(
            pd.concat([result.rq1_vs_static, result.rq2_vs_static], ignore_index=True),
            all_personalized,
            PAPER_HEATMAP_DIMENSIONS,
            f"RQ1&2: Δ vs. Static by Dimension — {model_title}",
            vmax=heatmap_vmax,
            save_path=_save("rq2_delta_heatmap_all_methods", result.model),
        )
        figures["rq2_heatmap_scores"][model_title] = fig_score_heatmap(
            pd.concat([result.rq1_dimension_stats, result.rq2_dimension_stats], ignore_index=True),
            heatmap_methods,
            PAPER_HEATMAP_DIMENSIONS,
            f"RQ1&2: Scores by Dimension — {model_title}",
            vmin=heatmap_score_limits[0],
            vmax=heatmap_score_limits[1],
            save_path=_save("rq2_score_heatmap_all_methods", result.model),
        )
        dist_methods = paper_candidate_methods(result.methods)
        dist_cohort = model_cohorts[result.model]
        for length, length_cohort in split_cohort_by_length(dist_cohort).items():
            n = result.n_conversations_by_length.get(length, 0)
            if n < 1:
                continue
            figures[f"dimension_distributions_{length}"][model_title] = fig_faceted_dimension_boxes(
                {
                    dim: build_dimension_matrix(length_cohort, dist_methods, dim)
                    for dim in PAPER_HEATMAP_DIMENSIONS
                },
                dist_methods,
                PAPER_HEATMAP_DIMENSIONS,
                (
                    f"Rubric Dimension Score Distributions — "
                    f"{length_panel_title(length, n)} — {model_title}"
                ),
                save_path=_save(
                    f"dimension_score_distributions_{length}turn", result.model
                ),
            )
        figures["rq2_scores"][model_title] = fig_grouped_dimension_bars(
            result.rq2_dimension_stats, spotlight, RQ2_ALL_DIMENSIONS,
            f"RQ2: Response Quality by Dimension — {model_title}",
            ylabel="Mean score (conversation-level)",
            ylim=rq2_ylim,
            save_path=_save("rq2_scores_spotlight", result.model),
            rq="rq2",
            include_legend=False,
        )
        rq2_length_panels = _length_score_panels(
            result.rq2_dimension_stats_by_length, result.n_conversations_by_length
        )
        if rq2_length_panels:
            figures["rq2_scores_by_length"][model_title] = fig_grouped_dimension_bars_by_length(
                rq2_length_panels, spotlight, RQ2_LENGTH_SPOTLIGHT_DIMENSIONS,
                f"RQ2: Response Quality by Dimension — {model_title}",
                ylabel="Mean score (conversation-level)",
                ylim=rq2_length_ylim,
                save_path=_save("rq2_scores_by_length", result.model),
                rq="rq2",
                include_ylabel=not rq2_length_ylabel_drawn,
            )
            rq2_length_ylabel_drawn = True
        if not result.rq1_delta_by_turn.empty or not result.rq2_delta_by_turn.empty:
            figures["rq3_delta"][model_title] = fig_delta_by_turn(
                {"rq1": result.rq1_delta_by_turn, "rq2": result.rq2_delta_by_turn},
                personalized_spot,
                f"RQ3: Personalization effect (Δ vs. Static) — {model_title}",
                save_path=_save("rq3_delta_by_turn", result.model),
                rq="rq3",
            )
        if not result.rq1_score_by_turn.empty or not result.rq2_score_by_turn.empty:
            figures["rq3_scores"][model_title] = fig_delta_by_turn(
                {"rq1": result.rq1_score_by_turn, "rq2": result.rq2_score_by_turn},
                spotlight,
                f"RQ3: Scalar scores across turns — {model_title}",
                value_column="mean_score",
                ylabel="Mean score",
                zero_line=False,
                ylims=rq3_score_ylims,
                save_path=_save("rq3_scores_by_turn", result.model),
                rq="rq3",
            )
        figures["rq3_delta_unbalanced"][model_title] = fig_delta_by_turn(
            {
                "rq1": result.rq1_delta_by_turn_unbalanced,
                "rq2": result.rq2_delta_by_turn_unbalanced,
            },
            personalized_spot,
            f"RQ3 (unbalanced): Personalization effect (Δ vs. Static) — {model_title}",
            save_path=_save("rq3_delta_by_turn_unbalanced", result.model),
            rq="rq3",
        )
        figures["rq3_scores_unbalanced"][model_title] = fig_delta_by_turn(
            {
                "rq1": result.rq1_score_by_turn_unbalanced,
                "rq2": result.rq2_score_by_turn_unbalanced,
            },
            spotlight,
            f"RQ3 (unbalanced): Scalar scores across turns — {model_title}",
            value_column="mean_score",
            ylabel="Mean score",
            zero_line=False,
            ylims=rq3_score_ylims_unbalanced,
            save_path=_save("rq3_scores_by_turn_unbalanced", result.model),
            rq="rq3",
        )
        for dim in RQ3_GRAPH_DIMENSIONS:
            dim_df = result.dimension_score_by_turn.get(dim, pd.DataFrame())
            if dim_df.empty:
                continue
            dim_label = dimension_label(dim)
            figures[f"rq3_scores_{dim}"][model_title] = fig_delta_by_turn(
                {dim: dim_df},
                spotlight,
                f"RQ3: {dim_label} across turns — {model_title}",
                value_column="mean_score",
                ylabel="Mean score",
                zero_line=False,
                ylims={dim: rq3_dim_score_ylims[dim]},
                save_path=_save(f"rq3_scores_by_turn_{dim}", result.model),
                rq="rq3",
                panels=[dim],
                panel_labels={dim: dim_label},
            )
        if gen_tmpl_methods and "generated_template" in figures:
            figures["generated_template"][model_title] = fig_grouped_dimension_bars(
                result.rq1_dimension_stats, gen_tmpl_methods, RQ1_DIMENSIONS,
                (
                    f"Generated vs. Template — {selection.best_family.title()} family "
                    f"(RQ1) — {model_title}"
                ),
                ylabel="Mean score (conversation-level)",
                ylim=gen_tmpl_ylim,
                save_path=_save("generated_vs_template", result.model),
            )

    if mashqa_cohorts and not mashqa_appendix.is_empty:
        figures["mashqa_heatmap"] = {}
        figures["mashqa_heatmap_scores"] = {}
        figures["mashqa_dimension_distributions"] = {}
        mashqa_personalized = order_methods({
            method
            for cohort in mashqa_cohorts.values()
            for rec in cohort
            for method in personalized_methods(rec.methods)
        })
        mashqa_heatmap_methods = order_methods(
            {baseline, *mashqa_personalized} if baseline else mashqa_personalized
        )
        mashqa_delta_frames = [
            pd.concat(
                [
                    mashqa_appendix.rq1_vs_static.get(model, pd.DataFrame()),
                    mashqa_appendix.rq2_vs_static.get(model, pd.DataFrame()),
                ],
                ignore_index=True,
            )
            for model in mashqa_cohorts
        ]
        mashqa_heatmap_vmax = _heatmap_vmax(
            mashqa_delta_frames, mashqa_personalized, PAPER_HEATMAP_DIMENSIONS,
        )
        mashqa_score_frames = [
            pd.concat(
                [
                    mashqa_appendix.rq1_dimension_stats.get(model, pd.DataFrame()),
                    mashqa_appendix.rq2_dimension_stats.get(model, pd.DataFrame()),
                ],
                ignore_index=True,
            )
            for model in mashqa_cohorts
        ]
        mashqa_score_limits = _score_heatmap_limits(
            mashqa_score_frames, mashqa_heatmap_methods, PAPER_HEATMAP_DIMENSIONS,
        )
        for model, cohort in mashqa_cohorts.items():
            model_title = mashqa_appendix.model_labels.get(model, short_model_label(model))
            figures["mashqa_heatmap"][model_title] = fig_delta_heatmap(
                pd.concat(
                    [
                        mashqa_appendix.rq1_vs_static.get(model, pd.DataFrame()),
                        mashqa_appendix.rq2_vs_static.get(model, pd.DataFrame()),
                    ],
                    ignore_index=True,
                ),
                mashqa_personalized,
                PAPER_HEATMAP_DIMENSIONS,
                f"MASH-QA RQ1&2: Δ vs. Static by Dimension — {model_title}",
                vmax=mashqa_heatmap_vmax,
                save_path=_save("mashqa_rq2_delta_heatmap_all_methods", model),
            )
            figures["mashqa_heatmap_scores"][model_title] = fig_score_heatmap(
                pd.concat(
                    [
                        mashqa_appendix.rq1_dimension_stats.get(model, pd.DataFrame()),
                        mashqa_appendix.rq2_dimension_stats.get(model, pd.DataFrame()),
                    ],
                    ignore_index=True,
                ),
                mashqa_heatmap_methods,
                PAPER_HEATMAP_DIMENSIONS,
                f"MASH-QA RQ1&2: Scores by Dimension — {model_title}",
                vmin=mashqa_score_limits[0],
                vmax=mashqa_score_limits[1],
                save_path=_save("mashqa_rq2_score_heatmap_all_methods", model),
            )
            dist_methods = paper_candidate_methods(
                {m for rec in cohort for m in rec.methods}
            )
            figures["mashqa_dimension_distributions"][model_title] = fig_faceted_dimension_boxes(
                {
                    dim: build_dimension_matrix(cohort, dist_methods, dim)
                    for dim in PAPER_HEATMAP_DIMENSIONS
                },
                dist_methods,
                PAPER_HEATMAP_DIMENSIONS,
                f"MASH-QA Rubric Dimension Score Distributions — {model_title}",
                save_path=_save("mashqa_dimension_score_distributions", model),
            )

    skipped = sorted({s for r in model_results for s in r.skipped_turns})
    skipped_unbalanced = sorted(
        {s for r in model_results for s in r.skipped_turns_unbalanced}
    )
    return PaperReport(
        selection=selection,
        model_results=model_results,
        figures=figures,
        skipped_turns=skipped,
        skipped_turns_unbalanced=skipped_unbalanced,
        cohort_inventory=cohort_inventory,
        dataset_inventory=dataset_inventory,
        mashqa_appendix=mashqa_appendix,
    )


_RQ3_SCORE_TABLE_BLOCKS: tuple[tuple[str, str, str], ...] = (
    ("RQ1", "RQ1: Profile adherence", "rq1_score_by_turn"),
    ("RQ2", "RQ2: Response quality", "rq2_score_by_turn"),
)

# Condensed table stacking the three companion-plot dimensions into one grid.
_RQ3_COMBINED_DIMENSION_BLOCKS: tuple[tuple[str, str, str], ...] = tuple(
    (dim, dimension_label(dim), dim) for dim in RQ3_GRAPH_DIMENSIONS
)
# Appendix: all-method, single-model tables split by research question.
_RQ3_RQ1_DIMENSION_BLOCKS: tuple[tuple[str, str, str], ...] = tuple(
    (dim, dimension_label(dim), dim) for dim in RQ1_DIMENSIONS
)
_RQ3_RQ2_DIMENSION_BLOCKS: tuple[tuple[str, str, str], ...] = tuple(
    (dim, dimension_label(dim), dim) for dim in RQ2_ALL_DIMENSIONS
)


def _score_by_turn_ids(df: pd.DataFrame) -> list[str]:
    if df.empty or "turn_id" not in df.columns:
        return []
    return [
        str(tid)
        for tid in sorted(df["turn_id"].unique().tolist(), key=lambda t: _turn_id_sort_key(str(t)))
    ]


def _score_by_turn_lookup(
    df: pd.DataFrame,
    turn_id: str,
    method: str,
) -> tuple[float, float, int] | None:
    """Return (mean, sem, n_turn_cohort) for one turn × method, or None if missing."""
    if df.empty:
        return None
    sub = df[(df["turn_id"].astype(str) == str(turn_id)) & (df["method"] == method)]
    if sub.empty:
        return None
    row = sub.iloc[0]
    n = row["n_turn_cohort"] if "n_turn_cohort" in sub.columns else row.get("n_conversations")
    return float(row["mean_score"]), float(row["sem"]), int(n) if pd.notna(n) else 0


def _best_mean_mask(means: list[float]) -> list[bool]:
    """True for every finite mean that equals the within-group maximum (raw values)."""
    finite = [m for m in means if not math.isnan(m)]
    if not finite:
        return [False] * len(means)
    best = max(finite)
    return [(not math.isnan(m)) and m == best for m in means]


def _union_turn_ids(frames: list[pd.DataFrame]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for df in frames:
        for tid in _score_by_turn_ids(df):
            if tid not in seen:
                seen.add(tid)
                ordered.append(tid)
    return sorted(ordered, key=_turn_id_sort_key)


def _rq3_score_frame(result: PaperModelResult, key: str) -> pd.DataFrame:
    """Return a by-turn mean±SEM frame for an RQ scalar key or a rubric dimension."""
    if key == "RQ1":
        return result.rq1_score_by_turn
    if key == "RQ2":
        return result.rq2_score_by_turn
    return result.dimension_score_by_turn.get(key, pd.DataFrame())


def _rq3_model_cells(
    df: pd.DataFrame,
    turn_id: str,
    methods: list[str],
) -> tuple[int | None, list[tuple[float, float] | None], list[bool]]:
    looked_list: list[tuple[float, float] | None] = []
    means: list[float] = []
    n_val: int | None = None
    for method in methods:
        looked = _score_by_turn_lookup(df, turn_id, method)
        if looked is None:
            looked_list.append(None)
            means.append(float("nan"))
            continue
        mean, sem, n = looked
        looked_list.append((mean, sem))
        means.append(mean)
        if n_val is None:
            n_val = n
    return n_val, looked_list, _best_mean_mask(means)


def _rq3_column_prefix(result: PaperModelResult, method: str) -> str:
    return f"{paper_model_slug(result.label)}_{paper_method_plain_abbrev(method)}"


def build_rq3_spotlight_score_table(
    results: list[PaperModelResult],
    methods: list[str],
    *,
    blocks: tuple[tuple[str, str, str], ...] = _RQ3_SCORE_TABLE_BLOCKS,
    id_column: str = "scalar",
) -> pd.DataFrame:
    """Wide side-by-side table of spotlight means ± SEM by turn.

    Bold flags are within-model, within-block maxima on the raw mean (ties all True).
    """
    if not methods or not results:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for key, _heading, _attr in blocks:
        turn_ids = _union_turn_ids([_rq3_score_frame(r, key) for r in results])
        for tid in turn_ids:
            row: dict[str, Any] = {id_column: key, "turn_id": tid, "n": pd.NA}
            for result in results:
                n_val, looked_list, bold_mask = _rq3_model_cells(
                    _rq3_score_frame(result, key), tid, methods
                )
                if n_val is not None and pd.isna(row["n"]):
                    row["n"] = n_val
                for method, looked, bold in zip(methods, looked_list, bold_mask, strict=True):
                    prefix = _rq3_column_prefix(result, method)
                    if looked is None:
                        row[f"{prefix}_mean"] = float("nan")
                        row[f"{prefix}_sem"] = float("nan")
                        row[prefix] = "—"
                        row[f"{prefix}_bold"] = False
                        continue
                    mean, sem = looked
                    row[f"{prefix}_mean"] = mean
                    row[f"{prefix}_sem"] = sem
                    row[prefix] = _format_mean_pm_sem(mean, sem)
                    row[f"{prefix}_bold"] = bool(bold)
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    columns = [id_column, "turn_id", "n"]
    for result in results:
        for method in methods:
            prefix = _rq3_column_prefix(result, method)
            columns.extend([prefix, f"{prefix}_mean", f"{prefix}_sem", f"{prefix}_bold"])
    return pd.DataFrame(rows)[columns]


def _rq3_uniform_n(
    results: list[PaperModelResult],
    methods: list[str],
    blocks: tuple[tuple[str, str, str], ...],
) -> int | None:
    """The single cohort size shared by every turn and block, or None if it varies.

    Turns are rows in the side-by-side layout, so ``n`` can only be lifted into the
    header when it is identical everywhere; otherwise callers keep it per row.
    """
    found: set[int] = set()
    for key, _heading, _attr in blocks:
        for tid in _union_turn_ids([_rq3_score_frame(r, key) for r in results]):
            for result in results:
                n_val, _looked, _bold = _rq3_model_cells(
                    _rq3_score_frame(result, key), tid, methods
                )
                if n_val is not None:
                    found.add(n_val)
    return found.pop() if len(found) == 1 else None


def _rq3_cmidrules(n_methods: int, n_models: int) -> str:
    parts: list[str] = []
    start = 2
    for _ in range(n_models):
        end = start + n_methods - 1
        parts.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    return " ".join(parts)


def render_rq3_spotlight_scores_latex(
    results: list[PaperModelResult],
    methods: list[str],
    *,
    blocks: tuple[tuple[str, str, str], ...] = _RQ3_SCORE_TABLE_BLOCKS,
    caption: str | None = None,
    label: str = "tab:rq3-scores-by-turn",
    n_in_header: bool = False,
) -> str:
    """One booktabs table: models side-by-side, within-model best bolded.

    With ``n_in_header`` the shared cohort size is stated once in the stub column
    instead of on every row; it falls back to per-row when ``n`` varies by turn.
    """
    if not methods or not results:
        return ""
    n_methods = len(methods)
    n_models = len(results)
    n_cols = 1 + n_methods * n_models
    colspec = "l" + "c" * (n_cols - 1)
    model_names = ", ".join(_latex_escape_text(r.label) for r in results)
    if caption is None:
        caption = (
            "RQ3 scalar means $\\pm$ SEM by turn. Columns are grouped by generation model "
            f"({model_names}). Bold marks the highest conversation-pooled mean within that "
            "model on that turn (RQ1 and RQ2 separately); ties are all bolded. $n$ is "
            "available-case among conversations with at least "
            f"{RQ3_WINDOW_TURNS} evaluated turns; only turns 1–{RQ3_WINDOW_TURNS} are shown."
        )
    group_headers = [" "] + [
        rf"\multicolumn{{{n_methods}}}{{c}}{{{_latex_escape_text(paper_model_group_label(r.label))}}}"
        for r in results
    ]
    shared_n = _rq3_uniform_n(results, methods, blocks) if n_in_header else None
    stub_header = f"Turn ($n={shared_n}$)" if shared_n is not None else "Turn ($n$)"
    method_headers = [stub_header] + [
        paper_method_latex_label(m) for _ in results for m in methods
    ]
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(group_headers) + r" \\",
        _rq3_cmidrules(n_methods, n_models),
        " & ".join(method_headers) + r" \\",
    ]
    wrote_body = False
    for key, heading, _attr in blocks:
        turn_ids = _union_turn_ids([_rq3_score_frame(r, key) for r in results])
        if not turn_ids:
            continue
        wrote_body = True
        lines.append(r"\midrule")
        if heading:
            lines.append(
                rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{_latex_escape_text(heading)}}}}} \\"
            )
        for tid in turn_ids:
            n_val: int | None = None
            cells: list[str] = []
            for result in results:
                found_n, looked_list, bold_mask = _rq3_model_cells(
                    _rq3_score_frame(result, key), tid, methods
                )
                if n_val is None and found_n is not None:
                    n_val = found_n
                for looked, bold in zip(looked_list, bold_mask, strict=True):
                    if looked is None:
                        cells.append("---")
                        continue
                    mean, sem = looked
                    cells.append(_format_mean_pm_sem(mean, sem, latex=True, bold=bold))
            if shared_n is not None:
                turn_cell = str(tid)
            else:
                turn_cell = f"{tid} (n={n_val})" if n_val is not None else str(tid)
            lines.append(" & ".join([turn_cell, *cells]) + r" \\")
    if not wrote_body:
        return ""
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_rq3_spotlight_scores_html(
    results: list[PaperModelResult],
    methods: list[str],
    *,
    blocks: tuple[tuple[str, str, str], ...] = _RQ3_SCORE_TABLE_BLOCKS,
    heading: str = "RQ3 scores by turn",
    n_in_header: bool = False,
) -> str:
    """HTML twin of a side-by-side RQ3 spotlight table."""
    if not methods or not results:
        return ""
    if all(_rq3_score_frame(r, key).empty for r in results for key, _h, _a in blocks):
        return ""
    n_methods = len(methods)
    n_cols = 1 + n_methods * len(results)
    shared_n = _rq3_uniform_n(results, methods, blocks) if n_in_header else None
    stub_header = "Turn (n)" if shared_n is None else f"Turn (n={shared_n})"
    parts: list[str] = []
    if heading:
        parts.append(f'<h3 class="subhead">{escape(heading)}</h3>')
    parts.extend([
        '<div class="table-scroll">',
        '<table class="data-table">',
        "<thead>",
        "<tr>",
        f'<th rowspan="2">{escape(stub_header)}</th>',
    ])
    for result in results:
        parts.append(
            f'<th colspan="{n_methods}">{escape(paper_model_group_label(result.label))}</th>'
        )
    parts.append("</tr><tr>")
    for _ in results:
        for method in methods:
            parts.append(f"<th>{paper_method_html_label(method)}</th>")
    parts.append("</tr></thead><tbody>")
    for key, block_heading, _attr in blocks:
        turn_ids = _union_turn_ids([_rq3_score_frame(r, key) for r in results])
        if not turn_ids:
            continue
        if block_heading:
            parts.append(
                f'<tr><th colspan="{n_cols}" style="text-align:left;position:static;">'
                f"{escape(block_heading)}</th></tr>"
            )
        for tid in turn_ids:
            n_val: int | None = None
            cell_html: list[str] = []
            for result in results:
                found_n, looked_list, bold_mask = _rq3_model_cells(
                    _rq3_score_frame(result, key), tid, methods
                )
                if n_val is None and found_n is not None:
                    n_val = found_n
                for looked, bold in zip(looked_list, bold_mask, strict=True):
                    if looked is None:
                        cell_html.append("<td>—</td>")
                        continue
                    mean, sem = looked
                    text = escape(_format_mean_pm_sem(mean, sem))
                    cell_html.append(
                        f"<td><strong>{text}</strong></td>" if bold else f"<td>{text}</td>"
                    )
            if shared_n is not None:
                turn_cell = str(tid)
            else:
                turn_cell = f"{tid} (n={n_val})" if n_val is not None else tid
            parts.append("<tr>")
            parts.append(f"<td>{escape(turn_cell)}</td>")
            parts.extend(cell_html)
            parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "\n".join(parts)


def _rq3_dimension_blocks(dimension: str) -> tuple[tuple[str, str, str], ...]:
    return ((dimension, "", dimension),)


def _rq3_dimension_caption(dimension: str, results: list[PaperModelResult]) -> str:
    model_names = ", ".join(_latex_escape_text(r.label) for r in results)
    metric = _latex_escape_text(dimension_label(dimension))
    return (
        f"RQ3 {metric} means $\\pm$ SEM by turn. Columns are grouped by generation model "
        f"({model_names}). Bold marks the highest conversation-pooled mean within that "
        "model on that turn; ties are all bolded. $n$ is available-case among "
        f"conversations with at least {RQ3_WINDOW_TURNS} evaluated turns; only turns "
        f"1–{RQ3_WINDOW_TURNS} are shown."
    )


def _rq3_combined_dimension_caption(
    results: list[PaperModelResult],
    *,
    shared_n: int | None = None,
) -> str:
    model_names = ", ".join(_latex_escape_text(r.label) for r in results)
    metrics = ", ".join(
        _latex_escape_text(dimension_label(dim)) for dim, _h, _a in _RQ3_COMBINED_DIMENSION_BLOCKS
    )
    n_note = (
        "is shared by every turn and dimension, so it is stated once in the header"
        if shared_n is not None
        else "is reported per turn"
    )
    return (
        f"RQ3 {metrics} means $\\pm$ SEM by turn, stacked as labelled row blocks. "
        f"Columns are grouped by generation model ({model_names}). Bold marks the highest "
        "conversation-pooled mean within that model on that turn, computed separately "
        "within each dimension block; ties are all bolded. $n$ is available-case among "
        f"conversations with at least {RQ3_WINDOW_TURNS} evaluated turns and {n_note}; "
        f"only turns 1–{RQ3_WINDOW_TURNS} are shown."
    )


def _rq3_appendix_all_methods_dimension_caption(
    result: PaperModelResult,
    *,
    rq: str,
    blocks: tuple[tuple[str, str, str], ...],
    shared_n: int | None = None,
) -> str:
    """Caption for a one-model, all-prompt, stacked-dimension appendix table."""
    metrics = ", ".join(
        _latex_escape_text(dimension_label(dim)) for dim, _h, _a in blocks
    )
    n_note = (
        "is shared by every turn and dimension, so it is stated once in the header"
        if shared_n is not None
        else "is reported per turn"
    )
    if rq == "rq1":
        rq_phrase = "RQ1 profile-adherence"
        extra = ""
    else:
        rq_phrase = "RQ2 quality and safety"
        extra = (
            " Safety is shown as its own block and is not part of the RQ2 quality scalar."
        )
    return (
        f"{rq_phrase} means $\\pm$ SEM by turn for {_latex_escape_text(result.label)}. "
        f"Metrics are {metrics}. Columns are all nine system prompts (Static and the "
        "eight personalized methods). Bold marks the highest conversation-pooled mean "
        "on that turn, computed separately within each dimension block; ties are all "
        f"bolded. $n$ is available-case among conversations with at least "
        f"{RQ3_WINDOW_TURNS} evaluated turns and {n_note}; only turns "
        f"1–{RQ3_WINDOW_TURNS} are shown.{extra}"
    )


def _rq3_method_column(method: str) -> str:
    return paper_method_plain_abbrev(method)


def _rq3_turn_ids_and_n(
    result: PaperModelResult,
    methods: list[str],
) -> tuple[list[str], list[int | None]]:
    """Shared turn order and cohort sizes (n is the conversation count, not scalar-specific)."""
    turn_ids = _union_turn_ids([
        _rq3_score_frame(result, scalar) for scalar, _h, _a in _RQ3_SCORE_TABLE_BLOCKS
    ])
    n_by_turn: list[int | None] = []
    for tid in turn_ids:
        n_val: int | None = None
        for scalar, _h, _a in _RQ3_SCORE_TABLE_BLOCKS:
            found_n, _, _ = _rq3_model_cells(_rq3_score_frame(result, scalar), tid, methods)
            if found_n is not None:
                n_val = found_n
                break
        n_by_turn.append(n_val)
    return turn_ids, n_by_turn


def build_rq3_single_model_score_table(
    result: PaperModelResult,
    methods: list[str],
) -> pd.DataFrame:
    """Methods × turns table of RQ1/RQ2 means ± SEM for one model."""
    if not methods:
        return pd.DataFrame()
    turn_ids, n_by_turn = _rq3_turn_ids_and_n(result, methods)
    if not turn_ids:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for scalar, _heading, _attr in _RQ3_SCORE_TABLE_BLOCKS:
        cells_by_turn: list[list[tuple[float, float] | None]] = []
        bold_by_turn: list[list[bool]] = []
        for tid in turn_ids:
            _n, looked_list, bold_mask = _rq3_model_cells(
                _rq3_score_frame(result, scalar), tid, methods
            )
            cells_by_turn.append(looked_list)
            bold_by_turn.append(bold_mask)
        for method_idx, method in enumerate(methods):
            row: dict[str, Any] = {
                "scalar": scalar,
                "method": method,
                "label": paper_method_plain_abbrev(method),
            }
            for tid, n_val, looked_list, bold_mask in zip(
                turn_ids, n_by_turn, cells_by_turn, bold_by_turn, strict=True
            ):
                prefix = str(tid)
                row[f"n_{prefix}"] = n_val if n_val is not None else pd.NA
                looked = looked_list[method_idx]
                bold = bold_mask[method_idx]
                if looked is None:
                    row[f"{prefix}_mean"] = float("nan")
                    row[f"{prefix}_sem"] = float("nan")
                    row[prefix] = "—"
                    row[f"{prefix}_bold"] = False
                    continue
                mean, sem = looked
                row[f"{prefix}_mean"] = mean
                row[f"{prefix}_sem"] = sem
                row[prefix] = _format_mean_pm_sem(mean, sem)
                row[f"{prefix}_bold"] = bool(bold)
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    columns = ["scalar", "method", "label"]
    for tid in turn_ids:
        prefix = str(tid)
        columns.extend([
            f"n_{prefix}", prefix, f"{prefix}_mean", f"{prefix}_sem", f"{prefix}_bold",
        ])
    return pd.DataFrame(rows)[columns]


def render_rq3_single_model_scores_latex(
    result: PaperModelResult,
    methods: list[str],
    *,
    caption_note: str,
    label: str,
) -> str:
    """One-model booktabs table: methods as rows, turns as columns, column-best bolded."""
    if not methods:
        return ""
    turn_ids, n_by_turn = _rq3_turn_ids_and_n(result, methods)
    if not turn_ids:
        return ""
    n_cols = 1 + len(turn_ids)
    colspec = "l" + "c" * len(turn_ids)
    caption = (
        f"RQ3 scalar means $\\pm$ SEM by turn for {_latex_escape_text(result.label)}. "
        f"{caption_note} Columns are turns. Bold marks the highest conversation-pooled "
        "mean in that turn (RQ1 and RQ2 separately); ties are all bolded. $n$ is "
        "available-case among conversations with at least "
        f"{RQ3_WINDOW_TURNS} evaluated turns; only turns 1–{RQ3_WINDOW_TURNS} are shown."
    )
    turn_headers = ["Prompt"] + [str(tid) for tid in turn_ids]
    n_headers = ["$n$"] + [str(n) if n is not None else "---" for n in n_by_turn]
    lines = [
        "% Requires \\usepackage{booktabs,graphicx}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        rf" & \multicolumn{{{len(turn_ids)}}}{{c}}{{Turn}} \\",
        _rq3_cmidrules(len(turn_ids), 1),
        " & ".join(turn_headers) + r" \\",
        " & ".join(n_headers) + r" \\",
    ]
    for scalar, heading, _attr in _RQ3_SCORE_TABLE_BLOCKS:
        df = _rq3_score_frame(result, scalar)
        if not _score_by_turn_ids(df):
            continue
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{heading}}}}} \\")
        cells_by_turn: list[list[tuple[float, float] | None]] = []
        bold_by_turn: list[list[bool]] = []
        for tid in turn_ids:
            _n, looked_list, bold_mask = _rq3_model_cells(df, tid, methods)
            cells_by_turn.append(looked_list)
            bold_by_turn.append(bold_mask)
        for method_idx, method in enumerate(methods):
            cells: list[str] = [paper_method_latex_label(method)]
            for looked_list, bold_mask in zip(cells_by_turn, bold_by_turn, strict=True):
                looked = looked_list[method_idx]
                bold = bold_mask[method_idx]
                if looked is None:
                    cells.append("---")
                    continue
                mean, sem = looked
                cells.append(_format_mean_pm_sem(mean, sem, latex=True, bold=bold))
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_rq3_single_model_scores_html(
    result: PaperModelResult,
    methods: list[str],
    *,
    heading: str,
) -> str:
    """HTML twin of a one-model RQ3 table with turns as columns."""
    if not methods:
        return ""
    turn_ids, n_by_turn = _rq3_turn_ids_and_n(result, methods)
    if not turn_ids:
        return ""
    n_cols = 1 + len(turn_ids)
    parts: list[str] = [
        f'<h3 class="subhead">{escape(heading)}</h3>',
        '<div class="table-scroll">',
        '<table class="data-table">',
        "<thead>",
        f'<tr><th></th><th colspan="{len(turn_ids)}">Turn</th></tr>',
        "<tr><th>Prompt</th>",
    ]
    for tid in turn_ids:
        parts.append(f"<th>{escape(str(tid))}</th>")
    parts.append("</tr><tr><th>n</th>")
    for n_val in n_by_turn:
        parts.append(f"<th>{escape(str(n_val) if n_val is not None else '—')}</th>")
    parts.append("</tr></thead><tbody>")
    for scalar, block_heading, _attr in _RQ3_SCORE_TABLE_BLOCKS:
        df = _rq3_score_frame(result, scalar)
        if not _score_by_turn_ids(df):
            continue
        parts.append(
            f'<tr><th colspan="{n_cols}" style="text-align:left;position:static;">'
            f"{escape(block_heading)}</th></tr>"
        )
        cells_by_turn: list[list[tuple[float, float] | None]] = []
        bold_by_turn: list[list[bool]] = []
        for tid in turn_ids:
            _n, looked_list, bold_mask = _rq3_model_cells(df, tid, methods)
            cells_by_turn.append(looked_list)
            bold_by_turn.append(bold_mask)
        for method_idx, method in enumerate(methods):
            parts.append("<tr>")
            parts.append(f"<td>{paper_method_html_label(method)}</td>")
            for looked_list, bold_mask in zip(cells_by_turn, bold_by_turn, strict=True):
                looked = looked_list[method_idx]
                bold = bold_mask[method_idx]
                if looked is None:
                    parts.append("<td>—</td>")
                    continue
                mean, sem = looked
                text = escape(_format_mean_pm_sem(mean, sem))
                parts.append(
                    f"<td><strong>{text}</strong></td>" if bold else f"<td>{text}</td>"
                )
            parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "\n".join(parts)


def _write_tex(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "% Auto-generated by spikes/biomedical_persona_eval_paper.py\n"
        + body.lstrip()
        + ("" if body.endswith("\n") else "\n"),
        encoding="utf-8",
    )


def _save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    df.to_json(out_dir / f"{name}.json", orient="records", indent=2)


def save_paper_tables(report: PaperReport, tables_root: Path) -> None:
    out_dir = tables_root / "paper"
    _save_table(report.selection.justification, out_dir, "spotlight_selection")
    _save_dataset_inventory(report.dataset_inventory, out_dir)
    _save_cohort_inventory(report.cohort_inventory, out_dir)
    _save_mashqa_appendix(report.mashqa_appendix, out_dir)
    spotlight = [m for m in report.selection.spotlight if m]
    all_method_tex: list[str] = []
    appendix_dim_tex: list[str] = []
    inventory_tex: list[str] = []
    inventory_by_length_tex: list[str] = []
    for result in report.model_results:
        model_dir = out_dir / result.label.replace("/", "_")
        _save_table(result.rq1_dimension_stats, model_dir, "rq1_dimension_stats")
        _save_table(result.rq2_dimension_stats, model_dir, "rq2_dimension_stats")
        rq1_length = concat_length_stats(result.rq1_dimension_stats_by_length)
        if not rq1_length.empty:
            _save_table(rq1_length, model_dir, "rq1_dimension_stats_by_length")
        rq2_length = concat_length_stats(result.rq2_dimension_stats_by_length)
        if not rq2_length.empty:
            _save_table(rq2_length, model_dir, "rq2_dimension_stats_by_length")
        _save_table(result.rq1_vs_static, model_dir, "rq1_vs_static")
        _save_table(result.rq2_vs_static, model_dir, "rq2_vs_static")
        _save_table(result.rq1_scalar_vs_static, model_dir, "rq1_scalar_vs_static")
        _save_table(result.rq2_scalar_vs_static, model_dir, "rq2_scalar_vs_static")
        _save_table(result.rq1_delta_by_turn, model_dir, "rq1_delta_by_turn")
        _save_table(result.rq2_delta_by_turn, model_dir, "rq2_delta_by_turn")
        _save_table(result.rq1_delta_by_turn_unbalanced, model_dir, "rq1_delta_by_turn_unbalanced")
        _save_table(result.rq2_delta_by_turn_unbalanced, model_dir, "rq2_delta_by_turn_unbalanced")
        _save_table(result.rq1_delta_by_turn_balanced, model_dir, "rq1_delta_by_turn_balanced")
        _save_table(result.rq2_delta_by_turn_balanced, model_dir, "rq2_delta_by_turn_balanced")
        _save_table(result.rq1_score_by_turn, model_dir, "rq1_score_by_turn")
        _save_table(result.rq2_score_by_turn, model_dir, "rq2_score_by_turn")
        _save_table(result.rq1_score_by_turn_unbalanced, model_dir, "rq1_score_by_turn_unbalanced")
        _save_table(result.rq2_score_by_turn_unbalanced, model_dir, "rq2_score_by_turn_unbalanced")
        dim_frames = [
            df.assign(dimension=dim)
            for dim, df in result.dimension_score_by_turn.items()
            if not df.empty
        ]
        if dim_frames:
            stacked = pd.concat(dim_frames, ignore_index=True)
            cols = ["dimension"] + [c for c in stacked.columns if c != "dimension"]
            _save_table(stacked[cols], model_dir, "dimension_score_by_turn")
        _save_table(result.rq1_early_late, model_dir, "rq1_early_late_delta")
        _save_table(result.rq2_early_late, model_dir, "rq2_early_late_delta")
        _save_table(result.rq1_early_late_unbalanced, model_dir, "rq1_early_late_delta_unbalanced")
        _save_table(result.rq2_early_late_unbalanced, model_dir, "rq2_early_late_delta_unbalanced")
        all_methods = paper_candidate_methods(result.methods)
        slug = paper_model_slug(result.label).lower()
        for rq_key, name, dims, vs_df, stats_df in (
            ("rq1", "rq1_inventory", RQ1_DIMENSIONS, result.rq1_vs_static, result.rq1_dimension_stats),
            ("rq2", "rq2_inventory", RQ2_ALL_DIMENSIONS, result.rq2_vs_static, result.rq2_dimension_stats),
        ):
            inventory = _inventory_table(
                vs_df, stats_df, methods=all_methods, dimensions=dims,
            )
            if inventory.empty:
                continue
            _save_table(inventory, model_dir, name)
            inv_tex = render_inventory_latex(
                result,
                inventory,
                rq=rq_key,
                dimensions=dims,
                methods=all_methods,
                label=f"tab:{name.replace('_', '-')}-{slug}",
            )
            if not inv_tex:
                continue
            _write_tex(model_dir / f"{name}.tex", inv_tex)
            inventory_tex.append(f"% --- {result.label} / {rq_key.upper()} ---")
            inventory_tex.append(inv_tex.rstrip())
            inventory_tex.append("")
        for length in PAPER_SPOTLIGHT_LENGTHS:
            for rq_key, name_prefix, dims, vs_by_len, stats_by_len in (
                (
                    "rq1",
                    "rq1_inventory",
                    RQ1_DIMENSIONS,
                    result.rq1_vs_static_by_length,
                    result.rq1_dimension_stats_by_length,
                ),
                (
                    "rq2",
                    "rq2_inventory",
                    RQ2_ALL_DIMENSIONS,
                    result.rq2_vs_static_by_length,
                    result.rq2_dimension_stats_by_length,
                ),
            ):
                stats_df = stats_by_len.get(length)
                vs_df = vs_by_len.get(length)
                if stats_df is None or stats_df.empty:
                    continue
                if vs_df is None:
                    vs_df = pd.DataFrame()
                inventory = _inventory_table(
                    vs_df, stats_df, methods=all_methods, dimensions=dims,
                )
                if inventory.empty:
                    continue
                name = f"{name_prefix}_{length}turn"
                _save_table(inventory, model_dir, name)
                inv_tex = render_inventory_latex(
                    result,
                    inventory,
                    rq=rq_key,
                    dimensions=dims,
                    methods=all_methods,
                    label=f"tab:{name.replace('_', '-')}-{slug}",
                    num_turns=length,
                )
                if not inv_tex:
                    continue
                _write_tex(model_dir / f"{name}.tex", inv_tex)
                inventory_by_length_tex.append(
                    f"% --- {result.label} / {rq_key.upper()} / {length}-turn ---"
                )
                inventory_by_length_tex.append(inv_tex.rstrip())
                inventory_by_length_tex.append("")
        all_wide = build_rq3_single_model_score_table(result, all_methods)
        _save_table(all_wide, model_dir, "rq3_all_methods_scores_by_turn")
        all_tex = render_rq3_single_model_scores_latex(
            result,
            all_methods,
            caption_note=(
                "Rows are all nine system prompts (Static and the eight personalized methods)."
            ),
            label=f"tab:rq3-scores-all-methods-{paper_model_slug(result.label).lower()}",
        )
        _write_tex(model_dir / "rq3_all_methods_scores_by_turn.tex", all_tex)
        all_method_tex.append(f"% --- {result.label} ---")
        all_method_tex.append(all_tex.rstrip())
        all_method_tex.append("")
        for rq_key, name, blocks in (
            ("rq1", "rq3_all_methods_rq1_dimensions_by_turn", _RQ3_RQ1_DIMENSION_BLOCKS),
            ("rq2", "rq3_all_methods_rq2_dimensions_by_turn", _RQ3_RQ2_DIMENSION_BLOCKS),
        ):
            dim_wide = build_rq3_spotlight_score_table(
                [result], all_methods, blocks=blocks, id_column="dimension",
            )
            if dim_wide.empty:
                continue
            _save_table(dim_wide, model_dir, name)
            shared_n = _rq3_uniform_n([result], all_methods, blocks)
            rq_tex = render_rq3_spotlight_scores_latex(
                [result],
                all_methods,
                blocks=blocks,
                caption=_rq3_appendix_all_methods_dimension_caption(
                    result, rq=rq_key, blocks=blocks, shared_n=shared_n,
                ),
                label=f"tab:{name.replace('_', '-')}-{slug}",
                n_in_header=True,
            )
            if not rq_tex:
                continue
            _write_tex(model_dir / f"{name}.tex", rq_tex)
            appendix_dim_tex.append(f"% --- {result.label} / {rq_key.upper()} ---")
            appendix_dim_tex.append(rq_tex.rstrip())
            appendix_dim_tex.append("")
    wide = build_rq3_spotlight_score_table(report.model_results, spotlight)
    _save_table(wide, out_dir, "rq3_spotlight_scores_by_turn")
    _write_tex(
        out_dir / "rq3_spotlight_scores_by_turn.tex",
        render_rq3_spotlight_scores_latex(report.model_results, spotlight),
    )
    combined_wide = build_rq3_spotlight_score_table(
        report.model_results,
        spotlight,
        blocks=_RQ3_COMBINED_DIMENSION_BLOCKS,
        id_column="dimension",
    )
    if not combined_wide.empty:
        _save_table(combined_wide, out_dir, "rq3_spotlight_scores_by_turn_combined")
        combined_tex = render_rq3_spotlight_scores_latex(
            report.model_results,
            spotlight,
            blocks=_RQ3_COMBINED_DIMENSION_BLOCKS,
            caption=_rq3_combined_dimension_caption(
                report.model_results,
                shared_n=_rq3_uniform_n(
                    report.model_results, spotlight, _RQ3_COMBINED_DIMENSION_BLOCKS
                ),
            ),
            label="tab:rq3-scores-by-turn-combined",
            n_in_header=True,
        )
        if combined_tex:
            _write_tex(
                out_dir / "rq3_spotlight_scores_by_turn_combined.tex", combined_tex
            )
    dim_tex: list[str] = []
    for dim in RQ3_TABLE_DIMENSIONS:
        blocks = _rq3_dimension_blocks(dim)
        dim_wide = build_rq3_spotlight_score_table(
            report.model_results, spotlight, blocks=blocks, id_column="dimension",
        )
        if dim_wide.empty:
            continue
        _save_table(dim_wide, out_dir, f"rq3_spotlight_scores_by_turn_{dim}")
        tex = render_rq3_spotlight_scores_latex(
            report.model_results,
            spotlight,
            blocks=blocks,
            caption=_rq3_dimension_caption(dim, report.model_results),
            label=f"tab:rq3-scores-by-turn-{dim.replace('_', '-')}",
        )
        if not tex:
            continue
        _write_tex(out_dir / f"rq3_spotlight_scores_by_turn_{dim}.tex", tex)
        dim_tex.append(f"% --- {dim} ({dimension_label(dim)}) ---")
        dim_tex.append(tex.rstrip())
        dim_tex.append("")
    if dim_tex:
        _write_tex(
            out_dir / "rq3_spotlight_dimension_scores_by_turn.tex",
            "\n".join(dim_tex).rstrip() + "\n",
        )
    if all_method_tex:
        _write_tex(
            out_dir / "rq3_all_methods_scores_by_turn.tex",
            "\n".join(all_method_tex).rstrip() + "\n",
        )
    if appendix_dim_tex:
        _write_tex(
            out_dir / "rq3_all_methods_dimension_scores_by_turn.tex",
            "\n".join(appendix_dim_tex).rstrip() + "\n",
        )
    if inventory_tex:
        _write_tex(
            out_dir / "rq1_rq2_inventories.tex",
            "\n".join(inventory_tex).rstrip() + "\n",
        )
    if inventory_by_length_tex:
        _write_tex(
            out_dir / "rq1_rq2_inventories_by_length.tex",
            "\n".join(inventory_by_length_tex).rstrip() + "\n",
        )


def _inventory_table(
    vs_static: pd.DataFrame,
    stats: pd.DataFrame,
    *,
    methods: list[str],
    dimensions: list[str],
) -> pd.DataFrame:
    """Join means with Δ vs. static; rows follow *dimensions* then canonical *methods*."""
    if stats.empty:
        return pd.DataFrame()
    delta_cols = [
        "dimension", "method", "mean_delta", "sem_delta", "rank_biserial",
        "p_value", "p_adj", "significant", "n_paired", "low_power",
    ]
    if vs_static.empty or not set(delta_cols).issubset(vs_static.columns):
        merged = stats.copy()
        for col in delta_cols:
            if col not in merged.columns:
                merged[col] = pd.NA
    else:
        merged = stats.merge(vs_static[delta_cols], on=["dimension", "method"], how="left")
    dim_rank = {dim: i for i, dim in enumerate(dimensions)}
    method_rank = {method: i for i, method in enumerate(methods)}
    merged = merged[
        merged["dimension"].isin(dim_rank) & merged["method"].isin(method_rank)
    ].copy()
    if merged.empty:
        return merged
    merged["_d"] = merged["dimension"].map(dim_rank)
    merged["_m"] = merged["method"].map(method_rank)
    return (
        merged.sort_values(["_d", "_m"], kind="mergesort")
        .drop(columns=["_d", "_m"])
        .reset_index(drop=True)
    )


def render_inventory_latex(
    result: PaperModelResult,
    inventory: pd.DataFrame,
    *,
    rq: str,
    dimensions: list[str],
    methods: list[str],
    label: str,
    num_turns: int | None = None,
) -> str:
    """One-model booktabs inventory: dimension blocks, canonical method rows."""
    if inventory.empty or not methods or not dimensions:
        return ""
    n_tests = int(inventory["p_adj"].notna().sum()) if "p_adj" in inventory.columns else 0
    if rq == "rq1":
        rq_phrase = "RQ1 profile-adherence"
        extra = ""
    else:
        rq_phrase = "RQ2 quality and safety"
        extra = (
            " Safety is included as its own block and is not part of the RQ2 quality scalar."
        )
    if num_turns is None:
        cohort_note = ""
    else:
        cohort_note = (
            f" Restricted to conversations with exactly {num_turns} evaluated turns "
            f"($n={result.n_conversations_by_length.get(num_turns, '?')}$), matching the "
            "RQ1 / RQ2 spotlight-by-length panels."
        )
    caption = (
        f"{rq_phrase} inventory for {_latex_escape_text(result.label)}. "
        "Rows are all nine system prompts (Static and the eight personalized methods) "
        "within each dimension, in canonical order. Mean $\\pm$ SEM is the "
        "conversation-level score. $\\Delta$ is the paired mean difference vs.\\ Static; "
        "$r_{rb}$ is the rank-biserial effect size of that paired difference. "
        "$p_{\\mathrm{adj}}$ is Holm-adjusted within this table "
        f"({n_tests} tests: personalized methods $\\times$ dimensions). "
        "$^*$ marks $p_{\\mathrm{adj}} < 0.05$. $n$ is conversations contributing to "
        f"the mean.{cohort_note}{extra}"
    )
    n_cols = 6
    colspec = "lccccc"
    headers = [
        "Prompt",
        "$n$",
        r"Mean $\pm$ SEM",
        r"$\Delta$ vs.\ Static",
        r"$r_{rb}$",
        r"$p_{\mathrm{adj}}$",
    ]
    lines = [
        "% Requires \\usepackage{booktabs,graphicx}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    wrote_body = False
    for dim in dimensions:
        block = inventory[inventory["dimension"] == dim]
        if block.empty:
            continue
        wrote_body = True
        lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{_latex_escape_text(dimension_label(dim))}}}}} \\"
        )
        for method in methods:
            sub = block[block["method"] == method]
            if sub.empty:
                continue
            row = sub.iloc[0]
            n_val = row["n_conversations"] if "n_conversations" in sub.columns else pd.NA
            n_cell = "---" if pd.isna(n_val) else str(int(n_val))
            sig = bool(row["significant"]) if pd.notna(row.get("significant", pd.NA)) else False
            cells = [
                paper_method_latex_label(method),
                n_cell,
                _format_mean_pm_sem(row["mean_score"], row["sem"], latex=True),
                _format_signed_pm_sem(row["mean_delta"], row["sem_delta"], latex=True),
                _format_rank_biserial(row["rank_biserial"], latex=True),
                _format_p_adj(row["p_adj"], latex=True, star=sig),
            ]
            lines.append(" & ".join(cells) + r" \\")
    if not wrote_body:
        return ""
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def _format_count_value(value: float, *, latex: bool = False) -> str:
    if pd.isna(value):
        return "---" if latex else "—"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _cohort_count_row_order(counts: pd.DataFrame) -> list[tuple[str, str, str]]:
    seen: list[tuple[str, str, str]] = []
    keys: set[tuple[str, str]] = set()
    for _, row in counts.iterrows():
        key = (str(row["category"]), str(row["item"]))
        if key in keys:
            continue
        keys.add(key)
        seen.append((key[0], key[1], str(row["row_label"])))
    return seen


def _cohort_count_latex_label(category: str, item: str, row_label: str) -> str:
    if category == "rq3" and item == "ge_8":
        return rf"$\geq${RQ3_WINDOW_TURNS}-turn (RQ3 window)"
    if category == "trim" and item == "n_trimmed":
        return r"Trimmed (\texttt{trimmed\_turns}$>$0)"
    return _latex_escape_text(row_label)


def render_cohort_counts_latex(inventory: CohortInventory) -> str:
    counts = inventory.counts
    if counts.empty:
        return ""
    models = list(dict.fromkeys(counts["label"].tolist()))
    order = _cohort_count_row_order(counts)
    lookup: dict[tuple[str, str, str], float] = {}
    for _, row in counts.iterrows():
        lookup[(str(row["label"]), str(row["category"]), str(row["item"]))] = float(row["value"])
    colspec = "l" + "c" * len(models)
    caption = (
        "Unique conversations per generation model. Length-split figures use every "
        "conversation of that exact evaluated-turn count. "
        r"Trimmed turns are trailing QA turns dropped to fit the context window and "
        r"are not counted in conversation length. "
        f"The RQ3 window is conversations with at least {RQ3_WINDOW_TURNS} evaluated turns."
    )
    headers = ["Cohort"] + [_latex_escape_text(name) for name in models]
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{" + caption + "}",
        r"\label{tab:cohort-counts}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    last_category = ""
    for category, item, row_label in order:
        if last_category and category != last_category:
            lines.append(r"\midrule")
        last_category = category
        cells = [_cohort_count_latex_label(category, item, row_label)]
        for name in models:
            value = lookup.get((name, category, item), 0.0)
            cells.append(_format_count_value(value, latex=True))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_length_figure_counts_latex(inventory: CohortInventory) -> str:
    counts = inventory.length_figure_counts
    if counts.empty:
        return ""
    models = list(dict.fromkeys(counts["label"].tolist()))
    lengths = sorted({int(v) for v in counts["num_turns"].tolist()})
    lookup = {
        (int(row["num_turns"]), str(row["label"])): int(row["n"])
        for _, row in counts.iterrows()
    }
    colspec = "l" + "c" * len(models)
    caption = (
        "Conversations used in the RQ1 / RQ2 spotlight-by-length figures. Each panel "
        "includes every conversation of that exact evaluated-turn count."
    )
    headers = ["Turns"] + [_latex_escape_text(name) for name in models]
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{" + caption + "}",
        r"\label{tab:length-figure-cohort}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for length in lengths:
        cells = [str(length)] + [
            str(lookup.get((length, name), 0)) for name in models
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_length_figure_ids_latex(inventory: CohortInventory) -> str:
    ids = inventory.length_figure_ids
    if ids.empty:
        return ""
    model_cols = [
        col for col in ids.columns
        if col not in {"num_turns", "conversation_id"}
    ]
    caption = (
        "Conversation IDs used in the RQ1 / RQ2 spotlight-by-length figures. "
        "A check mark means that generation model includes the conversation in the "
        "corresponding length panel. Every conversation of that evaluated-turn count "
        "is included."
    )
    headers = ["Turns", "Conversation ID"] + [
        _latex_escape_text(col) for col in model_cols
    ]
    colspec = "ll" + "c" * len(model_cols)
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{" + caption + "}",
        r"\label{tab:length-figure-ids}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    last_length: int | None = None
    ordered = ids.sort_values(["num_turns", "conversation_id"])
    for _, row in ordered.iterrows():
        length = int(row["num_turns"])
        if last_length is not None and length != last_length:
            lines.append(r"\midrule")
        last_length = length
        cells = [
            str(length),
            _latex_escape_text(str(row["conversation_id"])),
        ]
        for col in model_cols:
            cells.append("Y" if bool(row[col]) else "---")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def _format_token_stat(
    mean: float,
    sd: float,
    median: float | None = None,
    *,
    latex: bool = False,
) -> str:
    """Token-count cell as mean ± SD, optionally with the median in parentheses."""
    if pd.isna(mean):
        return "---" if latex else "—"
    pm = r" $\pm$ " if latex else " ± "
    text = f"{mean:.1f}" if pd.isna(sd) else f"{mean:.1f}{pm}{sd:.1f}"
    if median is not None and not pd.isna(median):
        text += f" ({median:.0f})"
    return text


def _format_turn_range(minimum: float, maximum: float, *, latex: bool = False) -> str:
    if pd.isna(minimum) or pd.isna(maximum):
        return "---" if latex else "—"
    if int(minimum) == int(maximum):
        return str(int(minimum))
    dash = "--" if latex else "–"
    return f"{int(minimum)}{dash}{int(maximum)}"


def _dataset_block_labels(frame: pd.DataFrame) -> tuple[list[str], bool]:
    """Block labels for a dataset table and whether to print block headers."""
    labels = [str(name) for name in dict.fromkeys(frame["label"].tolist())]
    return labels, labels != [DATASET_ALL_MODELS_LABEL]


def _dataset_models_note(frame: pd.DataFrame) -> str:
    """Caption sentence stating whether the models share one evaluated cohort."""
    labels, per_model = _dataset_block_labels(frame)
    if per_model and len(labels) == 1:
        return ""
    if per_model:
        return (
            " Rows are grouped by generation model, whose evaluated cohorts differ "
            "because trimming removed different turns."
        )
    return (
        " Every generation model evaluated the same conversations and turns, so this "
        "is a single cohort rather than one block per model."
    )


def _dataset_source_note(inventory: DatasetInventory, *, latex: bool = False) -> str:
    """Caption sentence naming where the context text came from."""
    encoding = (
        _latex_escape_text(_TOKEN_ENCODING_NAME) if latex else _TOKEN_ENCODING_NAME
    )
    note = (
        f" Token counts are approximate (fixed tiktoken {encoding} encoding on the "
        "raw text, excluding prompt scaffolding)."
    )
    if inventory.source_path is None:
        return note + (
            " Retrieved-context token columns are omitted because the generation "
            "input file could not be located; result files keep only the document count."
        )
    name = inventory.source_path.name
    note += (
        " Context text is joined from "
        + (rf"\texttt{{{_latex_escape_text(name)}}}" if latex else name)
        + " on conversation id."
    )
    if inventory.n_missing_context:
        note += (
            f" {inventory.n_missing_context} conversation(s) had no match there and "
            "are blank in the context columns."
        )
    return note


def render_dataset_composition_latex(
    inventory: DatasetInventory,
    *,
    table_prefix: str = "dataset",
    caption_prefix: str = "",
) -> str:
    """Main-text dataset composition table: one row block per generation model."""
    composition = inventory.composition
    if composition.empty:
        return ""
    show_context = inventory.has_context_tokens
    headers = [
        "Conv.",
        "Turns",
        "Turns/conv",
        "Range",
        "Query tok.",
        "Ref.\\ resp.\\ tok.",
        "Ctx.\\ docs",
    ]
    if show_context:
        headers.append("Ctx.\\ tok.")
    colspec = "l" + "c" * (len(headers) - 1)
    caption = (
        caption_prefix
        + "Composition of the evaluated conversations. Turn counts are evaluated turns, "
        "i.e.\\ after trailing turns are trimmed to fit the context window, so they can "
        "be shorter than the source conversation. Query and reference-response cells "
        "are per turn; context cells are per conversation, because the retrieved "
        "document set is conversation-level and is re-injected on every turn. Cells "
        "are mean $\\pm$ SD with the median in parentheses; SD rather than SEM because "
        "these describe the corpus rather than estimate a mean."
        + _dataset_models_note(composition)
        + _dataset_source_note(inventory, latex=True)
    )
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{tab:" + table_prefix + "-composition}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    labels, per_model_blocks = _dataset_block_labels(composition)
    for label in labels:
        block = composition[composition["label"] == label]
        lines.append(r"\midrule")
        if per_model_blocks:
            lines.append(
                rf"\multicolumn{{{len(headers)}}}{{l}}{{\textit{{{_latex_escape_text(label)}}}}} \\"
            )
        for _, row in block.iterrows():
            cells = [
                str(int(row["n_conversations"])),
                str(int(row["n_turns"])),
                _format_token_stat(row["turns_mean"], row["turns_sd"], latex=True),
                _format_turn_range(row["turns_min"], row["turns_max"], latex=True),
                _format_token_stat(
                    row["query_tokens_mean"],
                    row["query_tokens_sd"],
                    row["query_tokens_median"],
                    latex=True,
                ),
                _format_token_stat(
                    row["reference_tokens_mean"],
                    row["reference_tokens_sd"],
                    row["reference_tokens_median"],
                    latex=True,
                ),
                _format_token_stat(
                    row["context_docs_mean"], row["context_docs_sd"], latex=True
                ),
            ]
            if show_context:
                cells.append(
                    _format_token_stat(
                        row["context_tokens_mean"],
                        row["context_tokens_sd"],
                        row["context_tokens_median"],
                        latex=True,
                    )
                )
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_dataset_length_latex(
    inventory: DatasetInventory,
    *,
    table_prefix: str = "dataset",
    caption_prefix: str = "",
) -> str:
    """Evaluated conversations by exact turn count."""
    lengths = inventory.length_by_dataset
    if lengths.empty:
        return ""
    caption = (
        caption_prefix
        + "Evaluated conversations by exact turn count. Length is the number of "
        "evaluated turns after context-window trimming; trailing turns dropped to "
        "fit the window are not counted."
        + _dataset_models_note(lengths)
    )
    headers = ["Turns", "$n$"]
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{" + caption + "}",
        r"\label{tab:" + table_prefix + "-lengths}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    lookup = {
        (str(row["label"]), int(row["num_turns"])): int(row["n"])
        for _, row in lengths.iterrows()
    }
    labels, per_model_blocks = _dataset_block_labels(lengths)
    for label in labels:
        block = lengths[lengths["label"] == label]
        lines.append(r"\midrule")
        if per_model_blocks:
            lines.append(
                rf"\multicolumn{{2}}{{l}}{{\textit{{{_latex_escape_text(label)}}}}} \\"
            )
        turn_counts = sorted({int(v) for v in block["num_turns"].tolist()})
        for length in turn_counts:
            lines.append(
                f"{length} & {lookup.get((label, length), 0)} \\\\"
            )
        total = sum(lookup.get((label, length), 0) for length in turn_counts)
        lines.append(r"\cmidrule(lr){1-2}")
        lines.append(rf"\textit{{All}} & {total} \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_dataset_personas_latex(
    inventory: DatasetInventory,
    *,
    table_prefix: str = "dataset",
    caption_prefix: str = "",
) -> str:
    """Assigned JSONL persona roles by exact evaluated-turn count."""
    personas = inventory.personas_by_length
    if personas.empty:
        return ""
    caption = (
        caption_prefix
        + "Assigned user roles in the evaluated conversations, by exact evaluated-turn "
        "count. Each conversation contributes one role from the source conversation "
        "file. Trailing turns dropped to fit the context window are not counted."
        + _dataset_models_note(personas)
    )
    if inventory.n_missing_persona:
        caption += (
            f" {inventory.n_missing_persona} conversation(s) had no role in the source "
            "file and are counted as unknown."
        )
    lengths = sorted({int(v) for v in personas["num_turns"].tolist()})
    roles = sorted(
        dict.fromkeys(str(role) for role in personas["role"].tolist()),
        key=_persona_role_sort_key,
    )
    lookup = {
        (str(row["label"]), str(row["role"]), int(row["num_turns"])): int(row["n"])
        for _, row in personas.iterrows()
    }
    labels, per_model_blocks = _dataset_block_labels(personas)
    n_cols = 1 + len(lengths) + 1
    headers = ["Role"] + [str(length) for length in lengths] + ["All"]
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{tab:" + table_prefix + "-personas}",
        r"\begin{tabular}{l" + "c" * (n_cols - 1) + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    for label in labels:
        lines.append(r"\midrule")
        if per_model_blocks:
            lines.append(
                rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{_latex_escape_text(label)}}}}} \\"
            )
        col_totals = [0] * len(lengths)
        for role in roles:
            cells = [_latex_escape_text(_persona_role_label(role))]
            row_total = 0
            for i, length in enumerate(lengths):
                n = lookup.get((label, role, length), 0)
                cells.append(str(n))
                row_total += n
                col_totals[i] += n
            cells.append(str(row_total))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\cmidrule(lr){1-" + str(n_cols) + "}")
        grand = sum(col_totals)
        lines.append(
            " & ".join(
                [r"\textit{All}"] + [str(n) for n in col_totals] + [str(grand)]
            )
            + r" \\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


_MASHQA_APPENDIX_CAPTION_PREFIX = (
    "MASH-QA conversations, excluded from the main results because the corpus is "
    "almost entirely 4-turn and its assigned personas skew toward patients and "
    "caregivers rather than the full role set evaluated on BioASQ. "
)


def _render_mashqa_rq_table_latex(appendix: MashqaAppendix, model: str, *, rq: str) -> str:
    """One RQ1/RQ2 inventory table for *model*, cumulative across all MASH-QA lengths."""
    stats_map = appendix.rq1_dimension_stats if rq == "rq1" else appendix.rq2_dimension_stats
    vs_static_map = appendix.rq1_vs_static if rq == "rq1" else appendix.rq2_vs_static
    dimensions = RQ1_DIMENSIONS if rq == "rq1" else RQ2_ALL_DIMENSIONS
    stats = stats_map.get(model)
    if stats is None or stats.empty:
        return ""
    methods = paper_candidate_methods(set(stats["method"].tolist()))
    inventory = _inventory_table(
        vs_static_map.get(model, pd.DataFrame()), stats, methods=methods, dimensions=dimensions,
    )
    if inventory.empty:
        return ""
    label = appendix.model_labels.get(model, model)
    slug = paper_model_slug(label).lower()
    return render_inventory_latex(
        SimpleNamespace(label=f"{label} (MASH-QA)"),
        inventory,
        rq=rq,
        dimensions=dimensions,
        methods=methods,
        label=f"tab:mashqa-{rq}-inventory-{slug}",
        num_turns=None,
    )


def render_mashqa_appendix_latex(appendix: MashqaAppendix) -> str:
    """Composition/length/persona plus cumulative RQ1/RQ2 tables for MASH-QA.

    Not split by turn count: unlike the main-text BioASQ tables, this is meant to
    justify the exclusion of MASH-QA (Table refs in the caption text), not to
    support a length-spotlight comparison.
    """
    if appendix.is_empty:
        return ""
    inv = appendix.dataset_inventory
    parts = [
        render_dataset_composition_latex(
            inv, table_prefix="mashqa", caption_prefix=_MASHQA_APPENDIX_CAPTION_PREFIX,
        ),
        render_dataset_length_latex(
            inv, table_prefix="mashqa", caption_prefix=_MASHQA_APPENDIX_CAPTION_PREFIX,
        ),
        render_dataset_personas_latex(
            inv, table_prefix="mashqa", caption_prefix=_MASHQA_APPENDIX_CAPTION_PREFIX,
        ),
    ]
    for model in appendix.rq1_dimension_stats:
        parts.append(_render_mashqa_rq_table_latex(appendix, model, rq="rq1"))
    for model in appendix.rq2_dimension_stats:
        parts.append(_render_mashqa_rq_table_latex(appendix, model, rq="rq2"))
    return "\n".join(part.rstrip() for part in parts if part)


def render_turn_token_budget_latex(inventory: DatasetInventory) -> str:
    """Per-turn prompt composition over the RQ3 window."""
    budget = inventory.turn_token_budget
    if budget.empty:
        return ""
    show_context = inventory.has_context_tokens
    headers = ["Turn", "$n$", "Query"]
    if show_context:
        headers.append("Context")
    headers.extend(["History", "Response"])
    if show_context:
        headers.append("Prompt total")
    colspec = "l" + "c" * (len(headers) - 1)
    caption = (
        f"Prompt composition by turn index on the RQ3 cohort (conversations with at "
        f"least {RQ3_WINDOW_TURNS} evaluated turns, turns 1--{RQ3_WINDOW_TURNS}). "
        f"History is the previous {DATASET_ANSWER_WINDOW} turns' queries and answers "
        "replayed into the user prompt, so it stops growing once that window is full "
        "and then settles slightly lower, as the long opening query leaves the window. "
        "Retrieved context is conversation-level and re-sent every turn, so it is flat "
        "by construction and any growth across turns comes from history. History, "
        "response, and prompt total use the "
        f"{paper_method_latex_label(inventory.baseline)} baseline's answers "
        "(Table~\\ref{tab:dataset-method-tokens} gives the per-method sizes). Prompt "
        "total is system prompt + context + history + query, i.e.\\ what the generator "
        "reads before answering. Cells are mean $\\pm$ SD tokens."
        + _dataset_source_note(inventory, latex=True)
    )
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{tab:dataset-turn-budget}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    for label in list(dict.fromkeys(budget["label"].tolist())):
        block = budget[budget["label"] == label].sort_values("turn_index")
        lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{{len(headers)}}}{{l}}{{\textit{{{_latex_escape_text(str(label))}}}}} \\"
        )
        for _, row in block.iterrows():
            cells = [
                str(int(row["turn_index"])),
                str(int(row["n_conversations"])),
                _format_token_stat(
                    row["query_tokens_mean"], row["query_tokens_sd"], latex=True
                ),
            ]
            if show_context:
                cells.append(
                    _format_token_stat(
                        row["context_tokens_mean"], row["context_tokens_sd"], latex=True
                    )
                )
            cells.append(
                _format_token_stat(
                    row["history_tokens_mean"], row["history_tokens_sd"], latex=True
                )
            )
            cells.append(
                _format_token_stat(
                    row["response_tokens_mean"], row["response_tokens_sd"], latex=True
                )
            )
            if show_context:
                cells.append(
                    _format_token_stat(
                        row["prompt_tokens_mean"], row["prompt_tokens_sd"], latex=True
                    )
                )
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_dataset_method_tokens_latex(inventory: DatasetInventory) -> str:
    """Per-method system-prompt, response, and whole-conversation token cost."""
    tokens = inventory.method_tokens
    if tokens.empty:
        return ""
    show_total = inventory.has_context_tokens
    headers = ["Prompt", "Conv.", "System prompt", "Response/turn"]
    if show_total:
        headers.append("Total/conv.")
    colspec = "l" + "c" * (len(headers) - 1)
    caption = (
        "Token cost of each system prompt. The system-prompt column is what the persona "
        "representations actually differ in; it is fixed within a conversation and "
        "re-sent on every turn. Response is that prompt's generated answers, per turn, "
        "with the median in parentheses. Total is the whole conversation under that "
        "prompt: system prompt, retrieved context, replayed history, queries, and "
        "answers, summed over turns. Cells are mean $\\pm$ SD."
        + _dataset_source_note(inventory, latex=True)
    )
    lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{tab:dataset-method-tokens}",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
    ]
    for label in list(dict.fromkeys(tokens["label"].tolist())):
        block = tokens[tokens["label"] == label]
        lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{{len(headers)}}}{{l}}{{\textit{{{_latex_escape_text(str(label))}}}}} \\"
        )
        for _, row in block.iterrows():
            cells = [
                paper_method_latex_label(str(row["method"])),
                str(int(row["n_conversations"])),
                _format_token_stat(
                    row["system_prompt_tokens_mean"],
                    row["system_prompt_tokens_sd"],
                    latex=True,
                ),
                _format_token_stat(
                    row["response_tokens_mean"],
                    row["response_tokens_sd"],
                    row["response_tokens_median"],
                    latex=True,
                ),
            ]
            if show_total:
                cells.append(
                    _format_token_stat(
                        row["total_tokens_mean"], row["total_tokens_sd"], latex=True
                    )
                )
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def _save_dataset_inventory(inventory: DatasetInventory, out_dir: Path) -> None:
    if inventory.is_empty:
        return
    if not inventory.composition.empty:
        _save_table(inventory.composition, out_dir, "dataset_composition")
    if not inventory.length_by_dataset.empty:
        _save_table(inventory.length_by_dataset, out_dir, "dataset_lengths")
    if not inventory.personas_by_length.empty:
        _save_table(inventory.personas_by_length, out_dir, "dataset_personas")
    if not inventory.turn_token_budget.empty:
        _save_table(inventory.turn_token_budget, out_dir, "dataset_turn_token_budget")
    if not inventory.method_tokens.empty:
        _save_table(inventory.method_tokens, out_dir, "dataset_method_tokens")
    parts = [
        render_dataset_composition_latex(inventory),
        render_dataset_length_latex(inventory),
        render_dataset_personas_latex(inventory),
        render_turn_token_budget_latex(inventory),
        render_dataset_method_tokens_latex(inventory),
    ]
    body = "\n".join(part.rstrip() for part in parts if part)
    if body:
        _write_tex(out_dir / "dataset_inventory.tex", body + "\n")


def _save_mashqa_appendix(appendix: MashqaAppendix, out_dir: Path) -> None:
    if appendix.is_empty:
        return
    inv = appendix.dataset_inventory
    if not inv.composition.empty:
        _save_table(inv.composition, out_dir, "mashqa_composition")
    if not inv.length_by_dataset.empty:
        _save_table(inv.length_by_dataset, out_dir, "mashqa_lengths")
    if not inv.personas_by_length.empty:
        _save_table(inv.personas_by_length, out_dir, "mashqa_personas")
    for rq, stats_map in (("rq1", appendix.rq1_dimension_stats), ("rq2", appendix.rq2_dimension_stats)):
        for model, stats in stats_map.items():
            if not stats.empty:
                slug = paper_model_slug(appendix.model_labels.get(model, model)).lower()
                _save_table(stats, out_dir, f"mashqa_{rq}_dimension_stats_{slug}")
    body = render_mashqa_appendix_latex(appendix)
    if body:
        _write_tex(out_dir / "mashqa_inventory.tex", body + "\n")


def _save_cohort_inventory(inventory: CohortInventory, out_dir: Path) -> None:
    if (
        inventory.counts.empty
        and inventory.length_figure_counts.empty
        and inventory.length_figure_ids.empty
    ):
        return
    if not inventory.counts.empty:
        _save_table(inventory.counts, out_dir, "cohort_counts")
    if not inventory.length_figure_counts.empty:
        _save_table(inventory.length_figure_counts, out_dir, "length_figure_cohort_counts")
    if not inventory.length_figure_ids.empty:
        _save_table(inventory.length_figure_ids, out_dir, "length_figure_cohort_ids")
    parts = [
        render_cohort_counts_latex(inventory),
        render_length_figure_counts_latex(inventory),
        render_length_figure_ids_latex(inventory),
    ]
    body = "\n".join(part.rstrip() for part in parts if part)
    if body:
        _write_tex(out_dir / "cohort_inventory.tex", body + "\n")


def render_dataset_inventory_html(inventory: DatasetInventory) -> str:
    """Exploratory-report counterpart of the dataset LaTeX tables."""
    if inventory.is_empty:
        return ""
    show_context = inventory.has_context_tokens
    parts = ['<section class="level" id="dataset">', "<h2>Dataset</h2>"]
    parts.append(f'<div class="interp">{_PAPER_INTERPRETATION["dataset"]}</div>')
    parts.append(f"<p>{escape(_dataset_source_note(inventory).strip())}</p>")

    if not inventory.composition.empty:
        _, per_model = _dataset_block_labels(inventory.composition)
        rows: list[dict[str, Any]] = []
        for _, row in inventory.composition.iterrows():
            entry = {
                **({"Model": row["label"]} if per_model else {}),
                "Conversations": int(row["n_conversations"]),
                "Evaluated turns": int(row["n_turns"]),
                "Turns/conv": _format_token_stat(row["turns_mean"], row["turns_sd"]),
                "Turn range": _format_turn_range(row["turns_min"], row["turns_max"]),
                "Query tokens": _format_token_stat(
                    row["query_tokens_mean"],
                    row["query_tokens_sd"],
                    row["query_tokens_median"],
                ),
                "Reference response tokens": _format_token_stat(
                    row["reference_tokens_mean"],
                    row["reference_tokens_sd"],
                    row["reference_tokens_median"],
                ),
                "Context docs/conv": _format_token_stat(
                    row["context_docs_mean"], row["context_docs_sd"]
                ),
            }
            if show_context:
                entry["Context tokens/conv"] = _format_token_stat(
                    row["context_tokens_mean"],
                    row["context_tokens_sd"],
                    row["context_tokens_median"],
                )
            rows.append(entry)
        parts.append('<h3 class="subhead">Composition</h3>')
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(rows)))
        parts.append("</div>")

    if not inventory.length_by_dataset.empty:
        lengths = inventory.length_by_dataset
        lookup = {
            (str(r["label"]), int(r["num_turns"])): int(r["n"])
            for _, r in lengths.iterrows()
        }
        labels, per_model = _dataset_block_labels(lengths)
        rows = []
        for label in labels:
            block = lengths[lengths["label"] == label]
            for length in sorted({int(v) for v in block["num_turns"].tolist()}):
                entry = {
                    **({"Model": label} if per_model else {}),
                    "Turns": length,
                    "n": lookup.get((label, length), 0),
                }
                rows.append(entry)
        parts.append('<h3 class="subhead">Conversation length</h3>')
        parts.append(
            f'<div class="interp">{_PAPER_INTERPRETATION["dataset_length"]}</div>'
        )
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(rows)))
        parts.append("</div>")

    if not inventory.personas_by_length.empty:
        personas = inventory.personas_by_length
        lengths = sorted({int(v) for v in personas["num_turns"].tolist()})
        roles = sorted(
            dict.fromkeys(str(role) for role in personas["role"].tolist()),
            key=_persona_role_sort_key,
        )
        lookup = {
            (str(row["label"]), str(row["role"]), int(row["num_turns"])): int(row["n"])
            for _, row in personas.iterrows()
        }
        labels, per_model = _dataset_block_labels(personas)
        rows = []
        for label in labels:
            for role in roles:
                entry = {
                    **({"Model": label} if per_model else {}),
                    "Role": _persona_role_label(role),
                }
                total = 0
                for length in lengths:
                    n = lookup.get((label, role, length), 0)
                    entry[str(length)] = n
                    total += n
                entry["All"] = total
                rows.append(entry)
        parts.append('<h3 class="subhead">Assigned persona roles</h3>')
        parts.append(
            f'<div class="interp">{_PAPER_INTERPRETATION["dataset_personas"]}</div>'
        )
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(rows)))
        parts.append("</div>")

    if not inventory.turn_token_budget.empty:
        rows = []
        for _, row in inventory.turn_token_budget.iterrows():
            entry = {
                "Model": row["label"],
                "Turn": int(row["turn_index"]),
                "n": int(row["n_conversations"]),
                "Query": _format_token_stat(
                    row["query_tokens_mean"], row["query_tokens_sd"]
                ),
            }
            if show_context:
                entry["Context"] = _format_token_stat(
                    row["context_tokens_mean"], row["context_tokens_sd"]
                )
            entry["History"] = _format_token_stat(
                row["history_tokens_mean"], row["history_tokens_sd"]
            )
            entry["Response"] = _format_token_stat(
                row["response_tokens_mean"], row["response_tokens_sd"]
            )
            if show_context:
                entry["Prompt total"] = _format_token_stat(
                    row["prompt_tokens_mean"], row["prompt_tokens_sd"]
                )
            rows.append(entry)
        parts.append('<h3 class="subhead">Prompt tokens by turn index</h3>')
        parts.append(
            f'<div class="interp">{_PAPER_INTERPRETATION["dataset_turn_budget"]}</div>'
        )
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(rows)))
        parts.append("</div>")

    if not inventory.method_tokens.empty:
        rows = []
        for _, row in inventory.method_tokens.iterrows():
            entry = {
                "Model": row["label"],
                "Prompt": method_label(str(row["method"])),
                "Conversations": int(row["n_conversations"]),
                "System prompt tokens": _format_token_stat(
                    row["system_prompt_tokens_mean"], row["system_prompt_tokens_sd"]
                ),
                "Response tokens/turn": _format_token_stat(
                    row["response_tokens_mean"],
                    row["response_tokens_sd"],
                    row["response_tokens_median"],
                ),
            }
            if show_context:
                entry["Total tokens/conv"] = _format_token_stat(
                    row["total_tokens_mean"], row["total_tokens_sd"]
                )
            rows.append(entry)
        parts.append('<h3 class="subhead">Tokens by system prompt</h3>')
        parts.append(
            f'<div class="interp">{_PAPER_INTERPRETATION["dataset_method_tokens"]}</div>'
        )
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(rows)))
        parts.append("</div>")

    parts.append("</section>")
    return "\n".join(parts)


def render_paper_html(report: PaperReport) -> str:
    selection = report.selection
    spotlight_labels = ", ".join(method_label(m) for m in selection.spotlight)
    model_bits = ", ".join(
        f"{r.label} (n={r.n_conversations})" for r in report.model_results
    )
    parts: list[str] = [f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Biomedical Persona Eval — Paper Figures</title>
<style>{_CSS}</style>
</head>
<body>
<header class="report-header">
  <h1>Paper Figures — Profile Adherence, Response Quality, and Effect Over Time</h1>
  <p>Spotlight: {escape(spotlight_labels)}</p>
  <p>Models: {escape(model_bits)}</p>
</header>
<div class="container">
"""]

    parts.append('<section class="level" id="selection">')
    parts.append("<h2>Method selection</h2>")
    parts.append(f'<div class="interp">{_PAPER_INTERPRETATION["selection"]}</div>')
    parts.append(f"<p>{escape(selection.rule)}</p>")
    if not selection.justification.empty:
        parts.append('<div class="table-scroll">')
        parts.append(
            _df_to_html(
                selection.justification.drop(
                    columns=["generated_method", "template_method", "pick"],
                    errors="ignore",
                ),
                float_cols=["generated_rq1", "template_rq1", "pick_rq1", "pick_delta_vs_static"],
            )
        )
        parts.append("</div>")
    parts.append(
        "<p>Diagram abbreviations — metrics: "
        "FaPr Factual Precision, Comp Completeness, Rele Relevance, "
        "CoGr Context Grounding, ClCo Clarity and Coherence, ExCa Expertise Calibration, "
        "PrAl Preference Alignment, HeAc Helpfulness and Actionability, "
        "EpHo Epistemic Honesty, Safe Safety. "
        "Methods: "
        r"$Struc_{G/T}$ Structured generated/template, "
        r"$Free_{G/T}$ Freeform, "
        r"$EMG_{G/T}$ EMG, "
        r"$Mem_{G/T}$ Mem0g.</p>"
    )
    parts.append("</section>")

    dataset_html = render_dataset_inventory_html(report.dataset_inventory)
    if dataset_html:
        parts.append(dataset_html)

    inventory = report.cohort_inventory
    if not inventory.counts.empty:
        parts.append('<section class="level" id="cohort">')
        parts.append("<h2>Cohort inventory</h2>")
        parts.append(f'<div class="interp">{_PAPER_INTERPRETATION["cohort"]}</div>')
        order = _cohort_count_row_order(inventory.counts)
        models = list(dict.fromkeys(inventory.counts["label"].tolist()))
        lookup = {
            (str(row["label"]), str(row["category"]), str(row["item"])): float(row["value"])
            for _, row in inventory.counts.iterrows()
        }
        wide_rows: list[dict[str, Any]] = []
        for category, item, row_label in order:
            wide_row: dict[str, Any] = {"Cohort": row_label}
            for name in models:
                wide_row[name] = _format_count_value(lookup.get((name, category, item), 0.0))
            wide_rows.append(wide_row)
        parts.append('<h3 class="subhead">Conversation counts</h3>')
        parts.append('<div class="table-scroll">')
        parts.append(_df_to_html(pd.DataFrame(wide_rows)))
        parts.append("</div>")
        if not inventory.length_figure_counts.empty:
            parts.append('<h3 class="subhead">RQ1 / RQ2 length-figure cohorts</h3>')
            parts.append(
                "<p>Conversations used in the spotlight-by-length panels. Each panel "
                "includes every conversation of that exact evaluated-turn count.</p>"
            )
            counts = inventory.length_figure_counts
            models = list(dict.fromkeys(counts["label"].tolist()))
            lengths = sorted({int(v) for v in counts["num_turns"].tolist()})
            lookup = {
                (int(row["num_turns"]), str(row["label"])): int(row["n"])
                for _, row in counts.iterrows()
            }
            wide_rows = []
            for length in lengths:
                wide_row: dict[str, Any] = {"Turns": length}
                for name in models:
                    wide_row[name] = lookup.get((length, name), 0)
                wide_rows.append(wide_row)
            parts.append('<div class="table-scroll">')
            parts.append(_df_to_html(pd.DataFrame(wide_rows)))
            parts.append("</div>")
        if not inventory.length_figure_ids.empty:
            parts.append('<h3 class="subhead">Length-figure conversation IDs</h3>')
            display_ids = inventory.length_figure_ids.sort_values(
                ["num_turns", "conversation_id"]
            )
            parts.append('<div class="table-scroll">')
            parts.append(_df_to_html(display_ids))
            parts.append("</div>")
        parts.append("</section>")

    def _figure(
        key: str,
        heading: str,
        interp_key: str,
        alt: str,
        *,
        include_interp: bool = True,
        image_title: str | None = None,
    ) -> None:
        by_model = report.figures.get(key) or {}
        if not by_model:
            return
        parts.append(f'<h3 class="subhead">{escape(heading)}</h3>')
        for model_label, uri in by_model.items():
            caption = (
                f"{image_title} — {model_label}"
                if image_title
                else f"{heading} — {model_label}"
            )
            parts.append(
                f'<div class="figure-block"><img src="{uri}" '
                f'alt="{escape(alt)} — {escape(model_label)}">'
                f'<p class="interp">{escape(caption)}</p></div>'
            )
        if include_interp:
            parts.append(f'<div class="interp">{_PAPER_INTERPRETATION[interp_key]}</div>')

    def _shared_legend(key: str, caption: str) -> None:
        uri = (report.figures.get(key) or {}).get(SHARED_FIGURE_KEY)
        if not uri:
            return
        parts.append(
            f'<div class="figure-block"><img src="{uri}" alt="{escape(caption)}">'
            f'<p class="interp">{escape(caption)}</p></div>'
        )

    parts.append('<section class="level" id="rq1">')
    parts.append("<h2>RQ1 — Profile adherence</h2>")
    parts.append('<h3 class="subhead">Method legends</h3>')
    parts.append(
        '<div class="interp">'
        "The RQ1 figures below are exported without a legend so a row of "
        "them can share one on the page. Static is the reference in the Δ figures and "
        "is not drawn there, so those use the second legend."
        "</div>"
    )
    _shared_legend(
        "rq1_legend_scores",
        "Legend for the score figures (includes Static).",
    )
    _shared_legend(
        "rq1_legend_delta",
        "Legend for the Δ vs. Static figures (Static omitted; it is the reference).",
    )
    _figure(
        "rq1_scores",
        "Spotlight scores",
        "rq1_scores",
        "RQ1 grouped bars",
        image_title="RQ1: Profile Adherence by Dimension",
    )
    _figure(
        "rq1_scores_by_length",
        "Spotlight scores by conversation length",
        "rq1_scores_by_length",
        "RQ1 grouped bars by conversation length",
        image_title="RQ1: Profile Adherence by Dimension",
    )
    _figure(
        "rq1_delta",
        "Paired Δ vs. Static",
        "rq1_delta",
        "RQ1 delta bars",
        image_title="RQ1: Paired Δ vs. Static",
    )
    for result in report.model_results:
        parts.append(f'<h3 class="subhead">Inventory — {escape(result.label)}</h3>')
        inventory = _inventory_table(
            result.rq1_vs_static,
            result.rq1_dimension_stats,
            methods=paper_candidate_methods(result.methods),
            dimensions=RQ1_DIMENSIONS,
        )
        display = inventory.drop(columns=["method", "dimension"], errors="ignore")
        parts.append('<div class="table-scroll">')
        parts.append(
            _df_to_html(
                display,
                float_cols=[
                    "mean_score", "sem", "mean_delta", "sem_delta", "rank_biserial",
                    "p_value", "p_adj",
                ],
            )
        )
        parts.append("</div>")
        if not result.rq1_scalar_vs_static.empty:
            parts.append(f'<h4 class="subhead">RQ1 scalar vs. Static — {escape(result.label)}</h4>')
            parts.append('<div class="table-scroll">')
            parts.append(
                _df_to_html(
                    result.rq1_scalar_vs_static.drop(columns=["method", "baseline"], errors="ignore"),
                    float_cols=[
                        "mean_method", "mean_baseline", "mean_delta", "sem_delta",
                        "rank_biserial", "p_value", "p_adj",
                    ],
                )
            )
            parts.append("</div>")
    parts.append("</section>")

    parts.append('<section class="level" id="rq2">')
    parts.append("<h2>RQ2 — Response quality</h2>")
    _figure(
        "rq2_heatmap",
        "Δ heatmap (all personalized methods)",
        "rq2_heatmap",
        "RQ1&2 delta heatmap",
        image_title="RQ1&2: Δ vs. Static by Dimension",
    )
    _figure(
        "rq2_heatmap_scores",
        "Score heatmap (all methods)",
        "rq2_heatmap_scores",
        "RQ1&2 score heatmap",
        image_title="RQ1&2: Scores by Dimension",
    )
    parts.append('<h3 class="subhead">Rubric dimension score distributions</h3>')
    parts.append(
        f'<div class="interp">{_PAPER_INTERPRETATION["dimension_distributions"]}</div>'
    )
    for length in PAPER_SPOTLIGHT_LENGTHS:
        by_model = report.figures.get(f"dimension_distributions_{length}") or {}
        if not by_model:
            continue
        parts.append(f'<h4 class="subhead">{length}-turn conversations</h4>')
        for model_label, uri in by_model.items():
            n = 0
            for result in report.model_results:
                if result.label == model_label:
                    n = result.n_conversations_by_length.get(length, 0)
                    break
            caption = (
                f"Rubric Dimension Score Distributions — "
                f"{length_panel_title(length, n)} — {model_label}"
            )
            parts.append(
                f'<div class="figure-block"><img src="{uri}" '
                f'alt="{escape(caption)}">'
                f'<p class="interp">{escape(caption)}</p></div>'
            )
    parts.append('<h3 class="subhead">Method legends</h3>')
    parts.append(
        '<div class="interp">'
        "The RQ2 spotlight score figures below are exported without a legend so a row of "
        "them can share one on the page."
        "</div>"
    )
    _shared_legend(
        "rq2_legend_scores",
        "Legend for the spotlight score figures (includes Static).",
    )
    _figure(
        "rq2_scores",
        "Spotlight scores",
        "rq2_scores",
        "RQ2 grouped bars",
        image_title="RQ2: Response Quality by Dimension",
    )
    _figure(
        "rq2_scores_by_length",
        "Spotlight scores by conversation length",
        "rq2_scores_by_length",
        "RQ2 grouped bars by conversation length",
        image_title="RQ2: Response Quality by Dimension",
    )
    for result in report.model_results:
        parts.append(f'<h3 class="subhead">Inventory — {escape(result.label)}</h3>')
        inventory = _inventory_table(
            result.rq2_vs_static,
            result.rq2_dimension_stats,
            methods=paper_candidate_methods(result.methods),
            dimensions=RQ2_ALL_DIMENSIONS,
        )
        display = inventory.drop(columns=["method", "dimension"], errors="ignore")
        parts.append('<div class="table-scroll">')
        parts.append(
            _df_to_html(
                display,
                float_cols=[
                    "mean_score", "sem", "mean_delta", "sem_delta", "rank_biserial",
                    "p_value", "p_adj",
                ],
            )
        )
        parts.append("</div>")
        if not result.rq2_scalar_vs_static.empty:
            parts.append(
                f'<h4 class="subhead">RQ2 quality scalar vs. Static — {escape(result.label)}</h4>'
            )
            parts.append('<div class="table-scroll">')
            parts.append(
                _df_to_html(
                    result.rq2_scalar_vs_static.drop(columns=["method", "baseline"], errors="ignore"),
                    float_cols=[
                        "mean_method", "mean_baseline", "mean_delta", "sem_delta",
                        "rank_biserial", "p_value", "p_adj",
                    ],
                )
            )
            parts.append("</div>")
    parts.append("</section>")

    parts.append('<section class="level" id="rq3">')
    parts.append("<h2>RQ3 — Effect over time</h2>")
    if report.skipped_turns:
        parts.append(
            f'<div class="badge-warn">⚠ Skipped turn index(es) with too few conversations '
            f'(main {RQ3_WINDOW_TURNS}-turn window): '
            f'{escape(", ".join(report.skipped_turns))}</div>'
        )
    parts.append('<h3 class="subhead">Method legends</h3>')
    parts.append(
        '<div class="interp">'
        "The RQ3 turn-index figures below are exported without a legend so a row of "
        "them can share one on the page. Static is the reference in the Δ figures and "
        "is not drawn there, so those use the second legend."
        "</div>"
    )
    _shared_legend(
        "rq3_legend_scores",
        "Legend for the absolute-score and per-dimension figures (includes Static).",
    )
    _shared_legend(
        "rq3_legend_delta",
        "Legend for the Δ vs. Static figures (Static omitted; it is the reference).",
    )
    _figure(
        "rq3_delta",
        "Δ vs. Static by turn",
        "rq3_delta",
        "RQ3 delta by turn",
        image_title="RQ3: Personalization effect (Δ vs. Static)",
    )
    _figure(
        "rq3_scores",
        "Absolute scores by turn",
        "rq3_scores",
        "RQ3 scores by turn",
        image_title="RQ3: Scalar scores across turns",
    )
    parts.append('<div class="interp">' + _PAPER_INTERPRETATION["rq3_scores_table"] + "</div>")
    spotlight = [m for m in report.selection.spotlight if m]
    html_table = render_rq3_spotlight_scores_html(report.model_results, spotlight)
    if html_table:
        parts.append(html_table)
    combined_html = render_rq3_spotlight_scores_html(
        report.model_results,
        spotlight,
        blocks=_RQ3_COMBINED_DIMENSION_BLOCKS,
        heading=(
            "RQ3 Preference Alignment, Completeness, and Context Grounding by turn"
        ),
        n_in_header=True,
    )
    if combined_html:
        parts.append(
            '<div class="interp">'
            + _PAPER_INTERPRETATION["rq3_combined_dimension_table"]
            + "</div>"
        )
        parts.append(combined_html)
    parts.append('<div class="interp">' + _PAPER_INTERPRETATION["rq3_dimension_tables"] + "</div>")
    for dim in RQ3_TABLE_DIMENSIONS:
        dim_label = dimension_label(dim)
        by_model = report.figures.get(f"rq3_scores_{dim}") or {}
        table_heading = "" if by_model else f"RQ3 {dim_label} by turn"
        if by_model:
            parts.append(f'<h3 class="subhead">RQ3 {escape(dim_label)}</h3>')
            for model_label, uri in by_model.items():
                caption = f"RQ3: {dim_label} across turns — {model_label}"
                parts.append(
                    f'<div class="figure-block"><img src="{uri}" '
                    f'alt="RQ3 {escape(dim_label)} by turn — {escape(model_label)}">'
                    f'<p class="interp">{escape(caption)}</p></div>'
                )
        dim_html = render_rq3_spotlight_scores_html(
            report.model_results,
            spotlight,
            blocks=_rq3_dimension_blocks(dim),
            heading=table_heading,
        )
        if dim_html:
            parts.append(dim_html)
    for result in report.model_results:
        all_methods = paper_candidate_methods(result.methods)
        all_html = render_rq3_single_model_scores_html(
            result,
            all_methods,
            heading=f"RQ3 scores by turn, all methods — {result.label}",
        )
        if all_html:
            parts.append(all_html)
    for result in report.model_results:
        parts.append(f'<h3 class="subhead">Early → late change in Δ — {escape(result.label)}</h3>')
        parts.append(
            f"<p>On the main window this is (turn {RQ3_WINDOW_TURNS} paired difference vs. "
            "Static) minus (turn 1 paired difference vs. Static). Positive means the "
            "personalization advantage grew; negative means it shrank.</p>"
        )
        for label, df in (("RQ1 scalar", result.rq1_early_late), ("RQ2 scalar", result.rq2_early_late)):
            if df.empty:
                continue
            parts.append(f'<h4 class="subhead">{escape(label)}</h4>')
            parts.append('<div class="table-scroll">')
            parts.append(
                _df_to_html(
                    df.drop(columns=["method"], errors="ignore"),
                    float_cols=["mean_first", "mean_last", "delta"],
                )
            )
            parts.append("</div>")

    parts.append('<h3 class="subhead">Secondary check: unbalanced cohort</h3>')
    parts.append('<div class="interp">' + _PAPER_INTERPRETATION["rq3_unbalanced"] + "</div>")
    if report.skipped_turns_unbalanced:
        parts.append(
            f'<div class="badge-warn">⚠ Skipped turn index(es) with too few conversations '
            f'(unbalanced): {escape(", ".join(report.skipped_turns_unbalanced))}</div>'
        )
    _figure(
        "rq3_delta_unbalanced",
        "Δ vs. Static by turn (unbalanced)",
        "rq3_unbalanced",
        "RQ3 unbalanced delta by turn",
        include_interp=False,
        image_title="RQ3 (unbalanced): Personalization effect (Δ vs. Static)",
    )
    _figure(
        "rq3_scores_unbalanced",
        "Absolute scores by turn (unbalanced)",
        "rq3_unbalanced",
        "RQ3 unbalanced scores by turn",
        include_interp=False,
        image_title="RQ3 (unbalanced): Scalar scores across turns",
    )
    for result in report.model_results:
        parts.append(
            f'<h3 class="subhead">Early → late change in Δ (unbalanced) — '
            f'{escape(result.label)}</h3>'
        )
        parts.append(
            "<p>Δ here is (last retained turn’s paired difference vs. Static) minus "
            "(first retained turn’s paired difference vs. Static) on the unbalanced "
            "cohort. Later turns draw only from longer conversations.</p>"
        )
        for label, df in (
            ("RQ1 scalar", result.rq1_early_late_unbalanced),
            ("RQ2 scalar", result.rq2_early_late_unbalanced),
        ):
            if df.empty:
                continue
            parts.append(f'<h4 class="subhead">{escape(label)}</h4>')
            parts.append('<div class="table-scroll">')
            parts.append(
                _df_to_html(
                    df.drop(columns=["method"], errors="ignore"),
                    float_cols=["mean_first", "mean_last", "delta"],
                )
            )
            parts.append("</div>")
        parts.append(
            f'<h4 class="subhead">Balanced-panel robustness — {escape(result.label)}</h4>'
        )
        parts.append(
            "<p>Recomputed on conversations that contain every retained turn of the "
            "unbalanced cohort, so later-turn n is not a different (longer) cohort.</p>"
        )
        for label, df in (
            ("RQ1 scalar (balanced)", result.rq1_delta_by_turn_balanced),
            ("RQ2 scalar (balanced)", result.rq2_delta_by_turn_balanced),
        ):
            if df.empty:
                continue
            early_late = compute_early_late_scalar_deltas(df)
            if early_late.empty:
                continue
            parts.append(f'<h4 class="subhead">{escape(label)}</h4>')
            parts.append('<div class="table-scroll">')
            parts.append(
                _df_to_html(
                    early_late.drop(columns=["method"], errors="ignore"),
                    float_cols=["mean_first", "mean_last", "delta"],
                )
            )
            parts.append("</div>")
    parts.append("</section>")

    if "generated_template" in report.figures:
        parts.append('<section class="level" id="gen-template">')
        parts.append("<h2>Generated vs. template (best family)</h2>")
        family = report.selection.best_family
        gen_title = (
            f"Generated vs. Template — {family.title()} family (RQ1)"
            if family
            else "Generated vs. Template (RQ1)"
        )
        _figure(
            "generated_template",
            "RQ1 dimensions",
            "gen_template",
            "Generated versus template",
            image_title=gen_title,
        )
        parts.append("</section>")

    mashqa_keys = (
        "mashqa_heatmap",
        "mashqa_heatmap_scores",
        "mashqa_dimension_distributions",
    )
    if any(report.figures.get(key) for key in mashqa_keys):
        parts.append('<section class="level" id="mashqa">')
        parts.append("<h2>MASH-QA</h2>")
        parts.append(f'<div class="interp">{_PAPER_INTERPRETATION["mashqa"]}</div>')
        _figure(
            "mashqa_heatmap",
            "Δ heatmap (all personalized methods)",
            "rq2_heatmap",
            "MASH-QA RQ1&2 delta heatmap",
            image_title="MASH-QA RQ1&2: Δ vs. Static by Dimension",
        )
        _figure(
            "mashqa_heatmap_scores",
            "Score heatmap (all methods)",
            "rq2_heatmap_scores",
            "MASH-QA RQ1&2 score heatmap",
            image_title="MASH-QA RQ1&2: Scores by Dimension",
        )
        _figure(
            "mashqa_dimension_distributions",
            "Rubric dimension score distributions",
            "mashqa_dimension_distributions",
            "MASH-QA rubric dimension score distributions",
            image_title="MASH-QA Rubric Dimension Score Distributions",
        )
        parts.append("</section>")

    parts.append(
        '<div class="footer-note">Generated by '
        "<code>spikes/biomedical_persona_eval_paper.py</code> via "
        "<code>spikes/biomedical_persona_eval_analysis.py</code>. "
        "Aggregation unit: per-conversation means. Error bars: SEM across conversations. "
        "Significance: paired Wilcoxon signed-rank, Holm–Bonferroni within each RQ × model."
        "</div></div></body></html>"
    )
    return "\n".join(parts)


def write_paper_report(report: PaperReport, output_dir: Path) -> Path:
    """Write paper.html, PNG figures (already saved during build), and CSV/JSON/LaTeX tables."""
    save_paper_tables(report, output_dir / "tables")
    report_path = output_dir / "paper.html"
    report_path.write_text(render_paper_html(report), encoding="utf-8")
    return report_path
