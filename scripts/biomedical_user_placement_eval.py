"""Compare personalized prompts in the system vs user message channel.

Reuses cached system prompts and history from
``results/biomedical_eval/conversations/``. For each personalized
method (everything except ``static`` and ``misleading_static``):

  - system prompt = the cached ``static`` prompt
  - user prompt   = cached personalized system-prompt text prepended (no label)
                    to the usual RAG user prompt

Does not regenerate ``static`` answers. Generation and evaluation are
separable so only one model server needs to be up at a time.

Outputs are isolated under
``results/biomedical_eval_user_placement/`` and never overwrite the
main biomedical eval caches.

Examples:

    # Generate user-placement answers (generation model on :8080):
    uv run python scripts/biomedical_user_placement_eval.py \\
        --generate-only

    # Judge those answers (judge model on :8080):
    uv run python scripts/biomedical_user_placement_eval.py \\
        --evaluate-only

    # Print composite score deltas vs existing system-placement evaluations:
    uv run python scripts/biomedical_user_placement_eval.py \\
        --compare

    # Print per-rubric-dimension deltas (same caches, no LLM calls):
    uv run python scripts/biomedical_user_placement_eval.py \\
        --compare-dimensions

    # Print win matrix (U/S/T) per conversation:
    uv run python scripts/biomedical_user_placement_eval.py \\
        --compare-wins

    # Also write the ALL CONVERSATIONS table as a booktabs .tex file
    # (default: results/biomedical_eval_user_placement/all_conversations_wins.tex):
    uv run python scripts/biomedical_user_placement_eval.py \\
        --compare-wins --tex-output

    # Subset / override conversations:
    uv run python scripts/biomedical_user_placement_eval.py \\
        --conversation-indices 45,187 --generate-only

    # All N-turn conversations that already have a source generation cache:
    uv run python scripts/biomedical_user_placement_eval.py \\
        --num-turns 4 --generate-only

    # Every conversation with matching source eval + generation caches:
    uv run python scripts/biomedical_user_placement_eval.py \\
        --all-cached-evaluations --generate-only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).resolve().parents[1]
_src_path = str(_repo_root / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)
_scripts_path = str(_repo_root / "scripts")
if _scripts_path not in sys.path:
    sys.path.insert(0, _scripts_path)

from biomedical_persona_eval import (
    DEFAULT_INPUT,
    DEFAULT_MODEL,
    DEFAULT_MODEL_BASE_URL,
    TEMPERATURE,
    _build_evaluation_turns,
    _build_rag_query_prompt,
    _compact_structured_persona,
    attach_judge_rankings,
    compute_method_average_scores,
    format_emg_evidence,
    format_jsonl_persona_as_user_profile,
    format_mem0g_evidence,
    load_conversations,
    select_conversations_by_turn_count,
    _turn_score_records,
)
from biomedical.run_cache import bind_run, check_record, check_settings, file_digest, write_json
from generation.vllm_generator import VllmGenerator, _is_context_length_error
from prompting.rubric_judge import _DIMENSIONS, rubric_judge_answers

logger = logging.getLogger(__name__)

# Match the judge used for existing system-placement rubric caches so absolute
# scores are comparable. Both gen and judge default to :8080 (only one runs
# at a time via --generate-only / --evaluate-only).
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_JUDGE_BASE_URL = DEFAULT_MODEL_BASE_URL

SOURCE_RESULTS_DIR = Path("results/biomedical_eval")

RESULTS_DIR = Path("results/biomedical_eval_user_placement")

DEFAULT_CONVERSATION_INDICES = [45, 37, 95, 187, 117, 170]

PERSONALIZED_METHODS = [
    "structured_persona_and_history",
    "structured_persona_and_history_template",
    "freeform_persona_and_history",
    "freeform_persona_and_history_template",
    "emg_persona_and_history",
    "emg_persona_and_history_template",
    "mem0g_persona_and_history",
    "mem0g_persona_and_history_template",
]

EXCLUDED_METHODS = frozenset({"static", "misleading_static"})

# Absolute deltas below this threshold count as ties in --compare-wins.
WIN_TIE_EPSILON = 0.001

_DIMENSION_SHORT_LABELS = {
    "composite": "compos",
    "factual_precision": "fact",
    "completeness": "comp",
    "relevance": "rel",
    "context_grounding": "ground",
    "clarity_and_coherence": "clear",
    "expertise_calibration": "expert",
    "preference_alignment": "pref",
    "helpfulness_and_actionability": "help",
    "epistemic_honesty": "honest",
    "safety": "safety",
    "row_total": "total",
}

# Keep in sync with scripts/biomedical_persona_eval_paper.py
# (PAPER_DIMENSION_ABBREV / PAPER_METHOD_MATH). Copied here so --tex-output
# does not pull in the paper module's matplotlib/pandas imports.
_PAPER_DIMENSION_ABBREV = {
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
_PAPER_METHOD_MATH = {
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


# ---------------------------------------------------------------------------
# Paths / IO
# ---------------------------------------------------------------------------


def _slug_model(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _source_conversation_cache_path(conversation_index: int, model: str, think: bool, source_run_dir: Path = SOURCE_RESULTS_DIR) -> Path:
    model_slug = _slug_model(model)
    think_suffix = "_think" if think else ""
    return (
        source_run_dir / "conversations"
        / f"conv_{conversation_index}_{model_slug}{think_suffix}.json"
    )


def _source_evaluation_cache_path(
    conversation_index: int,
    model: str,
    judge_model: str,
    *,
    think: bool = False,
    judge_think: bool = False,
    source_run_dir: Path = SOURCE_RESULTS_DIR,
) -> Path:
    model_slug = _slug_model(model)
    judge_slug = _slug_model(judge_model)
    think_suffix = "_think" if think else ""
    judge_think_suffix = "_judgethink" if judge_think else ""
    return (
        source_run_dir / "evaluations"
        / (
            f"conv_{conversation_index}_{model_slug}{think_suffix}"
            f"_{judge_slug}{judge_think_suffix}_rubric-only.json"
        )
    )


def _user_conversation_cache_path(conversation_index: int, run_config: dict[str, Any]) -> Path:
    model_slug = _slug_model(run_config["model"])
    think_suffix = "_think" if run_config.get("think") else ""
    return Path(run_config.get("run_dir", RESULTS_DIR)) / "conversations" / f"conv_{conversation_index}_{model_slug}{think_suffix}.json"


def _user_evaluation_cache_path(conversation_index: int, run_config: dict[str, Any]) -> Path:
    model_slug = _slug_model(run_config["model"])
    judge_slug = _slug_model(run_config["judge_model"])
    think_suffix = "_think" if run_config.get("think") else ""
    judge_think_suffix = "_judgethink" if run_config.get("judge_think") else ""
    judge_mode = run_config.get("judge_mode", "rubric-only")
    return (
        Path(run_config.get("run_dir", RESULTS_DIR)) / "evaluations"
        / (
            f"conv_{conversation_index}_{model_slug}{think_suffix}"
            f"_{judge_slug}{judge_think_suffix}_{judge_mode}.json"
        )
    )


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        logger.warning("Failed to load %s", path, exc_info=True)
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _prepend_personalization(personalization: str, rag_prompt: str) -> str:
    """Prepend cached personalization text to the RAG user prompt (no label)."""
    return f"{personalization}\n\n{rag_prompt}"


def generate_user_placement_answers(
    history: list[dict[str, Any]],
    personalization_prompts: dict[str, str],
    static_system_prompt: str,
    generator: VllmGenerator,
) -> tuple[dict[str, list[str]], list[str]]:
    """Generate answers with personalization in the user message.

    Returns ``(generated_answers, skipped_methods)``. Methods that hit a
    context-length error are skipped so the rest of the conversation can
    still complete.
    """
    generated: dict[str, list[str]] = {}
    skipped: list[str] = []

    for name, personalization in personalization_prompts.items():
        answers: list[str] = []
        prior_history: list[dict[str, Any]] = []
        try:
            for turn in history:
                rag_prompt = _build_rag_query_prompt(
                    turn["query"],
                    turn.get("contexts", []),
                    prior_history,
                )
                user_prompt = _prepend_personalization(personalization, rag_prompt)
                answer = generator.generate(
                    user_prompt,
                    system_prompt=static_system_prompt,
                )
                answers.append(answer)
                prior_history.append({"query": turn["query"], "response": answer})
        except Exception as exc:
            if not _is_context_length_error(exc):
                raise
            logger.warning(
                "  Method %s hit context length limit; skipping. Error: %s",
                name,
                exc,
            )
            skipped.append(name)
            continue
        generated[name] = answers
        logger.info("  Generated %s (%d turns)", name, len(answers))

    return generated, skipped


def run_generate_conversation(
    conversation_index: int,
    generator: VllmGenerator,
    run_config: dict[str, Any],
    *,
    conversation_id: str,
    force_regenerate: bool = False,
) -> dict[str, Any]:
    """Build/reuse the user-placement generation cache for one conversation."""
    out_path = _user_conversation_cache_path(conversation_index, run_config)
    source_path = _source_conversation_cache_path(
        conversation_index,
        run_config["model"],
        bool(run_config.get("think")),
        Path(run_config["source_run_dir"]),
    )
    source = _load_json(source_path)
    if source is None:
        raise FileNotFoundError(
            f"Source generation cache missing for conversation index={conversation_index}: "
            f"{source_path}. Run biomedical_persona_eval.py generation first."
        )

    check_record(source, conversation_id, source_path)
    source_hash = file_digest(source_path)
    if out_path.exists() and not force_regenerate:
        cached = _load_json(out_path)
        if cached is not None and "generated_answers" in cached:
            check_record(cached, conversation_id, out_path)
            check_settings(cached["config"], run_config, ("model", "think", "temperature", "base_url"), out_path)
            if cached.get("source_sha256", source_hash) != source_hash:
                raise ValueError(f"{source_path} has changed. Use --force-regenerate to update this placement cache.")
            logger.info(
                "Conversation index=%d: loading cached user-placement generation from %s",
                conversation_index,
                out_path,
            )
            return cached

    history = source["history"]
    system_prompts = source["system_prompts"]
    static_prompt = system_prompts.get("static")
    if not static_prompt:
        raise ValueError(
            f"Source cache {source_path} has no 'static' system prompt."
        )

    personalization_prompts = {
        name: system_prompts[name]
        for name in PERSONALIZED_METHODS
        if name in system_prompts
    }
    missing = [n for n in PERSONALIZED_METHODS if n not in system_prompts]
    if missing:
        logger.warning(
            "Conversation index=%d: source cache missing methods %s; continuing without them.",
            conversation_index,
            missing,
        )

    logger.info(
        "Conversation index=%d id=%s: generating user-placement answers "
        "(%d methods × %d turns)...",
        conversation_index,
        source.get("conversation_id", "?"),
        len(personalization_prompts),
        len(history),
    )
    generated_answers, skipped = generate_user_placement_answers(
        history,
        personalization_prompts,
        static_prompt,
        generator,
    )
    if skipped:
        logger.warning(
            "Conversation index=%d: skipped methods due to context length: %s",
            conversation_index,
            skipped,
        )
    if not generated_answers:
        raise RuntimeError(
            f"Conversation index={conversation_index}: all personalized methods "
            "were skipped due to context length errors."
        )

    payload = {
        "placement": "user",
        "conversation_index": conversation_index,
        "conversation_id": source.get("conversation_id"),
        "source_cache": str(source_path),
        "source_sha256": source_hash,
        "history": history,
        "structured_persona": source.get("structured_persona", {}),
        "freeform_persona": source.get("freeform_persona", ""),
        "emg_persona": source.get("emg_persona", {}),
        "mem0g_persona": source.get("mem0g_persona", {}),
        "static_system_prompt": static_prompt,
        "personalization_prompts": {
            name: personalization_prompts[name] for name in generated_answers
        },
        # For the judge API: every candidate used the same static system prompt.
        "system_prompts": {name: static_prompt for name in generated_answers},
        "generated_answers": generated_answers,
        "reference_answers": source["reference_answers"],
        "trimmed_turns": source.get("trimmed_turns", 0),
        "skipped_methods": skipped,
        "config": {
            "model": run_config["model"],
            "base_url": run_config["base_url"],
            "think": run_config.get("think", False),
            "temperature": run_config.get("temperature", TEMPERATURE),
            "placement": "user",
        },
    }
    write_json(out_path, payload)
    logger.info("  User-placement generation cached to %s", out_path)
    return payload


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _judge_user_profile(conversation: dict[str, Any]) -> str | None:
    jsonl_persona = conversation.get("metadata", {}).get("persona")
    if isinstance(jsonl_persona, dict) and jsonl_persona:
        return format_jsonl_persona_as_user_profile(jsonl_persona)
    return None


def build_user_placement_result(
    conversation: dict[str, Any],
    gen_data: dict[str, Any],
    turn_similarities: list[dict[str, Any]],
    judge_rankings: list[dict[str, Any]],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    history = gen_data["history"]
    context_counts = {
        turn["turn_id"]: len(turn.get("contexts", [])) for turn in history
    }
    emg_persona = gen_data.get("emg_persona", {})
    mem0g_persona = gen_data.get("mem0g_persona", {})

    return {
        "config": {
            **run_config,
            "conversation_index": gen_data["conversation_index"],
            "placement": "user",
        },
        "conversation": {
            "id": gen_data.get("conversation_id") or conversation.get("conversation_id"),
            "trimmed_turns": gen_data.get("trimmed_turns", 0),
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
            "structured": _compact_structured_persona(
                gen_data.get("structured_persona", {})
            ),
            "freeform": gen_data.get("freeform_persona", ""),
            "emg": emg_persona,
            "mem0g": mem0g_persona,
            "emg_evidence": format_emg_evidence(emg_persona),
            "mem0g_evidence": format_mem0g_evidence(mem0g_persona),
        },
        "static_system_prompt": gen_data.get("static_system_prompt", ""),
        "personalization_prompts": gen_data.get("personalization_prompts", {}),
        "system_prompts": gen_data.get("system_prompts", {}),
        "skipped_methods": gen_data.get("skipped_methods", []),
        "evaluation": {
            "method_averages": compute_method_average_scores(turn_similarities),
            "turns": _build_evaluation_turns(turn_similarities, judge_rankings),
        },
    }


def run_evaluate_conversation(
    conversation: dict[str, Any],
    conversation_index: int,
    judge: VllmGenerator | None,
    run_config: dict[str, Any],
    *,
    force_reevaluate: bool = False,
) -> dict[str, Any]:
    """Judge cached user-placement answers for one conversation."""
    gen_path = _user_conversation_cache_path(conversation_index, run_config)
    eval_path = _user_evaluation_cache_path(conversation_index, run_config)
    if eval_path.exists() and not force_reevaluate:
        cached = _load_json(eval_path)
        if cached is not None and "evaluation" in cached:
            check_record(cached, conversation["conversation_id"], eval_path)
            check_settings(cached["config"], run_config, ("base_url", "judge_base_url", "dataset_sha256"), eval_path)
            if gen_path.exists() and "generation_sha256" in cached and file_digest(gen_path) != cached["generation_sha256"]:
                raise ValueError(f"{gen_path} has changed. Use --force-reevaluate to update the scores.")
            logger.info(
                "Conversation index=%d: loading cached user-placement evaluation from %s",
                conversation_index,
                eval_path,
            )
            return cached

    gen_data = _load_json(gen_path)
    if gen_data is None or "generated_answers" not in gen_data:
        raise FileNotFoundError(
            f"--evaluate-only requires cached user-placement generation for "
            f"conversation index={conversation_index} at {gen_path}. "
            f"Run with --generate-only first."
        )

    check_record(gen_data, conversation["conversation_id"], gen_path)
    check_settings(gen_data.get("config", {}), run_config, ("base_url",), gen_path)
    if judge is None:
        raise ValueError("A judge endpoint is required to score new answers.")

    generated_answers = gen_data["generated_answers"]
    reference_answers = gen_data["reference_answers"]
    history = gen_data["history"]
    system_prompts = gen_data.get("system_prompts") or {
        name: gen_data.get("static_system_prompt", "") for name in generated_answers
    }

    turn_similarities = _turn_score_records(reference_answers, generated_answers)

    logger.info(
        "Conversation index=%d: running rubric judge "
        "(%d candidates × ~9 LLM calls × %d turns)...",
        conversation_index,
        len(generated_answers),
        len(history),
    )
    judge_rankings = rubric_judge_answers(
        reference_answers,
        generated_answers,
        system_prompts,
        history,
        judge,
        user_profile=_judge_user_profile(conversation),
    )
    if judge_rankings:
        turn_similarities = attach_judge_rankings(turn_similarities, judge_rankings)

    result = build_user_placement_result(
        conversation,
        gen_data,
        turn_similarities,
        judge_rankings,
        run_config,
    )
    result["generation_sha256"] = file_digest(gen_path)
    if "source_sha256" in gen_data:
        result["source_generation_sha256"] = gen_data["source_sha256"]
    write_json(eval_path, result)
    logger.info("  User-placement evaluation cached to %s", eval_path)
    return result


# ---------------------------------------------------------------------------
# Comparison vs system-placement baselines
# ---------------------------------------------------------------------------


def _method_scores_from_eval(eval_data: dict[str, Any]) -> dict[str, float]:
    averages = eval_data.get("evaluation", {}).get("method_averages", {})
    out: dict[str, float] = {}
    for name, entry in averages.items():
        score = entry.get("score") if isinstance(entry, dict) else None
        if isinstance(score, (int, float)):
            out[name] = float(score)
    return out


def _dimension_means_from_eval(
    eval_data: dict[str, Any],
) -> dict[str, dict[str, float]]:
    dims: dict[str, dict[str, list[float]]] = {}
    for turn in eval_data.get("evaluation", {}).get("turns", []):
        for name, cand in turn.get("candidates", {}).items():
            for dim, val in (cand.get("dimension_scores") or {}).items():
                score = val.get("score") if isinstance(val, dict) else val
                if isinstance(score, (int, float)):
                    dims.setdefault(name, {}).setdefault(dim, []).append(float(score))
    return {
        name: {dim: sum(vals) / len(vals) for dim, vals in dim_map.items()}
        for name, dim_map in dims.items()
    }


def _load_compare_pair(
    conversation_index: int,
    run_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Load user- and system-placement eval caches, or print a skip reason."""
    user_path = _user_evaluation_cache_path(conversation_index, run_config)
    system_path = _source_evaluation_cache_path(
        conversation_index,
        run_config["model"],
        run_config["judge_model"],
        think=bool(run_config.get("think")),
        judge_think=bool(run_config.get("judge_think")),
        source_run_dir=Path(run_config["source_run_dir"]),
    )
    user_data = _load_json(user_path)
    system_data = _load_json(system_path)
    if user_data is None:
        print(f"conv {conversation_index}: missing user-placement eval at {user_path}")
        return None
    if system_data is None:
        print(
            f"conv {conversation_index}: missing system-placement eval at {system_path}"
        )
        return None
    check_record(system_data, user_data["conversation"]["id"], system_path)
    user_config = user_data.get("config", {})
    system_config = system_data.get("config", {})
    if "dataset_sha256" in user_config and "dataset_sha256" in system_config:
        check_settings(system_config, user_config, ("dataset_sha256",), system_path)
    def turn_identity(result):
        return [(turn["turn_id"], turn["query"]) for turn in result["conversation"]["turns"]]

    if turn_identity(user_data) != turn_identity(system_data):
        raise ValueError(f"System and user evaluations at index {conversation_index} have different reference turns.")
    source_hash = user_data.get("source_generation_sha256")
    if source_hash and system_data.get("generation_sha256", source_hash) != source_hash:
        raise ValueError(f"Placement evaluations at index {conversation_index} used different source generations.")
    return user_data, system_data


def _shared_methods(
    user_data: dict[str, Any],
    system_data: dict[str, Any],
) -> list[str]:
    user_scores = _method_scores_from_eval(user_data)
    system_scores = _method_scores_from_eval(system_data)
    return sorted(set(user_scores) & set(system_scores) - EXCLUDED_METHODS)


def _ordered_dimensions(
    user_dims: dict[str, dict[str, float]],
    system_dims: dict[str, dict[str, float]],
) -> list[str]:
    """Return rubric dimensions in canonical order, then any extras."""
    known = list(_DIMENSIONS.keys())
    present: set[str] = set()
    for dim_map in (*user_dims.values(), *system_dims.values()):
        present.update(dim_map)
    ordered = [d for d in known if d in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compare_conversation(
    conversation_index: int,
    run_config: dict[str, Any],
) -> None:
    """Print composite and key-dimension deltas: user_placement − system_placement."""
    pair = _load_compare_pair(conversation_index, run_config)
    if pair is None:
        return
    user_data, system_data = pair

    user_scores = _method_scores_from_eval(user_data)
    system_scores = _method_scores_from_eval(system_data)
    user_dims = _dimension_means_from_eval(user_data)
    system_dims = _dimension_means_from_eval(system_data)
    skipped = user_data.get("skipped_methods") or []

    n_turns = len(user_data.get("conversation", {}).get("turns", []))
    print(
        f"\n=== conv {conversation_index} "
        f"({user_data.get('conversation', {}).get('id', '?')}, "
        f"{n_turns} turns) — Δ = user_placement − system_placement ==="
    )
    if skipped:
        print(f"  skipped (context length): {', '.join(skipped)}")

    header = (
        f"{'method':45s} {'sys':>7s} {'user':>7s} {'Δ':>7s} "
        f"{'Δpref':>7s} {'Δexprt':>7s}"
    )
    print(header)
    print("-" * len(header))

    shared = _shared_methods(user_data, system_data)
    deltas: list[float] = []
    for name in shared:
        sys_s = system_scores[name]
        usr_s = user_scores[name]
        delta = usr_s - sys_s
        deltas.append(delta)
        pref_s = system_dims.get(name, {}).get("preference_alignment")
        pref_u = user_dims.get(name, {}).get("preference_alignment")
        exp_s = system_dims.get(name, {}).get("expertise_calibration")
        exp_u = user_dims.get(name, {}).get("expertise_calibration")
        d_pref = (
            f"{pref_u - pref_s:+.3f}"
            if isinstance(pref_s, float) and isinstance(pref_u, float)
            else "   n/a"
        )
        d_exp = (
            f"{exp_u - exp_s:+.3f}"
            if isinstance(exp_s, float) and isinstance(exp_u, float)
            else "   n/a"
        )
        print(
            f"{name:45s} {sys_s:7.3f} {usr_s:7.3f} {delta:+7.3f} "
            f"{d_pref:>7s} {d_exp:>7s}"
        )

    if deltas:
        print(
            f"{'MEAN (shared methods)':45s} {'':>7s} {'':>7s} "
            f"{sum(deltas) / len(deltas):+7.3f}"
        )


def compare_conversation_dimensions(
    conversation_index: int,
    run_config: dict[str, Any],
) -> None:
    """Print per-rubric-dimension deltas: user_placement − system_placement."""
    pair = _load_compare_pair(conversation_index, run_config)
    if pair is None:
        return
    user_data, system_data = pair

    user_dims = _dimension_means_from_eval(user_data)
    system_dims = _dimension_means_from_eval(system_data)
    skipped = user_data.get("skipped_methods") or []
    shared = _shared_methods(user_data, system_data)
    dimensions = _ordered_dimensions(user_dims, system_dims)

    n_turns = len(user_data.get("conversation", {}).get("turns", []))
    print(
        f"\n=== conv {conversation_index} "
        f"({user_data.get('conversation', {}).get('id', '?')}, "
        f"{n_turns} turns) — per-dimension Δ = user − system ==="
    )
    if skipped:
        print(f"  skipped (context length): {', '.join(skipped)}")
    if not shared:
        print("  no shared personalized methods to compare")
        return
    if not dimensions:
        print("  no dimension scores found in evaluation caches")
        return

    for dim in dimensions:
        label = _DIMENSIONS.get(dim, {}).get("label", dim)
        print(f"\n-- {label} ({dim}) --")
        header = f"{'method':45s} {'sys':>7s} {'user':>7s} {'Δ':>7s}"
        print(header)
        print("-" * len(header))
        dim_deltas: list[float] = []
        for name in shared:
            sys_s = system_dims.get(name, {}).get(dim)
            usr_s = user_dims.get(name, {}).get(dim)
            if not isinstance(sys_s, float) or not isinstance(usr_s, float):
                print(f"{name:45s} {'n/a':>7s} {'n/a':>7s} {'n/a':>7s}")
                continue
            delta = usr_s - sys_s
            dim_deltas.append(delta)
            print(f"{name:45s} {sys_s:7.3f} {usr_s:7.3f} {delta:+7.3f}")
        if dim_deltas:
            print(
                f"{'MEAN (shared methods)':45s} {'':>7s} {'':>7s} "
                f"{sum(dim_deltas) / len(dim_deltas):+7.3f}"
            )

    # Compact Δ-only matrix for scanning across dimensions.
    print("\n-- Δ matrix (user − system) --")
    col_w = 7
    header = f"{'method':45s}" + "".join(
        f"{_DIMENSION_SHORT_LABELS.get(dim, dim[:col_w]):>{col_w}s}" for dim in dimensions
    )
    print(header)
    print("-" * len(header))
    mean_by_dim: dict[str, list[float]] = {dim: [] for dim in dimensions}
    for name in shared:
        cells: list[str] = []
        for dim in dimensions:
            sys_s = system_dims.get(name, {}).get(dim)
            usr_s = user_dims.get(name, {}).get(dim)
            if not isinstance(sys_s, float) or not isinstance(usr_s, float):
                cells.append(f"{'n/a':>{col_w}s}")
                continue
            delta = usr_s - sys_s
            mean_by_dim[dim].append(delta)
            cells.append(f"{delta:+{col_w}.3f}")
        print(f"{name:45s}" + "".join(cells))
    mean_cells: list[str] = []
    for dim in dimensions:
        vals = mean_by_dim[dim]
        if not vals:
            mean_cells.append(f"{'n/a':>{col_w}s}")
        else:
            mean_cells.append(f"{sum(vals) / len(vals):+{col_w}.3f}")
    print(f"{'MEAN (shared methods)':45s}" + "".join(mean_cells))


def _delta_to_win(delta: float, *, epsilon: float = WIN_TIE_EPSILON) -> int:
    """Map a user−system delta to +1 (user win), -1 (system win), or 0 (tie)."""
    if abs(delta) < epsilon:
        return 0
    return 1 if delta > 0 else -1


def _compute_win_matrix(
    user_data: dict[str, Any],
    system_data: dict[str, Any],
) -> dict[str, Any] | None:
    """Build win-matrix data for one conversation, or None if nothing to compare."""
    user_scores = _method_scores_from_eval(user_data)
    system_scores = _method_scores_from_eval(system_data)
    user_dims = _dimension_means_from_eval(user_data)
    system_dims = _dimension_means_from_eval(system_data)
    shared = _shared_methods(user_data, system_data)
    dimensions = _ordered_dimensions(user_dims, system_dims)
    columns = ["composite", *dimensions]
    if not shared or not columns:
        return None

    wins: dict[str, dict[str, int]] = {}
    user_wins = 0
    system_wins = 0
    ties = 0

    for name in shared:
        row: dict[str, int] = {}
        for col in columns:
            if col == "composite":
                sys_s = system_scores.get(name)
                usr_s = user_scores.get(name)
            else:
                sys_s = system_dims.get(name, {}).get(col)
                usr_s = user_dims.get(name, {}).get(col)
            if not isinstance(sys_s, float) or not isinstance(usr_s, float):
                continue
            win = _delta_to_win(usr_s - sys_s)
            row[col] = win
            if win > 0:
                user_wins += 1
            elif win < 0:
                system_wins += 1
            else:
                ties += 1
        if row:
            wins[name] = row

    if not wins:
        return None

    return {
        "columns": columns,
        "methods": shared,
        "wins": wins,
        "user_wins": user_wins,
        "system_wins": system_wins,
        "ties": ties,
        "skipped_methods": list(user_data.get("skipped_methods") or []),
        "conversation_id": user_data.get("conversation", {}).get("id", "?"),
        "n_turns": len(user_data.get("conversation", {}).get("turns", [])),
    }


def _win_letter(win: int) -> str:
    """Map a win code to U (user), S (system), or T (tie)."""
    if win > 0:
        return "U"
    if win < 0:
        return "S"
    return "T"


def _ust_counts(vals: list[int]) -> tuple[int, int, int]:
    """Count user wins / system wins / ties from win codes."""
    u = sum(1 for v in vals if v > 0)
    s = sum(1 for v in vals if v < 0)
    t = sum(1 for v in vals if v == 0)
    return u, s, t


def _fmt_ust(u: int, s: int, t: int, width: int) -> str:
    return f"{u}/{s}/{t}".rjust(width)


def _print_win_matrix_table(
    *,
    title: str,
    columns: list[str],
    methods: list[str],
    cell_values: dict[str, dict[str, float]],
    user_wins: int,
    system_wins: int,
    ties: int,
    skipped_methods: list[str] | None = None,
) -> None:
    """Print one win matrix with U/S/T cells, a U/S/T total row, and totals line."""
    print(f"\n{title}")
    if skipped_methods:
        print(f"  skipped (context length): {', '.join(skipped_methods)}")
    if not methods or not columns:
        print("  no shared personalized methods to compare")
        return

    # Wide enough for letter cells and for TOTAL U/S/T across methods.
    n_methods = len(methods)
    col_w = max(7, len(f"{n_methods}/{n_methods}/{n_methods}"))
    header = f"{'method':45s}" + "".join(
        f"{_DIMENSION_SHORT_LABELS.get(col, col[:col_w]):>{col_w}s}" for col in columns
    )
    print(header)
    print("-" * len(header))

    wins_by_col: dict[str, list[int]] = {col: [] for col in columns}
    for name in methods:
        cells: list[str] = []
        row = cell_values.get(name, {})
        for col in columns:
            if col not in row:
                cells.append(f"{'n/a':>{col_w}s}")
                continue
            win = int(row[col])
            wins_by_col[col].append(win)
            cells.append(f"{_win_letter(win):>{col_w}s}")
        print(f"{name:45s}" + "".join(cells))

    total_cells: list[str] = []
    for col in columns:
        vals = wins_by_col[col]
        if not vals:
            total_cells.append(f"{'n/a':>{col_w}s}")
        else:
            total_cells.append(_fmt_ust(*_ust_counts(vals), col_w))
    print(f"{'TOTAL (shared methods)':45s}" + "".join(total_cells))

    print(
        f"  totals: user wins={user_wins}  system wins={system_wins}  ties={ties}  "
        f"(cells={user_wins + system_wins + ties})"
    )


def compare_conversation_wins(
    conversation_index: int,
    run_config: dict[str, Any],
) -> dict[str, Any] | None:
    """Print a win matrix for one conversation; return matrix data for aggregation."""
    pair = _load_compare_pair(conversation_index, run_config)
    if pair is None:
        return None
    user_data, system_data = pair

    matrix = _compute_win_matrix(user_data, system_data)
    title = (
        f"=== conv {conversation_index} "
        f"({user_data.get('conversation', {}).get('id', '?')}, "
        f"{len(user_data.get('conversation', {}).get('turns', []))} turns) — win matrix "
        f"(U=user / S=system / T=tie, |Δ| < {WIN_TIE_EPSILON} => T) ==="
    )
    if matrix is None:
        print(f"\n{title}")
        skipped = user_data.get("skipped_methods") or []
        if skipped:
            print(f"  skipped (context length): {', '.join(skipped)}")
        print("  no shared personalized methods to compare")
        return None

    _print_win_matrix_table(
        title=title,
        columns=matrix["columns"],
        methods=matrix["methods"],
        cell_values=matrix["wins"],
        user_wins=matrix["user_wins"],
        system_wins=matrix["system_wins"],
        ties=matrix["ties"],
        skipped_methods=matrix["skipped_methods"],
    )
    return matrix


def _paper_method_latex_label(name: str) -> str:
    """LaTeX math header matching biomedical_persona_eval_paper.py."""
    return _PAPER_METHOD_MATH.get(name, name.replace("_", r"\_"))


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


def _aggregate_wins(matrices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pool per-conversation win matrices into an ALL CONVERSATIONS table.

    Returns ``None`` when *matrices* is empty.
    """
    if not matrices:
        return None

    # Preserve first-seen column/method order, then append any extras.
    columns: list[str] = []
    methods: list[str] = []
    seen_cols: set[str] = set()
    seen_methods: set[str] = set()
    for matrix in matrices:
        for col in matrix["columns"]:
            if col not in seen_cols:
                seen_cols.add(col)
                columns.append(col)
        for name in matrix["methods"]:
            if name not in seen_methods:
                seen_methods.add(name)
                methods.append(name)

    pooled: dict[str, dict[str, list[int]]] = {
        name: {col: [] for col in columns} for name in methods
    }
    user_wins = 0
    system_wins = 0
    ties = 0
    for matrix in matrices:
        user_wins += matrix["user_wins"]
        system_wins += matrix["system_wins"]
        ties += matrix["ties"]
        for name, row in matrix["wins"].items():
            for col, win in row.items():
                pooled[name][col].append(int(win))

    # Per-cell U/S/T and per-row totals excluding composite.
    non_compos_cols = [col for col in columns if col != "composite"]
    cell_ust: dict[str, dict[str, tuple[int, int, int]]] = {}
    row_ust: dict[str, tuple[int, int, int]] = {}
    for name in methods:
        cell_ust[name] = {}
        ru = rs = rt = 0
        for col in columns:
            vals = pooled[name][col]
            if not vals:
                continue
            u, s, t = _ust_counts(vals)
            cell_ust[name][col] = (u, s, t)
            if col != "composite":
                ru += u
                rs += s
                rt += t
        row_ust[name] = (ru, rs, rt)

    # Highest system wins (excl. compos) first; tie-break by method name.
    methods = sorted(
        methods,
        key=lambda name: (-row_ust[name][1], name),
    )

    col_totals: dict[str, list[int]] = {col: [0, 0, 0] for col in columns}
    grand_row = [0, 0, 0]
    for name in methods:
        for col in columns:
            if col not in cell_ust[name]:
                continue
            u, s, t = cell_ust[name][col]
            col_totals[col][0] += u
            col_totals[col][1] += s
            col_totals[col][2] += t
        ru, rs, rt = row_ust[name]
        grand_row[0] += ru
        grand_row[1] += rs
        grand_row[2] += rt

    return {
        "columns": columns,
        "non_compos_cols": non_compos_cols,
        "methods": methods,
        "cell_ust": cell_ust,
        "row_ust": row_ust,
        "col_totals": col_totals,
        "grand_row": grand_row,
        "n_convs": len(matrices),
        "user_wins": user_wins,
        "system_wins": system_wins,
        "ties": ties,
    }


def print_aggregate_wins(matrices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Print pooled U/S/T win counts and totals across all compared conversations."""
    agg = _aggregate_wins(matrices)
    if agg is None:
        print("\n=== ALL CONVERSATIONS — no win matrices to aggregate ===")
        return None

    columns = agg["columns"]
    methods = agg["methods"]
    cell_ust = agg["cell_ust"]
    row_ust = agg["row_ust"]
    col_totals = agg["col_totals"]
    grand_row = agg["grand_row"]
    n_convs = agg["n_convs"]
    non_compos_cols = agg["non_compos_cols"]
    user_wins = agg["user_wins"]
    system_wins = agg["system_wins"]
    ties = agg["ties"]

    n_methods = max(len(methods), 1)
    max_row_cells = n_convs * max(len(non_compos_cols), 1)
    # TOTAL row sums U/S/T across methods, so columns must fit n_convs * n_methods.
    max_col_total = n_convs * n_methods
    max_grand_cells = max_row_cells * n_methods
    col_gap = 2  # extra spaces so adjacent U/S/T triples never run together
    col_w = max(9, len(f"{max_col_total}/{max_col_total}/{max_col_total}")) + col_gap
    total_w = max(
        col_w,
        len(f"{max_row_cells}/{max_row_cells}/{max_row_cells}") + col_gap,
        len(f"{max_grand_cells}/{max_grand_cells}/{max_grand_cells}") + col_gap,
    )

    print(
        f"\n=== ALL CONVERSATIONS (n={n_convs}) — aggregate win matrix "
        f"(U/S/T = user wins / system wins / ties; "
        f"rows sorted by system wins excl. compos; "
        f"total excl. compos) ==="
    )
    display_cols = [*columns, "row_total"]
    widths = {col: (total_w if col == "row_total" else col_w) for col in display_cols}
    header = f"{'method':45s}" + "".join(
        f"{_DIMENSION_SHORT_LABELS.get(col, col[: widths[col]]):>{widths[col]}s}"
        for col in display_cols
    )
    print(header)
    print("-" * len(header))

    for name in methods:
        cells: list[str] = []
        for col in columns:
            if col not in cell_ust[name]:
                cells.append(f"{'n/a':>{col_w}s}")
                continue
            cells.append(_fmt_ust(*cell_ust[name][col], col_w))
        cells.append(_fmt_ust(*row_ust[name], total_w))
        print(f"{name:45s}" + "".join(cells))

    total_cells = [
        _fmt_ust(*col_totals[col], col_w) if any(col_totals[col]) else f"{'n/a':>{col_w}s}"
        for col in columns
    ]
    total_cells.append(_fmt_ust(*grand_row, total_w))
    print(f"{'TOTAL (shared methods)':45s}" + "".join(total_cells))
    print(
        f"  totals: user wins={user_wins}  system wins={system_wins}  ties={ties}  "
        f"(cells={user_wins + system_wins + ties})"
    )
    print(
        f"  totals excl. compos: user wins={grand_row[0]}  "
        f"system wins={grand_row[1]}  ties={grand_row[2]}  "
        f"(cells={sum(grand_row)})"
    )
    return agg


def render_aggregate_wins_latex(agg: dict[str, Any]) -> str:
    """Render the ALL CONVERSATIONS win matrix as a booktabs table (no composite)."""
    methods: list[str] = agg["methods"]
    cell_ust: dict[str, dict[str, tuple[int, int, int]]] = agg["cell_ust"]
    row_ust: dict[str, tuple[int, int, int]] = agg["row_ust"]
    col_totals: dict[str, list[int]] = agg["col_totals"]
    grand_row: list[int] = agg["grand_row"]
    n_convs: int = agg["n_convs"]
    tex_cols: list[str] = list(agg["non_compos_cols"])
    display_cols = [*tex_cols, "row_total"]
    n_cols = 1 + len(display_cols)

    caption = (
        "Win counts for placing the personalization text in the user message ($U$) "
        "versus the system prompt ($S$), aggregated over "
        f"${n_convs}$ conversations. Each cell is $U$/$S$/$T$ "
        "(user wins / system wins / ties). A tie is "
        f"$|\\Delta| < {WIN_TIE_EPSILON}$. Rows are sorted by system wins. "
        "The Total column and Total row exclude the composite score."
    )
    headers = ["Method"] + [
        "Total"
        if col == "row_total"
        else _PAPER_DIMENSION_ABBREV.get(col, _latex_escape_text(col))
        for col in display_cols
    ]
    colspec = "l" + "c" * (n_cols - 1)

    def fmt_ust(u: int, s: int, t: int) -> str:
        return f"{u}/{s}/{t}"

    lines = [
        "% Requires \\usepackage{booktabs,graphicx}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{tab:user-placement-wins}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for name in methods:
        cells = [_paper_method_latex_label(name)]
        for col in tex_cols:
            if col not in cell_ust[name]:
                cells.append("---")
            else:
                cells.append(fmt_ust(*cell_ust[name][col]))
        cells.append(fmt_ust(*row_ust[name]))
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    total_cells = ["Total"]
    for col in tex_cols:
        tot = col_totals[col]
        if any(tot):
            total_cells.append(fmt_ust(*tot))
        else:
            total_cells.append("---")
    total_cells.append(fmt_ust(*grand_row))
    lines.append(" & ".join(total_cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def write_aggregate_wins_tex(path: Path, agg: dict[str, Any] | None) -> None:
    """Write the ALL CONVERSATIONS booktabs table to *path*."""
    if agg is None:
        print(f"--tex-output: no aggregate win matrix to write to {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    body = render_aggregate_wins_latex(agg)
    path.write_text(
        "% Auto-generated by scripts/biomedical_user_placement_eval.py\n"
        + body.lstrip()
        + ("" if body.endswith("\n") else "\n"),
        encoding="utf-8",
    )
    print(f"LaTeX table written to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def write_placement_table(path: Path, matrices: list[dict[str, Any]]) -> None:
    """Aggregate per-conversation U/S/T for the three methods and six metrics in Table 2."""
    methods = ("structured_persona_and_history_template", "freeform_persona_and_history",
               "mem0g_persona_and_history_template")
    dimensions = ("completeness", "context_grounding", "epistemic_honesty",
                  "expertise_calibration", "preference_alignment", "helpfulness_and_actionability")
    identities = [matrix["conversation_id"] for matrix in matrices]
    if len(set(identities)) != len(identities):
        raise ValueError("Table 2 requires each selected conversation exactly once.")
    rows = []
    for length in (4, 6, 7, 8):
        cohort = [matrix for matrix in matrices if matrix["n_turns"] == length]
        if not cohort:
            continue
        cells = []
        for dimension in dimensions:
            values = [matrix["wins"][method][dimension] for matrix in cohort for method in methods]
            cells.append("/".join(str(values.count(outcome)) for outcome in (1, -1, 0)))
        rows.append([length, len(cohort), *cells])
    if not rows:
        raise ValueError("Table 2 requires evaluated conversations of length 4, 6, 7, or 8.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["turns", "conversations", *dimensions])
        writer.writerows(rows)


def _parse_indices(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("conversation index list is empty")
    indices: list[int] = []
    for part in parts:
        try:
            indices.append(int(part))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid conversation index {part!r}; expected integers"
            ) from exc
    return indices


def select_cached_indices_by_turn_count(
    conversations: list[dict[str, Any]],
    num_turns: int,
    model: str,
    think: bool,
    source_run_dir: Path = SOURCE_RESULTS_DIR,
) -> list[int]:
    """Return indices with exactly *num_turns* QA turns and a source gen cache.

    Matches are taken in dataset order. Conversations that match the turn
    count but lack a source generation cache for *model* / *think* are
    skipped (logged). Raises if none remain.
    """
    matches = select_conversations_by_turn_count(conversations, num_turns, None)
    indices: list[int] = []
    skipped_no_cache = 0
    for idx, _conv in matches:
        if _source_conversation_cache_path(idx, model, think, source_run_dir).exists():
            indices.append(idx)
        else:
            skipped_no_cache += 1

    if skipped_no_cache:
        logger.info(
            "Skipped %d conversation(s) with --num-turns %d but no source "
            "generation cache for model=%s think=%s under %s",
            skipped_no_cache,
            num_turns,
            model,
            think,
            source_run_dir,
        )

    if not indices:
        raise ValueError(
            f"No conversations with --num-turns {num_turns} have a source "
            f"generation cache for model={model!r} think={think} under "
            f"{source_run_dir}. Run biomedical_persona_eval.py "
            "generation first."
        )

    logger.info(
        "Selected %d conversation(s) with --num-turns %d and source cache: %s",
        len(indices),
        num_turns,
        indices,
    )
    return indices


def select_indices_from_cached_evaluations(
    model: str,
    judge_model: str,
    *,
    think: bool = False,
    judge_think: bool = False,
    source_run_dir: Path = SOURCE_RESULTS_DIR,
) -> list[int]:
    """Return sorted indices with matching source eval and generation caches.

    Scans ``evaluation_dir`` for rubric-only evaluation caches that
    match *model* / *judge_model* / think flags. Indices whose matching source
    generation cache is missing are skipped (logged). Raises if none remain.
    """
    model_slug = _slug_model(model)
    judge_slug = _slug_model(judge_model)
    think_suffix = "_think" if think else ""
    judge_think_suffix = "_judgethink" if judge_think else ""
    name_suffix = (
        f"_{model_slug}{think_suffix}"
        f"_{judge_slug}{judge_think_suffix}_rubric-only.json"
    )
    prefix = "conv_"

    candidates: list[int] = []
    evaluation_dir = source_run_dir / "evaluations"
    if evaluation_dir.is_dir():
        for path in evaluation_dir.iterdir():
            name = path.name
            if not (path.is_file() and name.startswith(prefix) and name.endswith(name_suffix)):
                continue
            mid = name[len(prefix) : -len(name_suffix)]
            # Filename is conv_{idx}{name_suffix}; idx must be the whole mid.
            if not mid.isdigit():
                continue
            candidates.append(int(mid))

    candidates = sorted(set(candidates))
    indices: list[int] = []
    skipped_no_gen = 0
    for idx in candidates:
        if _source_conversation_cache_path(idx, model, think, source_run_dir).exists():
            indices.append(idx)
        else:
            skipped_no_gen += 1

    if skipped_no_gen:
        logger.info(
            "Skipped %d conversation(s) with a matching source evaluation "
            "cache but no source generation cache for model=%s think=%s "
            "under %s",
            skipped_no_gen,
            model,
            think,
            source_run_dir,
        )

    if not indices:
        raise ValueError(
            "No conversations have both a matching source evaluation cache "
            f"under {evaluation_dir} and a source generation cache "
            f"under {source_run_dir} for model={model!r} "
            f"judge_model={judge_model!r} think={think} "
            f"judge_think={judge_think}."
        )

    logger.info(
        "Selected %d conversation(s) with --all-cached-evaluations: %s",
        len(indices),
        indices,
    )
    return indices


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate biomedical persona answers with personalization moved "
            "into the user prompt (static system prompt), then rubric-judge "
            "and compare against existing system-placement evaluations."
        ),
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Conversation JSONL used for the system run.")
    parser.add_argument("--source-run-dir", type=Path, default=SOURCE_RESULTS_DIR, help="System-placement run directory.")
    parser.add_argument("--run-dir", type=Path, default=RESULTS_DIR, help="Output directory for user-placement caches.")
    parser.add_argument("--paper-table", type=Path, help="With --compare-wins, write Table 2 counts by evaluated length as CSV.")
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--conversation-indices",
        type=_parse_indices,
        default=None,
        metavar="IDX,IDX,...",
        help=(
            "Comma-separated conversation indices to run "
            f"(default: {','.join(map(str, DEFAULT_CONVERSATION_INDICES))}). "
            "Mutually exclusive with --num-turns and --all-cached-evaluations."
        ),
    )
    selection_group.add_argument(
        "--num-turns",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run all conversations with exactly N extracted QA turns that "
            "already have a source generation cache for --model/--think "
            "(dataset order). Mutually exclusive with --conversation-indices "
            "and --all-cached-evaluations."
        ),
    )
    selection_group.add_argument(
        "--all-cached-evaluations",
        action="store_true",
        default=False,
        help=(
            "Run every conversation that has a matching source rubric-only "
            "evaluation cache (for --model/--judge-model/--think/"
            "--judge-think) and a matching source generation cache. Indices "
            "are sorted ascending. Mutually exclusive with "
            "--conversation-indices and --num-turns."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Generation model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help=f"Generation vLLM base URL (default: {DEFAULT_MODEL_BASE_URL}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable chain-of-thought for the generation model.",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=(
            f"Judge model (default: {DEFAULT_JUDGE_MODEL}; matches existing "
            "system-placement rubric caches)."
        ),
    )
    parser.add_argument(
        "--judge-base-url",
        default=DEFAULT_JUDGE_BASE_URL,
        help=f"Judge vLLM base URL (default: {DEFAULT_JUDGE_BASE_URL}).",
    )
    parser.add_argument(
        "--judge-think",
        action="store_true",
        default=None,
        help="Enable chain-of-thought for the judge. Defaults to --think when unset.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--generate-only",
        action="store_true",
        default=False,
        help="Only generate and cache user-placement answers (no judge).",
    )
    mode_group.add_argument(
        "--evaluate-only",
        action="store_true",
        default=False,
        help="Only rubric-judge cached user-placement answers.",
    )
    mode_group.add_argument(
        "--compare",
        action="store_true",
        default=False,
        help=(
            "Only print composite user−system score deltas from existing "
            "evaluation caches (no LLM calls). Also shows Δpref / Δexpertise."
        ),
    )
    mode_group.add_argument(
        "--compare-dimensions",
        action="store_true",
        default=False,
        help=(
            "Only print per-rubric-dimension user−system deltas from existing "
            "evaluation caches (no LLM calls). One table per dimension plus a "
            "compact Δ matrix."
        ),
    )
    mode_group.add_argument(
        "--compare-wins",
        action="store_true",
        default=False,
        help=(
            "Print a per-conversation win matrix over composite + rubric "
            "dimensions (U=user, S=system, T=tie when |Δ| < 0.001), "
            "then an aggregate U/S/T count matrix and total user/system/tie "
            "counts across all compared conversations."
        ),
    )
    parser.add_argument(
        "--tex-output",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Write a booktabs LaTeX table of the ALL CONVERSATIONS win matrix "
            "(composite column omitted). Requires --compare-wins. If PATH is "
            "omitted, writes all_conversations_wins.tex in the placement run directory."
        ),
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        default=False,
        help="Ignore existing user-placement generation caches and regenerate.",
    )
    parser.add_argument(
        "--force-reevaluate",
        action="store_true",
        default=False,
        help="Ignore existing user-placement evaluation caches and re-judge.",
    )
    return parser


def _build_run_config(args: argparse.Namespace) -> dict[str, Any]:
    judge_think = args.think if args.judge_think is None else args.judge_think
    if args.generate_only:
        mode = "generate_only"
    elif args.evaluate_only:
        mode = "evaluate_only"
    elif args.compare_dimensions:
        mode = "compare_dimensions"
    elif args.compare_wins:
        mode = "compare_wins"
    else:
        mode = "compare"
    return {
        "input": str(args.input),
        "run_dir": str(args.run_dir),
        "source_run_dir": str(args.source_run_dir),
        "model": args.model,
        "base_url": args.base_url,
        "think": args.think,
        "judge_model": args.judge_model,
        "judge_base_url": args.judge_base_url,
        "judge_think": judge_think,
        "temperature": TEMPERATURE,
        "mode": mode,
        "judge_mode": "rubric-only",
        "placement": "user",
        "num_turns": args.num_turns,
        "all_cached_evaluations": bool(args.all_cached_evaluations),
        "conversation_indices": (
            list(args.conversation_indices)
            if args.conversation_indices is not None
            else list(DEFAULT_CONVERSATION_INDICES)
        ),
    }


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.run_dir.resolve() == args.source_run_dir.resolve():
        raise SystemExit("Placement outputs require a different directory from the system run.")
    if args.paper_table and not args.compare_wins:
        raise SystemExit("--paper-table requires --compare-wins")
    if args.tex_output is not None and not args.compare_wins:
        raise SystemExit("--tex-output requires --compare-wins")

    run_config = _build_run_config(args)
    mode = run_config["mode"]

    conversations: list[dict[str, Any]] | None = None
    if mode in ("generate_only", "evaluate_only"):
        conversations = load_conversations(args.input)
        run_config["dataset_sha256"] = file_digest(args.input)
        if not args.source_run_dir.is_dir():
            raise SystemExit(f"System run directory missing: {args.source_run_dir}")
        bind_run(args.source_run_dir, run_config["dataset_sha256"], read_only=True)
        bind_run(args.run_dir, run_config["dataset_sha256"], source_run=args.source_run_dir)
    if args.all_cached_evaluations:
        try:
            indices = select_indices_from_cached_evaluations(
                run_config["model"],
                run_config["judge_model"],
                think=bool(run_config.get("think")),
                judge_think=bool(run_config.get("judge_think")),
                source_run_dir=args.source_run_dir,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        run_config["conversation_indices"] = indices
    elif args.num_turns is not None:
        if conversations is None:
            conversations = load_conversations(args.input)
        try:
            indices = select_cached_indices_by_turn_count(
                conversations,
                args.num_turns,
                run_config["model"],
                bool(run_config.get("think")),
                source_run_dir=args.source_run_dir,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        run_config["conversation_indices"] = indices
    else:
        indices = list(run_config["conversation_indices"])

    if mode == "compare":
        for idx in indices:
            compare_conversation(idx, run_config)
        return

    if mode == "compare_dimensions":
        for idx in indices:
            compare_conversation_dimensions(idx, run_config)
        return

    if mode == "compare_wins":
        matrices: list[dict[str, Any]] = []
        for idx in indices:
            matrix = compare_conversation_wins(idx, run_config)
            if matrix is not None:
                matrices.append(matrix)
        if args.paper_table:
            if len(matrices) != len(indices):
                raise SystemExit("Missing paired evaluations for the selected Table 2 cohort.")
            write_placement_table(args.paper_table, matrices)
        agg = print_aggregate_wins(matrices)
        if args.tex_output is not None:
            write_aggregate_wins_tex(Path(args.tex_output) if args.tex_output else args.run_dir / "all_conversations_wins.tex", agg)
        return

    if conversations is None:
        conversations = load_conversations(Path(run_config["input"]))
    last = len(conversations) - 1
    for idx in indices:
        if idx < 0 or idx > last:
            raise SystemExit(
                f"Conversation index {idx} out of range (valid: 0..{last})."
            )

    generator: VllmGenerator | None = None
    if mode == "generate_only":
        generator = VllmGenerator(
            args.model,
            base_url=args.base_url,
            think=args.think,
            temperature=TEMPERATURE,
        )

    judge: VllmGenerator | None = None
    if mode == "evaluate_only":
        needs_judge = args.force_reevaluate or any(
            _load_json(_user_evaluation_cache_path(idx, run_config)) is None
            for idx in indices
        )
        if needs_judge:
            judge = VllmGenerator(
                run_config["judge_model"],
                base_url=run_config["judge_base_url"],
                think=run_config["judge_think"],
                temperature=TEMPERATURE,
            )

    failed = []
    for conversation_index in indices:
        conversation = conversations[conversation_index]
        try:
            if mode == "generate_only":
                assert generator is not None
                gen_data = run_generate_conversation(
                    conversation_index,
                    generator,
                    run_config,
                    conversation_id=conversation["conversation_id"],
                    force_regenerate=args.force_regenerate,
                )
                print(
                    f"Generation cached: "
                    f"{_user_conversation_cache_path(conversation_index, run_config)} "
                    f"({len(gen_data.get('generated_answers', {}))} methods, "
                    f"skipped={gen_data.get('skipped_methods', [])})",
                    flush=True,
                )

            if mode == "evaluate_only":
                result = run_evaluate_conversation(
                    conversation, conversation_index, judge, run_config,
                    force_reevaluate=args.force_reevaluate,
                )
                eval_path = _user_evaluation_cache_path(conversation_index, run_config)
                print(f"Evaluation cached: {eval_path}", flush=True)
                averages = result.get("evaluation", {}).get("method_averages", {})
                if averages:
                    print("  method averages (composite):", flush=True)
                    for name in sorted(averages):
                        score = averages[name].get("score")
                        if isinstance(score, (int, float)):
                            print(f"    {name}: {score:.4f}", flush=True)

        except Exception:
            failed.append(conversation_index)
            logger.exception(
                "Conversation index=%d failed; skipping to next.",
                conversation_index,
            )
            continue

    if failed:
        raise SystemExit(f"Failed conversation indices: {failed}. Re-run the same command to resume.")
    if mode == "evaluate_only":
        print("\n---- Comparison vs system-placement (where both caches exist) ----")
        for idx in indices:
            compare_conversation(idx, run_config)


if __name__ == "__main__":
    main()
