"""LLM-as-a-Verifier judge adapter for biomedical persona evaluation.

Drop-in alternative to ``rubric_judge.rubric_judge_answers`` that scores
candidate answers using LAaV's logprob-based fine-grained rewards instead of
discrete JSON rubric scores.

Two modes:
  absolute — per-dimension ``compare()`` calls (default; schema-compatible output)
  rank     — ``select()`` pivot tournament per turn (ranking only)
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    from spikes.rubric_judge import (
        _DIMENSIONS,
        compute_composite_score,
        format_retrieved_context,
    )
except ModuleNotFoundError:
    from rubric_judge import (  # type: ignore
        _DIMENSIONS,
        compute_composite_score,
        format_retrieved_context,
    )

logger = logging.getLogger(__name__)

CRITERIA_FILE = Path(__file__).resolve().parent / "criteria" / "biomedical_rag.md"

VerifierMode = Literal["absolute", "rank"]

GROUND_TRUTH_NOTE = (
    "You are evaluating RAG answers for biomedical Q&A.\n"
    "Trajectory A is the candidate answer under evaluation.\n"
    "Trajectory B is the reference answer (BioASQ exact answer plus reference response).\n"
    "Use the retrieved context and user profile in the task description as ground truth.\n"
    "Do not reward content that is unsupported by the retrieved context."
)

_PREFERENCE_SIGNAL_MARKERS = (
    "preferred_format",
    "communication_style",
    "prefers_tone",
    "prefers_depth",
    "preferred tone",
    "preferred format",
)


@dataclass
class VerifierConfig:
    """Configuration for the LAaV judge backend."""

    judge_base_url: str
    judge_model: str | None = None
    mode: VerifierMode = "absolute"
    n_evaluations: int = 1
    pivots: int = 2
    seed: int = 0
    max_workers: int = 8
    cache_dir: Path | None = None


def _primary_reason(dimension_scores: dict[str, dict[str, Any]]) -> str:
    """Return the factual_correctness reasoning as the canonical one-line reason."""
    entry = dimension_scores.get("factual_correctness", {})
    reason = entry.get("reasoning", "").strip()
    return reason or "No reasoning provided."


def build_task_package(
    *,
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
) -> str:
    """Build the LAaV task description from rubric-equivalent inputs."""
    profile = user_profile.strip() or "(no user profile provided)"
    return (
        f"<USER_PROFILE>\n{profile}\n</USER_PROFILE>\n\n"
        f"<USER_QUERY>\n{query}\n</USER_QUERY>\n\n"
        f"<RETRIEVED_CONTEXT>\n{retrieved_context}\n</RETRIEVED_CONTEXT>\n\n"
        f"<REFERENCE_ANSWER>\n{reference_answer}\n</REFERENCE_ANSWER>"
    )


def build_criterion(dimension: str) -> dict[str, str]:
    """Map one rubric dimension to an LAaV criterion dict."""
    meta = _DIMENSIONS[dimension]
    level_lines = "\n".join(
        f"- {score:.2f} ({level}): {descriptor}"
        for score, level, descriptor in meta["levels"]
    )
    nullable = (
        " If the user profile contains no preference signals, score neutrally."
        if meta.get("nullable")
        else ""
    )
    description = (
        f"{meta['question']}\n\n"
        f"Scoring guidance: {meta['guidance']}{nullable}\n\n"
        f"Descriptor scale:\n{level_lines}"
    )
    return {
        "id": dimension,
        "name": meta["label"],
        "description": description,
    }


def profile_has_preference_signals(user_profile: str) -> bool:
    """Return True when the profile contains scorable preference signals."""
    if not user_profile.strip():
        return False
    lower = user_profile.lower()
    return any(marker in lower for marker in _PREFERENCE_SIGNAL_MARKERS)


def _analysis_excerpt(text: str, limit: int = 500) -> str:
    cleaned = re.sub(r"<score_[AB]>.*?</score_[AB]>", "", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned.strip())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _cache_path(cache_dir: Path | None, key: str) -> Path | None:
    if cache_dir is None:
        return None
    safe = re.sub(r"[^\w\-.]+", "_", key)
    return cache_dir / f"{safe}.json"


def _load_cache_entry(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _save_cache_entry(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2, ensure_ascii=False)


def _create_client(config: VerifierConfig) -> tuple[Any, str]:
    from llm_verifier.fine_grained_reward import create_openai_client, resolve_model

    base_url = config.judge_base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    client = create_openai_client(base_url=base_url)
    model = resolve_model(client, config.judge_model or "gemini-2.5-flash")
    return client, model


def score_one_dimension(
    dimension: str,
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
    candidate_answer: str,
    client: Any,
    model: str,
    *,
    n_evaluations: int = 1,
    cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> dict[str, Any]:
    """Score a single rubric dimension via LAaV pairwise comparison."""
    if (
        dimension == "preference_alignment"
        and _DIMENSIONS[dimension].get("nullable")
        and not profile_has_preference_signals(user_profile)
    ):
        return {
            "score": None,
            "reasoning": "No preference signals in user profile; dimension not applicable.",
        }

    if cache_key is not None:
        cache_file = _cache_path(cache_dir, cache_key)
        if cache_file is not None:
            cached = _load_cache_entry(cache_file)
            if cached is not None:
                return cached

    problem = build_task_package(
        user_profile=user_profile,
        query=query,
        retrieved_context=retrieved_context,
        reference_answer=reference_answer,
    )
    criterion = build_criterion(dimension)

    try:
        if n_evaluations == 1:
            from llm_verifier.fine_grained_reward import (
                build_prompt,
                call_verifier,
                extract_score,
            )

            prompt = build_prompt(
                problem,
                candidate_answer,
                reference_answer,
                criterion,
                GROUND_TRUTH_NOTE,
            )
            text, tokens, position_logprobs = call_verifier(client, prompt, model=model)
            score = extract_score(text, tokens, position_logprobs, "<score_A>")
            reasoning = _analysis_excerpt(text)
        else:
            import llm_verifier

            score, _score_b = llm_verifier.compare(
                problem,
                candidate_answer,
                reference_answer,
                criteria={criterion["name"]: criterion["description"]},
                ground_truth_note=GROUND_TRUTH_NOTE,
                n_evaluations=n_evaluations,
                model=model,
                client=client,
            )
            reasoning = f"LAaV compare() mean over {n_evaluations} evaluations."

        result = {
            "score": round(float(score), 4),
            "reasoning": reasoning or "No reasoning provided.",
        }
    except Exception as exc:
        result = {
            "score": None,
            "reasoning": "Verifier score failed.",
            "parse_error": str(exc),
        }

    if cache_key is not None:
        cache_file = _cache_path(cache_dir, cache_key)
        if cache_file is not None and "parse_error" not in result:
            _save_cache_entry(cache_file, result)

    return result


def score_all_dimensions(
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
    candidate_answer: str,
    client: Any,
    model: str,
    *,
    n_evaluations: int = 1,
    cache_dir: Path | None = None,
    cache_prefix: str = "",
    max_workers: int = 8,
) -> dict[str, dict[str, Any]]:
    """Score all rubric dimensions for one candidate answer."""
    results: dict[str, dict[str, Any]] = {}

    def _score(dimension: str) -> tuple[str, dict[str, Any]]:
        key = f"{cache_prefix}_{dimension}" if cache_prefix else dimension
        entry = score_one_dimension(
            dimension,
            user_profile,
            query,
            retrieved_context,
            reference_answer,
            candidate_answer,
            client,
            model,
            n_evaluations=n_evaluations,
            cache_dir=cache_dir,
            cache_key=key,
        )
        return dimension, entry

    if max_workers <= 1 or len(_DIMENSIONS) == 1:
        for dimension in _DIMENSIONS:
            dim, entry = _score(dimension)
            results[dim] = entry
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_score, dimension): dimension
            for dimension in _DIMENSIONS
        }
        for future in as_completed(futures):
            dimension, entry = future.result()
            results[dimension] = entry

    return results


def _judge_turn_absolute(
    reference: dict[str, Any],
    generated_answers: dict[str, list[str]],
    prompt_names: list[str],
    index: int,
    conversation_history: list[dict[str, Any]],
    system_prompts: dict[str, str],
    user_profile: str | None,
    client: Any,
    model: str,
    config: VerifierConfig,
) -> dict[str, Any]:
    history_turn = (
        conversation_history[index] if index < len(conversation_history) else {}
    )
    retrieved_context_str = format_retrieved_context(history_turn.get("contexts", []))
    turn_id = reference["turn_id"]
    cache_prefix_base = f"turn_{turn_id}"

    candidate_dim_scores: dict[str, dict[str, dict[str, Any]]] = {}
    composite_scores: dict[str, float] = {}

    for prompt_name in prompt_names:
        candidate = generated_answers[prompt_name][index]
        effective_profile = user_profile or system_prompts.get(prompt_name, "")
        dim_scores = score_all_dimensions(
            effective_profile,
            reference["query"],
            retrieved_context_str,
            reference["golden_answer"],
            candidate,
            client,
            model,
            n_evaluations=config.n_evaluations,
            cache_dir=config.cache_dir,
            cache_prefix=f"{cache_prefix_base}_{prompt_name}",
            max_workers=config.max_workers,
        )
        candidate_dim_scores[prompt_name] = dim_scores
        composite_scores[prompt_name] = compute_composite_score(dim_scores)

    score_items = [
        {
            "index": i,
            "score": composite_scores[name],
            "reason": _primary_reason(candidate_dim_scores[name]),
        }
        for i, name in enumerate(prompt_names)
    ]
    ranked_names = sorted(
        prompt_names,
        key=lambda n: composite_scores[n],
        reverse=True,
    )
    rankings = [
        {
            "name": name,
            "rank": rank,
            "score": composite_scores[name],
            "reason": _primary_reason(candidate_dim_scores[name]),
            "dimension_scores": candidate_dim_scores[name],
        }
        for rank, name in enumerate(ranked_names, start=1)
    ]
    parse_errors = {
        f"{pname}/{dim}": entry["parse_error"]
        for pname, dim_scores in candidate_dim_scores.items()
        for dim, entry in dim_scores.items()
        if entry.get("parse_error")
    }
    return {
        "turn_id": turn_id,
        "score_items": score_items,
        "rankings": rankings,
        "parse_error": "; ".join(parse_errors.values()) if parse_errors else None,
    }


def _judge_turn_rank(
    reference: dict[str, Any],
    generated_answers: dict[str, list[str]],
    prompt_names: list[str],
    index: int,
    conversation_history: list[dict[str, Any]],
    system_prompts: dict[str, str],
    user_profile: str | None,
    client: Any,
    model: str,
    config: VerifierConfig,
) -> dict[str, Any]:
    import llm_verifier

    history_turn = (
        conversation_history[index] if index < len(conversation_history) else {}
    )
    retrieved_context_str = format_retrieved_context(history_turn.get("contexts", []))
    effective_profile = user_profile or system_prompts.get(prompt_names[0], "")

    problem = build_task_package(
        user_profile=effective_profile,
        query=reference["query"],
        retrieved_context=retrieved_context_str,
        reference_answer=reference["golden_answer"],
    )
    candidates = [generated_answers[name][index] for name in prompt_names]

    turn_id = reference["turn_id"]
    cache_file = None
    if config.cache_dir is not None:
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = str(config.cache_dir / f"turn_{turn_id}_rank.json")

    result = llm_verifier.select(
        problem=problem,
        candidates=candidates,
        criteria=str(CRITERIA_FILE),
        ground_truth_note=GROUND_TRUTH_NOTE,
        n_evaluations=config.n_evaluations,
        pivots=config.pivots,
        seed=config.seed,
        max_workers=config.max_workers,
        model=model,
        cache=cache_file,
        client=client,
        progress=False,
    )

    ranking_by_index = {idx: rank for rank, idx in enumerate(result.ranking, start=1)}
    rankings = [
        {
            "name": prompt_names[idx],
            "rank": ranking_by_index[idx],
            "score": round(result.scores[idx], 4),
            "reason": (
                f"LAaV pivot tournament rank {ranking_by_index[idx]} "
                f"(score={result.scores[idx]:.4f})."
            ),
            "dimension_scores": None,
        }
        for idx in range(len(prompt_names))
    ]
    rankings.sort(key=lambda item: item["rank"])

    score_items = [
        {
            "index": idx,
            "score": round(result.scores[idx], 4),
            "reason": next(
                (item["reason"] for item in rankings if item["name"] == prompt_names[idx]),
                "",
            ),
        }
        for idx in range(len(prompt_names))
    ]

    return {
        "turn_id": turn_id,
        "score_items": score_items,
        "rankings": rankings,
        "parse_error": None,
    }


def verifier_judge_answers(
    reference_answers: list[dict[str, Any]],
    generated_answers: dict[str, list[str]],
    system_prompts: dict[str, str],
    conversation_history: list[dict[str, Any]],
    config: VerifierConfig,
    *,
    user_profile: str | None = None,
) -> list[dict[str, Any]]:
    """Score all candidate answers with LAaV and return per-turn rankings.

    Output schema matches ``rubric_judge_answers`` for ``attach_judge_rankings``.
  """
    try:
        client, model = _create_client(config)
    except ImportError as exc:
        raise ImportError(
            "llm-verifier is not installed. Run: uv pip install llm-verifier"
        ) from exc

    prompt_names = list(generated_answers)
    judge_fn = _judge_turn_rank if config.mode == "rank" else _judge_turn_absolute

    results: list[dict[str, Any]] = []
    for index, reference in enumerate(reference_answers):
        logger.info(
            "  Verifier judging turn %s (%s mode, model=%s)...",
            reference["turn_id"],
            config.mode,
            model,
        )
        results.append(
            judge_fn(
                reference,
                generated_answers,
                prompt_names,
                index,
                conversation_history,
                system_prompts,
                user_profile,
                client,
                model,
                config,
            )
        )

    return results
