"""Pairwise LLM judge that compares two candidate answers and determines which is better.

Each pair comparison issues one or two LLM calls depending on whether position-swapping
is enabled (default: enabled). With swap=True, each pair is evaluated in both orderings
(A vs B, then B vs A). If both orderings agree on the same winner, that method wins; if
they disagree, the outcome is a tie. This fully controls for positional bias at the cost
of doubling the per-pair call count.

Pairwise outcomes are aggregated across all turns into a wins matrix where a decisive win
contributes 1.0 and a tie contributes 0.5 to each participant. The wins matrix is then
fitted with a Bradley–Terry model (via scipy.optimize) to produce a final ranking with
continuous strength parameters.

Call budget with swap=True for k=10 methods per turn:
  C(10, 2) pairs × 2 orderings = 90 LLM calls per turn
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any, Protocol

try:
    from spikes.rubric_judge import format_retrieved_context
except ModuleNotFoundError:
    from rubric_judge import format_retrieved_context  # type: ignore


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_PAIRWISE_SYSTEM_PROMPT = (
    "You are an expert RAG system evaluator. Compare two candidate answers and decide "
    "which better serves the specific user described in the user profile. Be rigorous, "
    "calibrated, and grounded in evidence from the inputs. "
    "Output only valid JSON — no markdown fences, no extra text."
)

_PAIRWISE_USER_PROMPT = """\
<USER_PROFILE>
{user_profile}
</USER_PROFILE>

<USER_QUERY>
{query}
</USER_QUERY>

<RETRIEVED_CONTEXT>
{retrieved_context}
</RETRIEVED_CONTEXT>

<REFERENCE_ANSWER>
{reference_answer}
</REFERENCE_ANSWER>

<RESPONSE_A>
{response_a}
</RESPONSE_A>

<RESPONSE_B>
{response_b}
</RESPONSE_B>

## Task

Decide which response better serves this specific user. Consider:
1. **Factual accuracy** — claims are correct and grounded in the retrieved context, not hallucinated.
2. **Completeness** — all relevant aspects of the query are addressed relative to the reference answer.
3. **Expertise calibration** — vocabulary, depth, and tone match the user's stated expertise level.
4. **Personalization** — the response is tailored to this user's role, goals, and preferences.
5. **Actionability** — the user can act on or use the response to advance their stated goal.
6. **Epistemic honesty** — uncertainty is appropriately signalled; overconfident or unsafe claims are absent.

If both responses are equally informative, prefer the more concise one.
The labels "A" and "B" carry no quality signal — evaluate content only.

Output ONLY the following JSON (no markdown fences, no extra text):
{{"winner": "A" | "B" | "tie", "margin": "clear" | "slight", "reasoning": "<2-4 sentences citing specific evidence>"}}\
"""


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------


def _parse_pairwise_json(raw: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from a raw LLM response."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        obj = re.search(r"\{[\s\S]*\}", text)
        if obj is None:
            raise
        parsed = json.loads(obj.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Response is not a JSON object.")
    return parsed


# ---------------------------------------------------------------------------
# Single ordered comparison
# ---------------------------------------------------------------------------


def compare_one_pair(
    response_a: str,
    response_b: str,
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
    generator: Generator,
) -> dict[str, Any]:
    """Issue one LLM call comparing response_a (as "A") against response_b (as "B").

    Returns a dict with keys:
      - ``winner``: "A", "B", or "tie".
      - ``margin``: "clear" or "slight".
      - ``reasoning``: the model's explanation string.
      - ``parse_error``: error string if parsing failed, else absent.
      - ``raw_response``: raw LLM output, only present when ``parse_error`` is set.
    """
    prompt = _PAIRWISE_USER_PROMPT.format(
        user_profile=user_profile or "(no user profile provided)",
        query=query,
        retrieved_context=retrieved_context,
        reference_answer=reference_answer,
        response_a=response_a,
        response_b=response_b,
    )
    raw = generator.generate(prompt, system_prompt=_PAIRWISE_SYSTEM_PROMPT).strip()
    try:
        parsed = _parse_pairwise_json(raw)
        winner_raw = str(parsed.get("winner", "")).strip().upper()
        winner = winner_raw if winner_raw in ("A", "B") else "tie"
        margin_raw = str(parsed.get("margin", "")).strip().lower()
        margin = margin_raw if margin_raw in ("clear", "slight") else "slight"
        reasoning = str(parsed.get("reasoning", "")).strip() or "No reasoning provided."
        return {"winner": winner, "margin": margin, "reasoning": reasoning}
    except Exception as exc:
        return {
            "winner": "tie",
            "margin": "slight",
            "reasoning": "Parse failed.",
            "parse_error": str(exc),
            "raw_response": raw,
        }


# ---------------------------------------------------------------------------
# Position-swapped comparison
# ---------------------------------------------------------------------------


def compare_pair_with_swap(
    name_a: str,
    name_b: str,
    response_a: str,
    response_b: str,
    user_profile: str,
    query: str,
    retrieved_context: str,
    reference_answer: str,
    generator: Generator,
    *,
    swap: bool = True,
) -> dict[str, Any]:
    """Compare two named responses, optionally with position-swapping.

    With ``swap=True`` (default), the pair is evaluated in both orderings:
      - AB call: response_a as "Response A", response_b as "Response B".
      - BA call: response_b as "Response A", response_a as "Response B".

    If both orderings agree on the same winner, that method is declared the winner
    with the stricter of the two margins. If the orderings disagree, the result is
    a tie regardless of individual margins.

    Returns a dict with keys:
      - ``name_a``, ``name_b``: the method names being compared.
      - ``winner``: winning method name, or "tie".
      - ``margin``: "clear" or "slight".
      - ``ab_call``: result dict from the AB ordering.
      - ``ba_call``: result dict from the BA ordering (only when swap=True).
      - ``position_consistent``: True if both orderings agreed (only when swap=True).
    """
    ab = compare_one_pair(
        response_a, response_b, user_profile, query,
        retrieved_context, reference_answer, generator,
    )

    if not swap:
        if ab["winner"] == "A":
            winner: str = name_a
        elif ab["winner"] == "B":
            winner = name_b
        else:
            winner = "tie"
        return {
            "name_a": name_a,
            "name_b": name_b,
            "winner": winner,
            "margin": ab["margin"],
            "ab_call": ab,
        }

    ba = compare_one_pair(
        response_b, response_a, user_profile, query,
        retrieved_context, reference_answer, generator,
    )

    # In the BA call, "A" refers to response_b and "B" refers to response_a.
    ab_winner = name_a if ab["winner"] == "A" else (name_b if ab["winner"] == "B" else "tie")
    ba_winner = name_b if ba["winner"] == "A" else (name_a if ba["winner"] == "B" else "tie")

    position_consistent = ab_winner == ba_winner
    if position_consistent and ab_winner != "tie":
        winner = ab_winner
        margin = "clear" if ab["margin"] == "clear" or ba["margin"] == "clear" else "slight"
    else:
        winner = "tie"
        margin = "slight"

    return {
        "name_a": name_a,
        "name_b": name_b,
        "winner": winner,
        "margin": margin,
        "position_consistent": position_consistent,
        "ab_call": ab,
        "ba_call": ba,
    }


# ---------------------------------------------------------------------------
# Bradley–Terry model fitting
# ---------------------------------------------------------------------------


def fit_bradley_terry(
    wins_matrix: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Fit a Bradley–Terry model to the wins matrix using scipy.optimize.

    Each entry wins_matrix[i][j] encodes the fractional wins of method i over
    method j: a decisive win contributes 1.0 and a tie contributes 0.5 to each
    participant. Parameters β are estimated by maximising the log-likelihood

        L(β) = Σ_{i≠j} w[i,j] · log( exp(β_i) / (exp(β_i) + exp(β_j)) )

    under the identifiability constraint Σ β_i = 0. Optimisation uses L-BFGS-B
    via SLSQP with an analytic gradient for efficiency.

    Falls back to a normalised win-rate ranking if scipy is unavailable or the
    optimiser fails, setting ``converged=False`` and including ``fit_error``.

    Returns a dict with keys:
      - ``strengths``: mapping from method name to β (higher = stronger).
      - ``converged``: whether the optimiser declared success.
      - ``log_likelihood``: value at the optimum (None on fallback).
      - ``fit_error``: error message (only present on fallback).
    """
    import numpy as np

    names = list(wins_matrix.keys())
    k = len(names)
    if k < 2:
        return {
            "strengths": {names[0]: 0.0} if names else {},
            "converged": True,
            "log_likelihood": 0.0,
        }

    name_to_idx = {n: i for i, n in enumerate(names)}
    w = np.zeros((k, k))
    for i_name, opponents in wins_matrix.items():
        i = name_to_idx[i_name]
        for j_name, count in opponents.items():
            w[i, name_to_idx[j_name]] = float(count)

    def neg_log_likelihood(beta: np.ndarray) -> float:
        ll = 0.0
        for i in range(k):
            for j in range(k):
                if i != j and w[i, j] > 0.0:
                    ll += w[i, j] * (beta[i] - np.logaddexp(beta[i], beta[j]))
        return -ll

    def neg_log_likelihood_grad(beta: np.ndarray) -> np.ndarray:
        grad = np.zeros(k)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                w_ij, w_ji = w[i, j], w[j, i]
                if w_ij + w_ji > 0.0:
                    p_ij = 1.0 / (1.0 + np.exp(np.clip(beta[j] - beta[i], -500, 500)))
                    grad[i] += w_ij - (w_ij + w_ji) * p_ij
        return -grad

    try:
        from scipy.optimize import minimize as sp_minimize

        constraints = [
            {
                "type": "eq",
                "fun": lambda b: float(np.sum(b)),
                "jac": lambda b: np.ones(k),
            }
        ]
        result = sp_minimize(
            neg_log_likelihood,
            np.zeros(k),
            jac=neg_log_likelihood_grad,
            method="SLSQP",
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        return {
            "strengths": {names[i]: float(result.x[i]) for i in range(k)},
            "converged": bool(result.success),
            "log_likelihood": float(-result.fun),
        }
    except Exception as exc:
        total_wins = {n: sum(wins_matrix[n].values()) for n in names}
        total_comp = {
            n: total_wins[n] + sum(wins_matrix[o].get(n, 0.0) for o in names if o != n)
            for n in names
        }
        return {
            "strengths": {
                n: total_wins[n] / total_comp[n] if total_comp[n] > 0 else 0.0
                for n in names
            },
            "converged": False,
            "log_likelihood": None,
            "fit_error": str(exc),
        }


# ---------------------------------------------------------------------------
# Pairwise summary
# ---------------------------------------------------------------------------


def build_pairwise_summary(pairwise_data: dict[str, Any]) -> dict[str, Any]:
    """Aggregate raw pairwise data into the ``evaluation.pairwise`` output block.

    Computes per-method win statistics and fits a Bradley–Terry model to rank
    all methods by estimated strength.

    Returns a dict with keys:
      - ``ranking``: list sorted by BT strength, each entry with ``rank``,
        ``name``, ``bt_strength``, ``win_rate``, ``fractional_wins``, and
        ``fractional_losses``.  Fractional values account for ties at 0.5 each.
      - ``wins_matrix``: the raw fractional-wins matrix (pass-through).
      - ``bt_fit_quality``: dict with ``converged``, ``log_likelihood``, and
        optionally ``fit_error`` when the BT fit fell back to win rates.
    """
    wins_matrix: dict[str, dict[str, float]] = pairwise_data["wins_matrix"]
    names = list(wins_matrix.keys())

    method_stats: dict[str, dict[str, float]] = {}
    for name in names:
        frac_wins = sum(wins_matrix[name].values())
        frac_losses = sum(wins_matrix[other].get(name, 0.0) for other in names if other != name)
        total = frac_wins + frac_losses
        method_stats[name] = {
            "fractional_wins": round(frac_wins, 2),
            "fractional_losses": round(frac_losses, 2),
            "win_rate": round(frac_wins / total, 4) if total > 0 else 0.0,
        }

    bt = fit_bradley_terry(wins_matrix)
    ranked_names = sorted(names, key=lambda n: bt["strengths"].get(n, 0.0), reverse=True)

    ranking = [
        {
            "rank": rank,
            "name": name,
            "bt_strength": round(bt["strengths"].get(name, 0.0), 4),
            "win_rate": method_stats[name]["win_rate"],
            "fractional_wins": method_stats[name]["fractional_wins"],
            "fractional_losses": method_stats[name]["fractional_losses"],
        }
        for rank, name in enumerate(ranked_names, start=1)
    ]

    bt_fit_quality: dict[str, Any] = {
        "converged": bt["converged"],
        "log_likelihood": bt.get("log_likelihood"),
    }
    if "fit_error" in bt:
        bt_fit_quality["fit_error"] = bt["fit_error"]

    return {
        "ranking": ranking,
        "wins_matrix": wins_matrix,
        "bt_fit_quality": bt_fit_quality,
    }


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def pairwise_judge_answers(
    reference_answers: list[dict[str, Any]],
    generated_answers: dict[str, list[str]],
    conversation_history: list[dict[str, Any]],
    generator: Generator,
    *,
    user_profile: str | None = None,
    swap: bool = True,
) -> dict[str, Any]:
    """Run pairwise comparisons for all method pairs across all turns.

    Issues one LLM call per pair per turn when ``swap=False``, or two calls per
    pair per turn when ``swap=True`` (default). With k=10 methods this is 45 or
    90 calls per turn respectively.

    Args:
        reference_answers: One entry per turn with ``turn_id``, ``query``, and
            ``golden_answer``.
        generated_answers: Maps prompt name to a list of generated answers
            (one per turn, in the same order as ``reference_answers``).
        conversation_history: One entry per turn containing the ``contexts``
            list (retrieved chunks) used during generation.
        generator: LLM wrapper used for all judge calls.
        user_profile: Ground-truth persona description. When provided, the same
            profile is used for every pair in the turn. When absent, no user
            profile is supplied to the judge.
        swap: Whether to run each pair in both orderings to control for
            positional bias (default True).

    Returns:
        A dict with:
          - ``wins_matrix``: nested dict mapping method name → opponent name →
            fractional wins (decisive win = 1.0, tie = 0.5 each), aggregated
            across all turns.
          - ``turn_details``: list of per-turn dicts, each with ``turn_id``
            and ``pair_results`` (one entry per pair with full call data).
    """
    prompt_names = list(generated_answers)
    pairs: list[tuple[str, str]] = list(itertools.combinations(prompt_names, 2))

    wins_matrix: dict[str, dict[str, float]] = {
        name: {other: 0.0 for other in prompt_names if other != name}
        for name in prompt_names
    }
    turn_details: list[dict[str, Any]] = []

    for index, reference in enumerate(reference_answers):
        history_turn = (
            conversation_history[index] if index < len(conversation_history) else {}
        )
        retrieved_context_str = format_retrieved_context(history_turn.get("contexts", []))

        pair_results: list[dict[str, Any]] = []
        for name_a, name_b in pairs:
            result = compare_pair_with_swap(
                name_a=name_a,
                name_b=name_b,
                response_a=generated_answers[name_a][index],
                response_b=generated_answers[name_b][index],
                user_profile=user_profile or "",
                query=reference["query"],
                retrieved_context=retrieved_context_str,
                reference_answer=reference["golden_answer"],
                generator=generator,
                swap=swap,
            )

            winner = result["winner"]
            if winner == name_a:
                wins_matrix[name_a][name_b] += 1.0
            elif winner == name_b:
                wins_matrix[name_b][name_a] += 1.0
            else:
                wins_matrix[name_a][name_b] += 0.5
                wins_matrix[name_b][name_a] += 0.5

            pair_results.append(result)

        turn_details.append({"turn_id": reference["turn_id"], "pair_results": pair_results})

    return {"wins_matrix": wins_matrix, "turn_details": turn_details}
