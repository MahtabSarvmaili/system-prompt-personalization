"""Compare brief vs verbose fixed system prompts on HotpotQA gold-context questions.

Fetches 10 items from HotpotQA, generates answers under two system prompts (brief
and verbose), scores both with an LLM judge, and prints/writes an aggregate summary.

Examples:

    PYTHONPATH=src:. python spikes/experiment_system_prompt_hotpotqa.py

    PYTHONPATH=src:. python spikes/experiment_system_prompt_hotpotqa.py --seed 0 --num-items 5

    PYTHONPATH=src:. python spikes/experiment_system_prompt_hotpotqa.py \\
        --model Qwen/Qwen3.5-4B --think
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_src_path = str(Path(__file__).resolve().parents[1] / "src")
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from langchain_core.documents import Document

try:
    from spikes.answer_similarity import (
        _add_judge_reasons,
        _format_indexed_candidate_answers,
        _parse_judge_scores,
        _rank_candidates_from_scores,
    )
    from spikes.system_prompt_generator import static_system_prompt
except ModuleNotFoundError:
    from answer_similarity import (  # type: ignore
        _add_judge_reasons,
        _format_indexed_candidate_answers,
        _parse_judge_scores,
        _rank_candidates_from_scores,
    )
    from system_prompt_generator import static_system_prompt  # type: ignore

# ---------------------------------------------------------------------------
# System prompts — the only variable between the two conditions.
# ---------------------------------------------------------------------------

BRIEF_SYSTEM_PROMPT = static_system_prompt()

VERBOSE_SYSTEM_PROMPT = """\
You are a precise and formal research assistant. When answering questions, follow
these rules strictly:

1. Base every claim exclusively on the provided context passages. Do not draw on
   outside knowledge under any circumstances.
2. Keep responses concise: one to three sentences unless the question requires more.
3. Use a formal, neutral tone. Avoid colloquialisms, hedging filler ("I think",
   "it seems"), and conversational phrasing.
4. If the answer can be stated as a single entity, date, or short phrase, prefer
   that form over a longer explanation.
5. If the context does not contain enough information to answer, state explicitly:
   "The provided context does not contain sufficient information to answer this question."
6. Do not repeat the question or restate the context before giving the answer.
"""

PROMPT_NAMES = ["brief", "verbose"]

# ---------------------------------------------------------------------------
# LLM-as-a-judge prompts (domain-neutral — no finance references).
# ---------------------------------------------------------------------------

_JUDGE_SCORE_PROMPT = """\
You are an impartial evaluator scoring candidate answers to a factual question.

## Question
{question}

## Golden Answer
{golden_answer}

## Candidate Answers
{candidate_answers}

## Task
For each candidate index, assign a real-valued score between 0 and 1 indicating how
well the candidate answers the question using the golden answer as the factual reference.

Evaluation criteria (in order):
1. Factual agreement with the golden answer.
2. Completeness: includes the important information needed to answer the question.
3. Directness: answers the user's question without irrelevant or evasive content.
4. Clarity: is understandable and appropriately specific.

Rules:
- Return ONLY a JSON object.
- Output JSON schema exactly:
{{
  "scores": [
    {{"index": 0, "score": 0.85}},
    {{"index": 1, "score": 0.30}}
  ]
}}
- The scores array must contain exactly {candidate_count} entries.
- Each entry's `index` must be an integer from 0 to candidate_count - 1 and appear exactly once.
- Do not include any keys other than `index` and `score`.
- Do not use markdown fences.
- Do not use smart quotes or any extra formatting.
"""

_JUDGE_REPAIR_PROMPT = """\
You are fixing a malformed JSON response from an answer-scoring evaluator.

## Question
{question}

## Golden Answer
{golden_answer}

## Candidate Answers
{candidate_answers}

## Parse Error
{parse_error}

## Malformed Response
{raw_response}

## Task
Repair the malformed response so it is valid JSON that matches this exact schema:
{{
  "scores": [
    {{"index": 0, "score": 0.85}},
    {{"index": 1, "score": 0.30}}
  ]
}}

Rules:
- The scores array must contain exactly {candidate_count} entries.
- Each entry's `index` must be an integer from 0 to candidate_count - 1 and appear exactly once.
- Do not include any keys other than `index` and `score`.
- Return ONLY the repaired JSON object, with no preamble, markdown fences, or commentary.
"""

# ---------------------------------------------------------------------------
# Defaults / constants.
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_SPLIT = "train"
DEFAULT_CONFIG = "distractor"
DEFAULT_NUM_ITEMS = 100
DEFAULT_SEED = 42
TIE_THRESHOLD = 0.01
RESULTS_DIR = Path("spikes/results")

# ---------------------------------------------------------------------------
# Data loading.
# ---------------------------------------------------------------------------


def load_hotpotqa_items(
    *,
    split: str,
    config: str,
    num_items: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Stream a HotpotQA split and randomly sample num_items rows."""
    from data.hotpotqa_loader import HotpotQALoader

    loader = HotpotQALoader(name="hotpotqa/hotpot_qa", config=config, split=split)
    dataset = loader.load()

    total = len(dataset)
    rng = random.Random(seed)
    indices = rng.sample(range(total), min(num_items, total))

    items = []
    for idx in sorted(indices):
        item = loader.get_item(dataset, idx)
        items.append({
            "id": item.id,
            "question": item.question,
            "gold_answer": item.answer,
            "gold_titles": item.gold_titles,
            "raw": item.raw,
        })
    return items


def gold_context_docs(item: dict[str, Any]) -> list[Document]:
    """Return Document objects for supporting-fact passages only.

    HotpotQA rows contain up to 10 distractor passages. We keep only the ones
    whose title appears in supporting_facts["title"], preserving the order they
    appear in context while deduplicating by title.
    """
    raw = item["raw"]
    support_titles: set[str] = set(raw.get("supporting_facts", {}).get("title", []))
    context = raw.get("context", {})
    titles: list[str] = context.get("title", [])
    all_sentences: list[list[str]] = context.get("sentences", [])

    seen: set[str] = set()
    docs: list[Document] = []
    for title, sentences in zip(titles, all_sentences):
        if title not in support_titles or title in seen:
            continue
        seen.add(title)
        text_lines = [s for s in sentences if isinstance(s, str) and s.strip()]
        page_content = f"Title: {title}\n" + "\n".join(text_lines)
        docs.append(Document(page_content=page_content, metadata={"title": title}))
    return docs


def context_titles(item: dict[str, Any]) -> list[str]:
    """Return the gold supporting-fact titles for this item."""
    return list(dict.fromkeys(
        item["raw"].get("supporting_facts", {}).get("title", [])
    ))


# ---------------------------------------------------------------------------
# Prompt construction.
# ---------------------------------------------------------------------------


def build_experiment_prompt(question: str, docs: list[Document]) -> str:
    """Build the shared user prompt with a strong grounding instruction."""
    from generation.prompt_builder import build_base_prompt

    grounding_header = (
        "Answer using ONLY the provided context. "
        "Do not use outside knowledge. "
        "If the context is insufficient, say so.\n\n"
    )
    return grounding_header + build_base_prompt(question, docs)


# ---------------------------------------------------------------------------
# Answer generation.
# ---------------------------------------------------------------------------


def generate_answers(
    items: list[dict[str, Any]],
    system_prompts: dict[str, str],
    generator: Any,
) -> list[dict[str, Any]]:
    """For each item, generate one answer per system prompt."""
    results = []
    for i, item in enumerate(items, start=1):
        docs = gold_context_docs(item)
        user_prompt = build_experiment_prompt(item["question"], docs)
        answers: dict[str, str] = {}
        for prompt_name, system_prompt in system_prompts.items():
            print(f"  [{i}/{len(items)}] {prompt_name}: generating answer...", flush=True)
            answers[prompt_name] = generator.generate(
                user_prompt, system_prompt=system_prompt
            ).strip()
        results.append({
            **item,
            "context_titles": context_titles(item),
            "user_prompt": user_prompt,
            "answers": answers,
        })
    return results


# ---------------------------------------------------------------------------
# LLM judge.
# ---------------------------------------------------------------------------


def judge_two_candidates(
    question: str,
    golden_answer: str,
    candidates: list[str],
    generator: Any,
) -> dict[str, Any]:
    """Score two candidate answers and return ranked results with reasons."""
    candidate_block = _format_indexed_candidate_answers(candidates)
    prompt = _JUDGE_SCORE_PROMPT.format(
        question=question,
        golden_answer=golden_answer,
        candidate_answers=candidate_block,
        candidate_count=len(candidates),
    )
    raw_response = generator.generate(prompt).strip()
    parsed = _parse_judge_scores(
        raw_response,
        candidate_count=len(candidates),
        generator=generator,
        question=question,
        golden_answer=golden_answer,
        candidate_answers=candidate_block,
    )
    score_items, reason_metadata = _add_judge_reasons(
        parsed["scores"],
        candidates,
        generator,
        question=question,
        golden_answer=golden_answer,
    )
    rankings = _rank_candidates_from_scores(PROMPT_NAMES, score_items)
    return {
        "raw_response": raw_response,
        "score_items": score_items,
        "rankings": rankings,
        **reason_metadata,
        **({"parse_error": parsed["parse_error"]} if parsed.get("parse_error") else {}),
    }


def score_by_name(judge_result: dict[str, Any]) -> dict[str, float]:
    """Return {prompt_name: score} from a judge result."""
    return {r["name"]: r["score"] for r in judge_result["rankings"]}


# ---------------------------------------------------------------------------
# Scoring and aggregation.
# ---------------------------------------------------------------------------


def determine_winner(
    scores: dict[str, float],
    *,
    threshold: float = TIE_THRESHOLD,
) -> str:
    brief = scores.get("brief", 0.0)
    verbose = scores.get("verbose", 0.0)
    diff = brief - verbose
    if abs(diff) < threshold:
        return "tie"
    return "brief" if diff > 0 else "verbose"


def run_judge_pass(
    item_results: list[dict[str, Any]],
    generator: Any,
) -> list[dict[str, Any]]:
    """Attach judge scores and winner to each item result in place."""
    for i, item in enumerate(item_results, start=1):
        print(f"  [{i}/{len(item_results)}] judging...", flush=True)
        candidates = [item["answers"]["brief"], item["answers"]["verbose"]]
        judge = judge_two_candidates(
            item["question"],
            item["gold_answer"],
            candidates,
            generator,
        )
        item["judge"] = judge
        item["scores"] = score_by_name(judge)
        item["winner"] = determine_winner(item["scores"])
    return item_results


def aggregate_results(item_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute win counts and average judge scores across all items."""
    brief_wins = sum(1 for r in item_results if r["winner"] == "brief")
    verbose_wins = sum(1 for r in item_results if r["winner"] == "verbose")
    ties = sum(1 for r in item_results if r["winner"] == "tie")

    scores_brief = [r["scores"].get("brief", 0.0) for r in item_results]
    scores_verbose = [r["scores"].get("verbose", 0.0) for r in item_results]
    n = len(item_results)

    return {
        "num_items": n,
        "brief_wins": brief_wins,
        "verbose_wins": verbose_wins,
        "ties": ties,
        "brief_win_rate": brief_wins / n if n else 0.0,
        "verbose_win_rate": verbose_wins / n if n else 0.0,
        "brief_avg_score": sum(scores_brief) / n if n else 0.0,
        "verbose_avg_score": sum(scores_verbose) / n if n else 0.0,
    }


# ---------------------------------------------------------------------------
# Output.
# ---------------------------------------------------------------------------


def print_summary(summary: dict[str, Any], item_results: list[dict[str, Any]]) -> None:
    """Print the aggregate summary and a per-item score table to stdout."""
    n = summary["num_items"]
    print()
    print("=" * 60)
    print("  SYSTEM PROMPT EXPERIMENT — HotpotQA")
    print("=" * 60)
    print(f"  Items evaluated : {n}")
    print(f"  Brief    wins   : {summary['brief_wins']}  "
          f"(win rate {summary['brief_win_rate']:.0%})")
    print(f"  Verbose  wins   : {summary['verbose_wins']}  "
          f"(win rate {summary['verbose_win_rate']:.0%})")
    print(f"  Ties            : {summary['ties']}")
    print(f"  Avg score brief : {summary['brief_avg_score']:.3f}")
    print(f"  Avg score verbose: {summary['verbose_avg_score']:.3f}")
    print()
    print(f"  {'#':<3}  {'B':>5}  {'V':>5}  {'Winner':<8}  Question (truncated)")
    print("  " + "-" * 56)
    for i, item in enumerate(item_results, start=1):
        b = item["scores"].get("brief", 0.0)
        v = item["scores"].get("verbose", 0.0)
        w = item["winner"]
        q = item["question"][:45].rstrip() + ("…" if len(item["question"]) > 45 else "")
        print(f"  {i:<3}  {b:>5.3f}  {v:>5.3f}  {w:<8}  {q}")
    print("=" * 60)
    print()


def build_output(
    config: dict[str, Any],
    summary: dict[str, Any],
    item_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the JSON-serializable output record."""
    items_out = []
    for item in item_results:
        judge = item.get("judge", {})
        reasons_by_name: dict[str, str] = {}
        for ranking in judge.get("rankings", []):
            reasons_by_name[ranking["name"]] = ranking.get("reason", "")

        items_out.append({
            "id": item["id"],
            "question": item["question"],
            "gold_answer": item["gold_answer"],
            "context_titles": item["context_titles"],
            "answers": item["answers"],
            "scores": item["scores"],
            "winner": item["winner"],
            "judge_reasons": reasons_by_name,
            **({"judge_parse_error": judge["parse_error"]}
               if judge.get("parse_error") else {}),
        })
    return {
        "config": config,
        "summary": summary,
        "items": items_out,
    }


def write_results(output: dict[str, Any], output_dir: Path) -> Path:
    """Write results to a timestamped file and a stable latest file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    timestamped = output_dir / f"system_prompt_hotpotqa_{timestamp}.json"
    latest = output_dir / "system_prompt_hotpotqa_latest.json"
    for path in (timestamped, latest):
        with path.open("w", encoding="utf-8") as fh:
            json.dump(output, fh, indent=2, ensure_ascii=False)
    print(f"Results written to {timestamped}")
    return timestamped


# ---------------------------------------------------------------------------
# Generator factory (mirrors step1_prepare_conversations_and_personas.py).
# ---------------------------------------------------------------------------


def build_generator(model: str, base_url: str, *, think: bool = False) -> Any:
    """Create a vLLM generator. Thinking output is stripped automatically."""
    from generation.vllm_generator import VllmGenerator
    return VllmGenerator(model, base_url=base_url, think=think)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare brief vs verbose system prompts on HotpotQA "
            "using gold supporting-fact context and LLM-as-a-judge scoring."
        )
    )
    parser.add_argument(
        "--num-items",
        type=int,
        default=DEFAULT_NUM_ITEMS,
        help=f"Number of HotpotQA items to evaluate (default: {DEFAULT_NUM_ITEMS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for item selection (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help=f"HuggingFace datasets split, e.g. 'train' or 'validation' (default: {DEFAULT_SPLIT}).",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"HotpotQA config, 'distractor' or 'fullwiki' (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"vLLM model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"vLLM server root URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable chain-of-thought for reasoning models (Qwen3, DeepSeek-R1, etc.).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory to write results JSON (default: {RESULTS_DIR}).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    system_prompts = {
        "brief": BRIEF_SYSTEM_PROMPT,
        "verbose": VERBOSE_SYSTEM_PROMPT,
    }
    config: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "think": args.think,
        "split": args.split,
        "config": args.config,
        "num_items": args.num_items,
        "seed": args.seed,
        "system_prompts": {name: sp for name, sp in system_prompts.items()},
    }

    generator = build_generator(args.model, args.base_url, think=args.think)

    print(f"Loading {args.num_items} items from HotpotQA ({args.config}/{args.split}, seed={args.seed})...")
    items = load_hotpotqa_items(
        split=args.split,
        config=args.config,
        num_items=args.num_items,
        seed=args.seed,
    )
    print(f"Loaded {len(items)} items.")

    print("\nGenerating answers...")
    item_results = generate_answers(items, system_prompts, generator)

    print("\nRunning LLM judge...")
    item_results = run_judge_pass(item_results, generator)

    summary = aggregate_results(item_results)
    print_summary(summary, item_results)

    output = build_output(config, summary, item_results)
    write_results(output, args.output_dir)


if __name__ == "__main__":
    main()
