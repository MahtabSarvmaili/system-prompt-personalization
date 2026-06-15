"""One-conversation end-to-end test for system_prompt_generator.py.

Loads a real FiQA conversation from the reference data, runs persona
extraction, generates all four personalized system prompt variants, and
prints them side-by-side for visual inspection.

Requires the vLLM server to be running:

    cd /home/mahtab/Projects/RAG
    PYTHONPATH=src:spikes:. python3 spikes/test_system_prompt_generator.py

Optional flags:
    --think          enable chain-of-thought for reasoning models
    --base-url URL   vLLM server base URL (default: http://0.0.0.0:8000)
    --model NAME     model name (default: Qwen/Qwen3.5-4B)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from freeform_persona_extractor import build_persona_from_history
from persona_extractor import Generator, build_profile_from_history
from system_prompt_generator import (
    freeform_personalized_history_system_prompt,
    freeform_personalized_system_prompt,
    personalized_history_system_prompt,
    personalized_system_prompt,
    static_system_prompt,
)

REFERENCE_JSONL = (
    Path(__file__).resolve().parents[1]
    / "data/raw/mtrag-human/generation_tasks/reference.jsonl"
)
DEFAULT_BASE_URL = "http://0.0.0.0:8000"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

SEP = "─" * 70


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable chain-of-thought for Qwen3/reasoning models.",
    )
    p.add_argument(
        "--conversation-index",
        type=int,
        default=0,
        help="Index of the FiQA conversation to use (0-based).",
    )
    return p.parse_args()


def build_generator(model: str, base_url: str, *, think: bool) -> Generator:
    from generation.vllm_generator import VllmGenerator
    return VllmGenerator(model, base_url=base_url, think=think)


def load_fiqa_conversations(path: Path) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            coll = str(record.get("Collection", record.get("collection", "")))
            if "fiqa" in coll.lower():
                grouped.setdefault(str(record["conversation_id"]), []).append(record)

    conversations = []
    for conv_id, records in sorted(grouped.items()):
        snapshot = max(records, key=lambda r: len(r.get("input", [])))
        turns = []
        for t in snapshot.get("input", []):
            turns.append({"speaker": t["speaker"], "text": t["text"]})
        for t in snapshot.get("targets", []):
            turns.append({"speaker": t["speaker"], "text": t["text"]})
        conversations.append({"conversation_id": conv_id, "turns": turns})
    return conversations


def to_history(conversation: dict) -> list[dict]:
    history = []
    query = ""
    for turn in conversation["turns"]:
        speaker = turn["speaker"].lower()
        text = turn["text"].strip()
        if speaker == "user":
            query = text
        elif speaker in {"agent", "assistant"} and query:
            history.append({"turn_id": str(len(history) + 1), "query": query, "response": text})
            query = ""
    return history


def section(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main() -> None:
    args = parse_args()
    print(f"\nLoading FiQA conversations from:\n  {REFERENCE_JSONL}")
    conversations = load_fiqa_conversations(REFERENCE_JSONL)
    print(f"Found {len(conversations)} FiQA conversations.")

    idx = args.conversation_index
    if idx >= len(conversations):
        print(f"Error: only {len(conversations)} conversations available.", file=sys.stderr)
        sys.exit(1)

    conversation = conversations[idx]
    history = to_history(conversation)

    section(f"CONVERSATION  (id={conversation['conversation_id']}, index={idx})")
    for turn in history:
        print(f"  [Q{turn['turn_id']}] {turn['query']}")
        print(f"       → {turn['response'][:120]}")

    if not history:
        print("No paired turns found — try a different --conversation-index.")
        sys.exit(1)

    print(f"\nBuilding generator: model={args.model}  think={args.think}  base_url={args.base_url}")
    generator = build_generator(args.model, args.base_url, think=args.think)

    # ── Structured persona ──────────────────────────────────────────────────
    section("STEP 1 — Extracting structured persona")
    structured_profile = build_profile_from_history(history, generator)
    structured_values = {
        name: field["value"]
        for name, field in structured_profile.to_dict().items()
        if name != "_meta" and field.get("value") not in (None, "", [])
    }
    print(json.dumps(structured_values, indent=2, ensure_ascii=False))

    # ── Free-form persona ───────────────────────────────────────────────────
    section("STEP 2 — Extracting free-form persona")
    freeform_profile = build_persona_from_history(history, generator)
    print(freeform_profile.markdown or "(empty)")

    # ── System prompts ──────────────────────────────────────────────────────
    section("STEP 3 — Static baseline (no persona)")
    print(static_system_prompt())

    section("STEP 4 — Structured persona → system prompt")
    sp_structured = personalized_system_prompt(structured_values, generator)
    print(sp_structured)

    section("STEP 5 — Structured persona + history → system prompt")
    sp_structured_hist = personalized_history_system_prompt(structured_values, history, generator)
    print(sp_structured_hist)

    section("STEP 6 — Free-form persona → system prompt")
    sp_freeform = freeform_personalized_system_prompt(freeform_profile.markdown, generator)
    print(sp_freeform)

    section("STEP 7 — Free-form persona + history → system prompt")
    sp_freeform_hist = freeform_personalized_history_system_prompt(
        freeform_profile.markdown, history, generator
    )
    print(sp_freeform_hist)

    # ── Quick sanity checks ─────────────────────────────────────────────────
    section("SANITY CHECKS")
    PASS = "\033[32mPASS\033[0m"
    FAIL = "\033[31mFAIL\033[0m"
    checks = [
        ("structured persona has at least 1 field", bool(structured_values)),
        ("structured system prompt is not static", sp_structured != static_system_prompt()),
        ("structured system prompt > 80 chars", len(sp_structured) > 80),
        ("structured+history prompt is not static", sp_structured_hist != static_system_prompt()),
        ("freeform persona is not empty", not freeform_profile.is_empty()),
        ("freeform system prompt is not static", sp_freeform != static_system_prompt()),
        ("freeform system prompt > 80 chars", len(sp_freeform) > 80),
        ("freeform+history prompt is not static", sp_freeform_hist != static_system_prompt()),
    ]
    all_passed = True
    for label, ok in checks:
        print(f"  {PASS if ok else FAIL}  {label}")
        if not ok:
            all_passed = False

    print()
    if all_passed:
        print("\033[32m✓ All checks passed.\033[0m\n")
    else:
        print("\033[31m✗ Some checks failed — inspect output above.\033[0m\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

