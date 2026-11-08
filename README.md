# Personalized system prompts for biomedical RAG

This repository compares ways of personalizing a RAG system prompt on multi-turn biomedical conversations. A dataset builder writes the conversations. An evaluation script answers each turn under a static prompt and eight personalized prompts, then scores those answers with a rubric judge. Two report scripts turn those scores into HTML, figures, and tables. A smaller follow-up script asks whether the same personalization works better in the system prompt or in the user message.

Requires **Python 3.14+** and a vLLM server that exposes the OpenAI-compatible chat API. Generation and judging are separate steps, so only one model server needs to be running at a time.

## Layout

- `scripts/build_dataset.py` — sample BioASQ or MASH-QA, attach a medical persona, and write multi-turn conversations
- `scripts/biomedical_persona_eval.py` — generate answers for each system-prompt method, then score them
- `scripts/biomedical_persona_eval_analysis.py` — exploratory HTML report, plus the paper report
- `scripts/biomedical_persona_eval_paper.py` — paper figures, tables, and `paper.html` (imported by the analysis script)
- `scripts/biomedical_user_placement_eval.py` — system-prompt versus user-message personalization
- `src/biomedical/` — dataset loading, conversation generation, persona sampling, and PubMed abstract fetch
- `src/prompting/` — persona extractors, system-prompt writers, rubric judge, and answer records
- `src/generation/` — vLLM client and the RAG user-prompt builder
- `data/biomedical/BioASQ/` — BioASQ Task B golden files
- `data/biomedical/MASH-QA/` — MASH-QA WebMD file
- `data/biomedical/biomedical-reference.jsonl` — generated conversations (gitignored)
- `results/` — generation caches, rubric scores, and reports (gitignored)

## Setup

```bash
uv sync
```

Start a vLLM server for the model you want to call. The scripts default to `http://0.0.0.0:8080`.

Building BioASQ conversations fetches PubMed abstracts from NCBI E-utilities. Set `NCBI_EMAIL` and, if you have one, `NCBI_API_KEY`. MASH-QA conversations use the local article text and do not call NCBI.

## Build the conversations

`scripts/build_dataset.py` samples source records, assigns a random medical persona, and writes a multi-turn conversation for each one. BioASQ follow-ups are grounded in PubMed abstracts. MASH-QA follow-ups are grounded in the WebMD article. Progress is checkpointed beside the output file and a rerun with the same configuration resumes.

```bash
uv run python scripts/build_dataset.py \
    --num-conversations 15 \
    --seed 42 \
    --output data/biomedical/biomedical-reference.jsonl \
    --model NousResearch/Hermes-4-14B \
    --base-url http://0.0.0.0:8080
```

Use MASH-QA instead of BioASQ:

```bash
uv run python scripts/build_dataset.py --dataset mashqa --num-conversations 15
```

Other modes:

- `--min-turns N` skips source records that cannot support N dialogue turns
- `--append` adds conversations to an existing file and skips source ids already present
- `--regenerate-flagged` rewrites conversations whose quality flags are set
- `--regenerate-fallback` rewrites conversations that used a fallback follow-up
- `--cleanup-flagged` deletes flagged conversations and keeps fallback-only rows
- `--no-resume` ignores the checkpoint and starts over

Logs go to `data/biomedical/logs/`. Backups of an existing output file go to `data/biomedical/backups/`.

## Generate and score answers

`scripts/biomedical_persona_eval.py` reads `data/biomedical/biomedical-reference.jsonl`. For each conversation it builds ten system prompts and generates an answer for every turn.

Baselines:

- `static` — generic helpful assistant
- `misleading_static` — deliberately vague prompt

Personalized prompts, each as an LLM-written prompt and as a fixed template:

- structured persona plus conversation history
- free-form persona plus conversation history
- EMG memory graph plus conversation history
- Mem0g memory graph plus conversation history

Scoring uses the rubric judge only. The judge scores factual precision, completeness, relevance, context grounding, clarity, expertise calibration, preference alignment, helpfulness, epistemic honesty, and safety. Safety is reported but is not part of the composite. All LLM calls use temperature 0.

Generate answers first, then score them:

```bash
uv run python scripts/biomedical_persona_eval.py --generate-only

uv run python scripts/biomedical_persona_eval.py \
    --evaluate-only \
    --judge-model Qwen/Qwen3.6-35B-A3B \
    --judge-base-url http://0.0.0.0:8080
```

Generation caches live in `results/biomedical_eval/conversations/`. Rubric results live in `results/biomedical_eval/evaluations/`. A result file name ends in `_rubric-only.json`, which keeps existing caches addressable. A rerun with the same models reuses both caches. `--force-reevaluate` runs the judge again.

Useful subsets:

```bash
uv run python scripts/biomedical_persona_eval.py \
    --conversation-start 0 --conversation-end 9 --generate-only

uv run python scripts/biomedical_persona_eval.py \
    --num-turns 4 --num-conversations 5 --generate-only

uv run python scripts/biomedical_persona_eval.py --static-only --generate-only
```

`--match-conversations-from MODEL` reuses that model's conversation set and per-conversation trim, then generates personas, prompts, and answers with `--model`.

`--dump-judge-queries` writes the rubric prompts under `results/biomedical_eval/dump/prompts/` and does not call the judge. Fill in the matching files under `dump/responses/`, then rerun with `--load-judge-responses`.

## Reports

`scripts/biomedical_persona_eval_analysis.py` reads the rubric result files and writes an HTML report with the charts and tables used for preliminary analysis: mean scores, per-dimension heat maps, distributions, turn-index trends, paired significance tests, and token counts. By default it also writes the paper report. Generation models are never pooled; pass `--results-dir` once per model.

```bash
uv run python scripts/biomedical_persona_eval_analysis.py \
    --results-dir results/biomedical_eval/hermes_eval \
    --results-dir results/biomedical_eval/gemma_eval
```

With no arguments, the script takes the newest result file under `results/biomedical_eval` and every other file that shares that run configuration.

- `--paper-only` writes only `paper.html`, `figures/paper/`, and `tables/paper/`
- `--no-paper-figures` writes only the exploratory `report.html`
- `--output-dir` sets the destination. The default is a timestamped directory under `results/biomedical_eval_analysis/`
- `--dataset-source` points at the conversation JSONL used for context-token columns. If that flag is omitted, the script uses the path stored in each result and then `data/biomedical/biomedical-reference.jsonl`

`scripts/biomedical_persona_eval_paper.py` builds the camera-ready subset: RQ1, RQ2, and RQ3 figures and tables, a frozen representative-method spotlight, model-faceted charts, and length splits. It has no command-line entry point. The analysis script imports it.

## System prompt versus user message

`scripts/biomedical_user_placement_eval.py` reuses cached prompts from `results/biomedical_eval/conversations/`. For each personalized method it keeps the static system prompt and prepends the personalized prompt text to the user message. It does not overwrite the main evaluation caches. Outputs go to `results/biomedical_eval_user_placement/`.

```bash
uv run python scripts/biomedical_user_placement_eval.py --generate-only

uv run python scripts/biomedical_user_placement_eval.py --evaluate-only

uv run python scripts/biomedical_user_placement_eval.py --compare
uv run python scripts/biomedical_user_placement_eval.py --compare-dimensions
uv run python scripts/biomedical_user_placement_eval.py --compare-wins
```

`--compare-wins --tex-output` also writes a booktabs table. `--all-cached-evaluations` runs every conversation that already has both a source generation cache and a source rubric cache.
