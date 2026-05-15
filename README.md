# RAG

Hydra-driven RAG experiments on HotpotQA. Requires **Python 3.14+**.

## Structure

- `conf/` - Hydra config groups (model, dataset, rag, etc.)
- `scripts/run_rag.py` - unified entry point
- `scripts/run_evaluation.py` - evaluate saved `result.json` files
- `src/core/` - schemas, exceptions, registry stubs
- `src/data/` - dataset loaders
- `src/chunking/` - chunking strategies
- `src/embeddings/` - embedding backends
- `src/generation/` - LLM generation and prompts
- `src/vectorstores/` - vector stores
- `src/retrieval/` - retriever layer
- `src/evaluation/` - metrics and evaluator
- `src/rag/` - RAG orchestration (BaseRAG, MetaRAG, factory)
- `indexes/faiss/` - built FAISS indexes (gitignored)
- `results/runs/` - per-run outputs such as `result.json` (gitignored)
- `results/evaluations/` - evaluation reports (gitignored)

## Run

```bash
uv sync

# Run the base RAG
uv run scripts/run_rag.py

# Run the metadata and structure aware RAG
uv run scripts/run_rag.py rag=meta_rag
```

Override any setting on the CLI, for example:

```bash
uv run scripts/run_rag.py item_index=1 retrieval.top_k=5
```

## Datasets

This repository supports multiple dataset loaders through Hydra dataset configs:

- `dataset=hotpotqa` — HotpotQA via `conf/dataset/hotpotqa.yaml`
- `dataset=triviaqa` — TriviaQA via `conf/dataset/triviaqa.yaml` (Hugging Face `trivia_qa`, `rc` config, `validation` split)

Run TriviaQA:

```bash
uv run scripts/run_rag.py dataset=triviaqa
```

## Evaluate

After a RAG run, evaluate the saved `result.json` with `scripts/run_evaluation.py`. Reports are written under `results/evaluations/YYYY-MM-DD/HH-MM-SS/evaluation_report.json`.

Evaluate the newest run under `results/runs/` (no arguments):

```bash
uv run scripts/run_evaluation.py
```

Evaluate a specific run:

```bash
uv run scripts/run_evaluation.py results/runs/2026-05-15/09-06-21/result.json
```

Evaluate several runs in one report:

```bash
uv run scripts/run_evaluation.py \
  results/runs/2026-05-14/16-29-33/result.json \
  results/runs/2026-05-15/09-06-21/result.json
```

## RAG strategies

| Config | Strategy | Description |
| --- | --- | --- |
| `rag=base_rag` | `BaseRAG` | Fixed-size chunks, no passage metadata |
| `rag=meta_rag` | `MetaRAG` | Per-passage metadata and citation prompts |