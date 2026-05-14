# RAG

Hydra-driven RAG experiments on HotpotQA. Requires **Python 3.14+**.

## Structure

- `conf/` - Hydra config groups (model, dataset, rag, etc.)
- `scripts/run_rag.py` - unified entry point
- `src/core/` - schemas, exceptions, registry stubs
- `src/data/` - dataset loaders
- `src/chunking/` - chunking strategies
- `src/embeddings/` - embedding backends
- `src/generation/` - LLM generation and prompts
- `src/vectorstores/` - FAISS vector store
- `src/retrieval/` - retriever layer
- `src/evaluation/` - metrics and evaluator
- `src/rag/` - RAG orchestration (BaseRAG, MetaRAG, factory)
- `indexes/faiss/` - built FAISS indexes (gitignored)
- `results/runs/` - per-run outputs such as `result.json` (gitignored)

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

## RAG strategies

| Config | Strategy | Description |
| --- | --- | --- |
| `rag=base_rag` | `BaseRAG` | Fixed-size chunks, no passage metadata |
| `rag=meta_rag` | `MetaRAG` | Per-passage metadata and citation prompts |