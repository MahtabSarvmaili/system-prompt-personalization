# RAG

Hydra-driven RAG experiments with support for personalized, interactive sessions. Requires **Python 3.14+**.

## Structure

- `conf/` - Hydra config groups (model, dataset, rag, etc.)
- `scripts/build_index.py` - build or resume a FAISS index from the knowledge source
- `scripts/run_rag.py` - batch single-query entry point (BaseRAG / MetaRAG)
- `scripts/run_personalized.py` - interactive multi-turn entry point (PersonaRAG)
- `scripts/run_evaluation.py` - evaluate saved `result.json` files
- `src/core/` - schemas, exceptions, registry stubs
- `src/data/` - dataset loaders
- `src/chunking/` - chunking strategies
- `src/embeddings/` - embedding backends
- `src/generation/` - LLM generation and prompts
- `src/vectorstores/` - vector stores
- `src/indexing/` - batch index build and checkpoint/resume
- `src/retrieval/` - retriever layer
- `src/evaluation/` - metrics and evaluator
- `src/rag/` - RAG orchestration (BaseRAG, MetaRAG, PersonaRAG, factory)
- `src/persona/` - user persona schema, store, conversation history, LLM extraction
- `data/persona/` - persisted user persona JSON and conversation history JSONL (gitignored)
- `indexes/faiss/` - built FAISS indexes (gitignored)
- `results/runs/` - per-run outputs such as `result.json` (gitignored)
- `results/personalized/` - session logs from PersonaRAG runs (gitignored)
- `results/build_index/` - build logs (gitignored)
- `results/evaluations/` - evaluation reports (gitignored)

## Setup

The default KILT index build requires a local knowledge source at `data/raw/kilt/kilt_knowledgesource.json`.
This file is intentionally excluded from version control because it is large.

Download it from:

`http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json`

Then place the downloaded file at:

`data/raw/kilt/kilt_knowledgesource.json`

On Windows, you can use PowerShell:

```powershell
Invoke-WebRequest -Uri "http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json" -OutFile "data/raw/kilt/kilt_knowledgesource.json"
```

If the file is missing, `scripts/build_index.py` will not be able to run with the default KILT source.

## Build index

Before running RAG, build a vector index from the configured knowledge source. Three sources are supported: KILT (local JSONL, default), HotpotQA, and TriviaQA. The index is stored under `indexes/faiss/<knowledge_source_type>/<rag_preset>/`.

**KILT (default)**

```bash
uv run scripts/build_index.py rag=base_rag
uv run scripts/build_index.py rag=meta_rag
```

**HotpotQA** (streams `context` passages from Hugging Face, deduped by title)

```bash
uv run scripts/build_index.py knowledge_source=hotpotqa rag=base_rag
uv run scripts/build_index.py knowledge_source=hotpotqa rag=meta_rag
```

**TriviaQA** (streams `entity_pages` Wikipedia passages from Hugging Face, deduped by title)

```bash
uv run scripts/build_index.py knowledge_source=triviaqa rag=base_rag
uv run scripts/build_index.py knowledge_source=triviaqa rag=meta_rag
```

The corpus is processed in batches (default `knowledge_source.batch_size=1000` entries per batch). After each batch, the FAISS index and an `index_checkpoint.json` file are saved under the index directory so a cancelled run resumes automatically on the next invocation.

```bash
# Resume an interrupted build (default: vector_store.rebuild=false)
uv run scripts/build_index.py knowledge_source=hotpotqa rag=base_rag

# Wipe the index directory and start from scratch
uv run scripts/build_index.py knowledge_source=hotpotqa rag=base_rag vector_store.rebuild=true
```

Override the HF split or batch size on the CLI:

```bash
uv run scripts/build_index.py knowledge_source.batch_size=500
```

HF split slices like `train[:500]` contain brackets that are special in Hydra's override grammar. Wrap the value in Hydra single-quotes (inner) and shell double-quotes (outer):

```bash
uv run scripts/build_index.py knowledge_source=hotpotqa "knowledge_source.split='train[:500]'"
```

`run_rag.py` must use the same `knowledge_source` and `rag` preset as the build so the `vector_store.directory` resolves correctly. If the index is missing it will tell you to run `build_index.py` first.

```bash
uv run scripts/run_rag.py dataset=hotpotqa knowledge_source=hotpotqa rag=base_rag
uv run scripts/run_rag.py dataset=triviaqa knowledge_source=triviaqa rag=base_rag
```

## Run (batch)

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

## Run (personalized interactive session)

`PersonaRAG` runs as a within-process interactive loop. It maintains a persistent user persona and conversation history across sessions, and uses them to generate a personalized system prompt for every query.

**Prerequisites:** a pre-built `base_rag` index for the chosen knowledge source (see [Build index](#build-index) above), and Ollama running with the configured models.

```bash
# Start an interactive session with the default knowledge source (KILT)
uv run scripts/run_personalized.py

# Use a different knowledge source (index must already be built)
uv run scripts/run_personalized.py knowledge_source=hotpotqa
uv run scripts/run_personalized.py knowledge_source=triviaqa
```

Type your question at the `You:` prompt and press Enter. Type `exit` or `quit` to end the session.

The persona and conversation history are stored under `data/persona/` and persist automatically between sessions:

- `data/persona/user_persona.json` — structured user persona (role, seniority, technical domains, preferred depth, preferred tone, goals), updated after every query
- `data/persona/conversation_history.jsonl` — append-only log of all query/response turns

Override any config value on the CLI:

```bash
uv run scripts/run_personalized.py retrieval.top_k=5
uv run scripts/run_personalized.py history.answer_window=5
uv run scripts/run_personalized.py persona.file=data/persona/my_persona.json
```

To use a different model for a specific role:

```bash
uv run scripts/run_personalized.py models.answer.model=llama3.2
```

### Persona and history config keys

| Key | Default | Description |
| --- | --- | --- |
| `persona.file` | `data/persona/user_persona.json` | Path to the persona JSON file |
| `history.file` | `data/persona/conversation_history.jsonl` | Path to the history JSONL file |
| `history.persona_update_window` | `5` | Number of recent turns fed to the persona-update LLM |
| `history.answer_window` | `3` | Number of recent turns included in the answer prompt |

### Model roles

Three LLM roles are independently configurable under `conf/model/personalized.yaml`. Each role supports a `think` boolean that controls chain-of-thought reasoning mode; models that do not support it fall back gracefully.

| Key | Default model | `think` default | Purpose |
| --- | --- | --- | --- |
| `models.persona_update` | `qwen3.5` | `false` | Extracts and updates persona attributes from each turn |
| `models.system_prompt` | `qwen3.5` | `false` | Generates the personalized system prompt from the current persona |
| `models.answer` | `qwen3.5` | `true` | Produces the final answer using the system prompt and retrieved context |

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
uv run scripts/run_evaluation.py results/runs/2026-05-14/16-29-33/result.json results/runs/2026-05-15/09-06-21/result.json
```

## RAG strategies

| Config | Script | Strategy | Description |
| --- | --- | --- | --- |
| `rag=base_rag` | `run_rag.py` | `BaseRAG` | Fixed-size chunks, no passage metadata |
| `rag=meta_rag` | `run_rag.py` | `MetaRAG` | Per-passage metadata and citation prompts |
| `rag=persona_rag` | `run_personalized.py` | `PersonaRAG` | Personalized system prompt from evolving user persona |