# RAG

Hydra-driven RAG experiments with support for personalized, interactive sessions. Requires **Python 3.14+**.

## Structure

- `conf/` - Hydra config groups (model, dataset, rag, etc.)
- `scripts/build_index.py` - build or resume a FAISS index from the knowledge source
- `scripts/run_rag.py` - batch single-query entry point (BaseRAG / MetaRAG / PersonaRAG eval)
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

Before running RAG, build a vector index from the configured knowledge source. Four sources are supported: KILT (local JSONL, default), HotpotQA, TriviaQA, and FinanceBench (local PDFs). The index is stored under `indexes/faiss/<knowledge_source_type>/<rag_preset>/`.

**KILT (default)**

```bash
uv run scripts/build_index.py rag=base_rag
uv run scripts/build_index.py rag=meta_rag
```

`persona_rag` shares the `base_rag` index, so no separate build step is needed:

```bash
# PersonaRAG uses the base_rag index automatically
uv run scripts/build_index.py rag=base_rag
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

**FinanceBench** (parses local PDFs from `data/raw/financebench/` with PyMuPDFLoader, one PDF per batch)

Place the PDF files under `data/raw/financebench/` before running.  The PDFs are gitignored and must be sourced separately (see the [FinanceBench repository](https://github.com/patronus-ai/financebench)).

```bash
uv run scripts/build_index.py knowledge_source=financebench rag=base_rag
uv run scripts/build_index.py knowledge_source=financebench rag=meta_rag
```

Use `filtered=true` to restrict indexing to only the documents referenced in the FinanceBench HuggingFace dataset.  This builds a smaller index faster and is recommended during development:

```bash
uv run scripts/build_index.py knowledge_source=financebench knowledge_source.filtered=true rag=meta_rag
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

### PersonaRAG batch eval

`PersonaRAG` can also be run via `run_rag.py` against a single QA dataset item, producing a `result.json` that can be evaluated with `run_evaluation.py`. The persona and conversation history evolve the same way as in an interactive session — each run reads the current `user_persona.json`, runs the turn, and writes the updated persona back.

Before mutating the persona, the run saves a snapshot to `persona_backup.json` in the Hydra output directory (`results/runs/YYYY-MM-DD/HH-MM-SS/`) so you can restore it manually if needed:

```bash
cp results/runs/YYYY-MM-DD/HH-MM-SS/persona_backup.json data/persona/user_persona.json
```

Typical workflow:

```bash
# 1. Build persona interactively (optional but recommended)
uv run scripts/run_personalized.py

# 2. Evaluate one dataset question with the evolved persona
uv run scripts/run_rag.py rag=persona_rag dataset=hotpotqa item_index=0

# 3. Evaluate the result
uv run scripts/run_evaluation.py

# 4. Run the next question — persona and history carry forward
uv run scripts/run_rag.py rag=persona_rag dataset=hotpotqa item_index=1
```

Use a different dataset:

```bash
uv run scripts/run_rag.py rag=persona_rag dataset=triviaqa item_index=0
```

Batch PersonaRAG runs append to the same `conversation_history.jsonl` and update `user_persona.json` as interactive sessions — there is no separate persona state for eval runs.

## Compare PersonaRAG vs BaseRAG

`run_compare_persona.py` runs a controlled side-by-side comparison on a single target question. It starts from a clean slate (existing persona and history are backed up, then reset), runs `warmup_runs` PersonaRAG turns on randomly sampled questions to build up a persona, evaluates both PersonaRAG and BaseRAG on the target question, and writes a `comparison.json` file to the output directory.

Defaults to FinanceBench item index 15 with 2 warmup turns:

```bash
uv run scripts/run_compare_persona.py
```

Override any setting on the CLI:

```bash
uv run scripts/run_compare_persona.py item_index=42 warmup_runs=3 seed=12345
```

The output `comparison.json` is structured with the primary answers at the top (`query`, `gold_answer`, `base_rag_answer`, `persona_rag_answer`, `system_prompt`, `user_persona`) followed by run metadata (`seed`, `item_index`, `warmup_runs` details, retrieved chunks, gold fields).

The backup files (`persona_backup.json`, `conversation_history_backup.jsonl`) are written alongside `comparison.json` in `results/compare/YYYY-MM-DD/HH-MM-SS/`. Post-run, `user_persona.json` and `conversation_history.jsonl` reflect the evolved state from the full run.

## Datasets

This repository supports multiple dataset loaders through Hydra dataset configs:

- `dataset=hotpotqa` — HotpotQA via `conf/dataset/hotpotqa.yaml`
- `dataset=triviaqa` — TriviaQA via `conf/dataset/triviaqa.yaml` (Hugging Face `trivia_qa`, `rc` config, `validation` split)
- `dataset=financebench` — FinanceBench via `conf/dataset/financebench.yaml` (Hugging Face `PatronusAI/financebench`, 150 open-source annotated QA items)

Run TriviaQA:

```bash
uv run scripts/run_rag.py dataset=triviaqa
```

**FinanceBench** pairs with `knowledge_source=financebench`.  The index must be built first (see [Build index](#build-index) above).

```bash
uv run scripts/run_rag.py dataset=financebench knowledge_source=financebench rag=meta_rag item_index=0
```

FinanceBench results include page-level gold evidence (`gold_evidence` in `result.json`).  When evaluating, pass `--numeric-em` to use numeric Exact Match scoring instead of plain string matching — this handles equivalent answer representations such as `"$1,577.00"` and `"1577"`:

```bash
uv run scripts/run_evaluation.py --numeric-em
uv run scripts/run_evaluation.py path/to/result.json --numeric-em --numeric-tolerance 0.005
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
| `rag=persona_rag` | `run_rag.py` | `PersonaRAG` (batch eval) | Single QA item with persona-aware context; writes `result.json` |
| — | `run_personalized.py` | `PersonaRAG` (interactive) | Multi-turn session; evolves persona and history, no `result.json` |

## Knowledge sources

| Config | Type | Description |
| --- | --- | --- |
| `knowledge_source=kilt` | Local JSONL | Wikipedia-scale KILT knowledge source (default) |
| `knowledge_source=hotpotqa` | Hugging Face | HotpotQA context passages, deduped by title |
| `knowledge_source=triviaqa` | Hugging Face | TriviaQA entity-page passages, deduped by title |
| `knowledge_source=financebench` | Local PDFs | FinanceBench SEC filings parsed per-page with PyMuPDFLoader; supports `filtered=true` for dev |