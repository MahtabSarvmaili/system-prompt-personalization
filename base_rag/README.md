# langchain-hotpot-rag

Hydra-enabled LangChain + HotpotQA experiment project.

## Setup

```bash
uv sync
```

## Run with defaults

```bash
uv run python main.py
```

Default behavior uses `item_index=1` (valid range: `1-10`).

## Override config values

```bash
uv run python main.py item_index=7 models.chat=qwen3.5 retrieval.chunk_size=1200
```

## Run multirun sweeps

```bash
uv run python main.py -m retrieval.chunk_size=800,1200,1500 retrieval.top_k=3,5
```

## Config location

- Main config: `conf/config.yaml`

## Hydra outputs

- Single runs: `outputs/YYYY-MM-DD/HH-MM-SS/`
- Multiruns: `outputs/multirun/YYYY-MM-DD/HH-MM-SS/<job_num>/`
