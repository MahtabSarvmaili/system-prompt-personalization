"""Compare PersonaRAG vs BaseRAG on a single target question.

Workflow
--------
1. Back up the current persona and conversation history to the output directory.
2. Reset both to a clean slate.
3. Run PersonaRAG on `warmup_runs` randomly sampled questions (excluding the
   target index) to let the persona evolve.
4. Run PersonaRAG on the target question (`item_index`).
5. Run BaseRAG on the same target question.
6. Write ``comparison.json`` to the Hydra output directory.

Usage
-----
    uv run scripts/run_compare_persona.py
    uv run scripts/run_compare_persona.py item_index=42 warmup_runs=3 seed=12345
"""

import argparse
import json
import logging
import os
import random
import shutil

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from core.logging_utils import configure_logging
from data.loader_factory import get_loader
from persona import conversation_history, persona_store
from rag.base_rag import BaseRAG
from rag.persona_rag import PersonaRAG

# Python 3.14 + Hydra argparse compatibility patch (mirrors run_rag.py)
_original_check_help = argparse.ArgumentParser._check_help


def _patched_check_help(self, action):
    try:
        _original_check_help(self, action)
    except ValueError as exc:
        if "badly formed help string" not in str(exc):
            raise


argparse.ArgumentParser._check_help = _patched_check_help

logger = logging.getLogger(__name__)


@hydra.main(config_path="../conf", config_name="compare_persona", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging()

    output_dir = HydraConfig.get().runtime.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Backup existing persona and conversation history
    # ------------------------------------------------------------------
    persona_backup_path = os.path.join(output_dir, "persona_backup.json")
    history_backup_path = os.path.join(output_dir, "conversation_history_backup.jsonl")

    persona_store.backup(cfg.persona.file, persona_backup_path)
    logger.info("Persona backed up to %s", persona_backup_path)

    if os.path.exists(cfg.history.file):
        shutil.copy2(cfg.history.file, history_backup_path)
        logger.info("Conversation history backed up to %s", history_backup_path)
    else:
        open(history_backup_path, "w").close()
        logger.info("No existing conversation history; empty backup written to %s", history_backup_path)

    # ------------------------------------------------------------------
    # 2. Reset persona and conversation history to a clean slate
    # ------------------------------------------------------------------
    persona_store.reset(cfg.persona.file)
    conversation_history.clear(cfg.history.file)
    logger.info("Persona and conversation history reset.")

    # ------------------------------------------------------------------
    # 3. Load dataset and resolve warmup indices
    # ------------------------------------------------------------------
    loader = get_loader(cfg.dataset)
    dataset = loader.load()
    dataset_size = len(dataset)

    target_index = cfg.item_index
    warmup_count = cfg.warmup_runs

    candidates = [i for i in range(dataset_size) if i != target_index]
    if warmup_count > len(candidates):
        raise ValueError(
            f"warmup_runs={warmup_count} exceeds the number of available dataset items "
            f"excluding item_index={target_index} ({len(candidates)} available)."
        )

    seed = cfg.seed if cfg.seed is not None else random.randrange(2**31)
    warmup_indices = random.Random(seed).sample(candidates, warmup_count)
    logger.info("Seed: %d  Warmup indices: %s", seed, warmup_indices)

    # ------------------------------------------------------------------
    # 4. Instantiate both RAG pipelines (once; heavy resources reused)
    # ------------------------------------------------------------------
    persona_rag = PersonaRAG(cfg)
    base_rag = BaseRAG()

    # ------------------------------------------------------------------
    # 5. Warmup: PersonaRAG on randomly sampled questions
    # ------------------------------------------------------------------
    warmup_details = []
    for idx in warmup_indices:
        warmup_item = loader.get_item(dataset, idx)
        logger.info("Warmup turn — index %d: %s", idx, warmup_item.question)
        turn = persona_rag.process_turn_with_metadata(warmup_item.question)
        warmup_details.append({
            "index": idx,
            "question_id": warmup_item.id,
            "question": warmup_item.question,
            "gold_answer": warmup_item.answer,
            "answer": turn.response,
            "system_prompt": turn.system_prompt,
        })

    # ------------------------------------------------------------------
    # 6. PersonaRAG eval on the target question
    # ------------------------------------------------------------------
    eval_item = loader.get_item(dataset, target_index)
    logger.info("PersonaRAG eval — index %d: %s", target_index, eval_item.question)
    persona_turn = persona_rag.process_turn_with_metadata(eval_item.question)

    # Snapshot persona as it stands after all PersonaRAG turns
    final_persona = persona_store.load(cfg.persona.file).to_dict()

    # ------------------------------------------------------------------
    # 7. BaseRAG eval on the same target question
    # ------------------------------------------------------------------
    logger.info("BaseRAG eval — index %d: %s", target_index, eval_item.question)
    base_result = base_rag.run(cfg)

    # ------------------------------------------------------------------
    # 8. Write comparison.json
    # ------------------------------------------------------------------
    gold_evidence = (
        [e.to_dict() for e in eval_item.gold_evidence]
        if eval_item.gold_evidence is not None
        else None
    )

    output = {
        # Primary outputs — easy to find at the top
        "query": eval_item.question,
        "gold_answer": eval_item.answer,
        "base_rag_answer": base_result.generated_answer,
        "persona_rag_answer": persona_turn.response,
        "system_prompt": persona_turn.system_prompt,
        "user_persona": final_persona,
        # Metadata — run configuration and supporting details
        "seed": seed,
        "item_index": target_index,
        "question_id": eval_item.id,
        "warmup_runs": warmup_details,
        "persona_rag_retrieved_chunks": [doc.page_content for doc in persona_turn.retrieved_docs],
        "persona_rag_retrieved_chunks_metadata": [doc.metadata for doc in persona_turn.retrieved_docs],
        "base_rag_retrieved_chunks": base_result.retrieved_chunks,
        "base_rag_retrieved_chunks_metadata": base_result.retrieved_chunks_metadata,
        "gold_titles": eval_item.gold_titles,
        "gold_answer_aliases": eval_item.gold_answer_aliases,
        "gold_evidence": gold_evidence,
    }

    output_path = os.path.join(output_dir, "comparison.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Comparison written to %s", output_path)


if __name__ == "__main__":
    main()
