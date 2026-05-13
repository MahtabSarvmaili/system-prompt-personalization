"""
implementations/structure_metadata_aware/pipeline.py

Orchestrates the full metadata and structure aware RAG pipeline for a single run.

Pipeline stages:
    1. Initialise models          (core.llm)
    2. Load dataset               (core.database)
    3. Load or build vector store (core.vector_store + structure_metadata_aware.chunker)
    4. Retrieve similar documents (core.vector_store)
    5. Query the LLM              (structure_metadata_aware.prompt_builder + core.llm)
    6. Evaluate                   (core.evaluation)
    7. Persist results            (built-in)
"""

import json
import logging
import os

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from rag.core import database, evaluation, llm, vector_store
from rag.implementations.structure_metadata_aware import chunker, prompt_builder
from rag.shared.models import RAGResult

logger = logging.getLogger(__name__)


def run(cfg: DictConfig) -> RAGResult:
    """
    Execute the metadata and structure aware RAG pipeline and return a populated RAGResult.

    All configuration is supplied via the Hydra DictConfig; no values
    are hard-coded here. The result is also written to the Hydra output
    directory as result.json.

    Args:
        cfg: Hydra DictConfig with keys:
                 models.embedding, models.chat
                 dataset.name, dataset.config, dataset.split
                 vector_store.directory
                 retrieval.chunk_size, retrieval.chunk_overlap, retrieval.top_k
                 item_index  (1-based)

    Returns:
        A RAGResult dataclass instance.
    """
    # ------------------------------------------------------------------
    # 1. Initialise models
    # ------------------------------------------------------------------
    embeddings = llm.get_embeddings(cfg.models.embedding)
    model = llm.get_chat_model(cfg.models.chat)

    # ------------------------------------------------------------------
    # 2. Load dataset
    # ------------------------------------------------------------------
    dataset = database.load_hotpotqa(
        cfg.dataset.name, cfg.dataset.config, cfg.dataset.split
    )
    item = dataset[cfg.item_index]

    # ------------------------------------------------------------------
    # 3. Load existing vector store, or build one from scratch.
    #    `documents_fn` is only called when no store exists on disk,
    #    so the expensive chunking pass is skipped on warm runs.
    # ------------------------------------------------------------------
    store = vector_store.load_or_create(
        directory=cfg.vector_store.directory,
        embeddings=embeddings,
        documents_fn=lambda: chunker.build_documents(dataset, cfg),
    )

    # ------------------------------------------------------------------
    # 4. Retrieve the top-K documents most similar to the question
    # ------------------------------------------------------------------
    question = item["question"]
    retrieved_docs = vector_store.similarity_search(
        store, question, cfg.retrieval.top_k
    )

    # ------------------------------------------------------------------
    # 5. Build the prompt and query the LLM
    # ------------------------------------------------------------------
    prompt = prompt_builder.build_prompt(question, retrieved_docs)
    logger.info("Query to the model:\n%s", prompt)

    response = llm.query(model, prompt)
    logger.info("Model response:\n%s", response)
    logger.info("Gold answer: %s", item["answer"])

    # ------------------------------------------------------------------
    # 6. Evaluate retrieval quality and answer quality
    # ------------------------------------------------------------------
    gold_answer = item["answer"]
    gold_titles = item["supporting_facts"]["title"]

    metrics = evaluation.compute_all_metrics(
        retrieved_docs=retrieved_docs,
        gold_titles=gold_titles,
        response=response,
        gold_answer=gold_answer,
        top_k=cfg.retrieval.top_k,
    )

    logger.info("Recall@%d:    %.4f", cfg.retrieval.top_k, metrics["recall"])
    logger.info("Precision@%d: %.4f", cfg.retrieval.top_k, metrics["precision"])
    logger.info("MRR:          %.4f", metrics["mrr"])
    logger.info("Exact Match:  %d",   metrics["em"])
    logger.info("F1 Score:     %.4f", metrics["f1"])

    # ------------------------------------------------------------------
    # 7. Package results and persist to the Hydra output directory
    # ------------------------------------------------------------------
    result = RAGResult(
        question_id=item["id"],
        question=question,
        retrieved_chunks=[doc.page_content for doc in retrieved_docs],
        generated_answer=response,
        gold_answer=gold_answer,
        k=cfg.retrieval.top_k,
        **metrics,
    )

    output_dir = HydraConfig.get().runtime.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "result.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    logger.info("Results written to %s", output_path)
    return result
