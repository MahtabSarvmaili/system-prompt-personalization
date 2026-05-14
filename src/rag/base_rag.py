"""Base RAG orchestration: fixed chunking without passage metadata."""

import json
import logging
import os

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from chunking.fixed_chunker import FixedChunker
from core.schemas import RAGResult
from data.hotpotqa_loader import HotpotQALoader
from embeddings.ollama_embedder import OllamaEmbedder
from evaluation.evaluator import compute_all_metrics_without_metadata
from generation.ollama_generator import OllamaGenerator
from generation.prompt_builder import build_base_prompt
from retrieval.vector_retriever import VectorRetriever
from vectorstores.faiss_store import FaissStore

logger = logging.getLogger(__name__)


class BaseRAG:
    """Baseline RAG pipeline using fixed-size chunks without metadata."""

    def run(self, cfg: DictConfig) -> RAGResult:
        embedder = OllamaEmbedder(cfg.models.embedding)
        generator = OllamaGenerator(cfg.models.chat)
        embeddings = embedder.client

        dataset = HotpotQALoader(
            cfg.dataset.name, cfg.dataset.config, cfg.dataset.split
        ).load()
        item = dataset[cfg.item_index]

        chunker = FixedChunker()
        store = FaissStore.load_or_create(
            directory=cfg.vector_store.directory,
            embeddings=embeddings,
            documents_fn=lambda: chunker.build_documents(dataset, cfg),
        )

        question = item["question"]
        retriever = VectorRetriever(store)
        retrieved_docs = retriever.retrieve(question, cfg.retrieval.top_k)

        prompt = build_base_prompt(question, retrieved_docs)
        logger.info("Query to the model:\n%s", prompt)

        response = generator.generate(prompt)
        logger.info("Model response:\n%s", response)
        logger.info("Gold answer: %s", item["answer"])

        gold_answer = item["answer"]
        gold_titles = item["supporting_facts"]["title"]

        metrics = compute_all_metrics_without_metadata(
            retrieved_docs=retrieved_docs,
            gold_titles=gold_titles,
            response=response,
            gold_answer=gold_answer,
            top_k=cfg.retrieval.top_k,
        )

        logger.info("Recall@%d:    %.4f", cfg.retrieval.top_k, metrics["recall"])
        logger.info("Precision@%d: %.4f", cfg.retrieval.top_k, metrics["precision"])
        logger.info("MRR:          %.4f", metrics["mrr"])
        logger.info("Exact Match:  %d", metrics["em"])
        logger.info("F1 Score:     %.4f", metrics["f1"])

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
