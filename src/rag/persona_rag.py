"""Personalized RAG strategy using a per-user persona and customized system prompt."""

import json
import logging
import os
from dataclasses import dataclass

from hydra.core.hydra_config import HydraConfig
from langchain_core.documents import Document
from omegaconf import DictConfig

from core.schemas import RAGResult
from data.loader_factory import get_loader
from embeddings.embedder_factory import get_embedder
from generation.generator_factory import get_generator
from generation.prompt_builder import build_personalized_prompt
from persona import conversation_history, persona_store
from persona.persona_extractor import extract_update
from persona.system_prompt_builder import build_system_prompt
from retrieval.vector_retriever import VectorRetriever
from vectorstores.vectorstore_factory import get_vector_store

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    """Structured output from a single PersonaRAG turn with full provenance."""

    response: str
    system_prompt: str
    retrieved_docs: list[Document]


class PersonaRAG:
    """Stateful RAG pipeline with per-user persona adaptation.

    Supports two modes of operation:

    - **Interactive** (multi-turn): call :meth:`process_turn` in a loop.
      Heavy resources are initialised once in the constructor and reused.
      The persona JSON and conversation history JSONL persist on disk
      between sessions automatically.

    - **Batch eval**: call :meth:`run` with the full Hydra config. Loads
      one QA dataset item by ``cfg.item_index``, executes a single turn,
      writes ``result.json`` to the Hydra output directory, and backs up
      the persona before any mutations.
    """

    def __init__(self, cfg: DictConfig) -> None:
        logger.info("Initialising PersonaRAG…")

        embedder = get_embedder(cfg.models.embedding)
        store = get_vector_store(cfg.vector_store, embedder)
        self._retriever = VectorRetriever(store)

        self._persona_update_gen = get_generator(cfg.models.persona_update)
        self._system_prompt_gen = get_generator(cfg.models.system_prompt)
        self._answer_gen = get_generator(cfg.models.answer)

        self._persona_path: str = cfg.persona.file
        self._history_path: str = cfg.history.file
        self._persona_update_window: int = cfg.history.persona_update_window
        self._answer_window: int = cfg.history.answer_window
        self._top_k: int = cfg.retrieval.top_k

        logger.info("PersonaRAG ready. Persona file: %s", self._persona_path)

    # ------------------------------------------------------------------
    # Core turn logic (shared by both modes)
    # ------------------------------------------------------------------

    def _execute_turn(self, query: str) -> tuple[str, list[Document], str]:
        """Run one full RAG turn and return (response, retrieved_docs, system_prompt).

        Side effects:
        - Persona JSON is updated with any newly inferred attributes.
        - The query/response turn is appended to the conversation history.
        """
        profile = persona_store.load(self._persona_path)
        system_prompt = build_system_prompt(profile, self._system_prompt_gen)
        logger.info("System prompt:\n%s", system_prompt)

        retrieved_docs = self._retriever.retrieve(query, self._top_k)
        logger.info("Retrieved %d document(s).", len(retrieved_docs))

        answer_history = conversation_history.recent(self._history_path, self._answer_window)
        prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
        logger.info("Answer prompt:\n%s", prompt)

        response = self._answer_gen.generate(prompt, system_prompt=system_prompt)
        logger.info("Response:\n%s", response)

        update_history = conversation_history.recent(
            self._history_path, self._persona_update_window
        )
        raw_update = extract_update(
            profile, update_history, query, response, self._persona_update_gen
        )
        if raw_update:
            profile = persona_store.apply_update(profile, raw_update)
            persona_store.save(profile, self._persona_path)
            logger.info("Persona updated and saved.")
        else:
            logger.debug("No persona update inferred this turn.")

        conversation_history.append(self._history_path, query, response)

        return response, retrieved_docs, system_prompt

    # ------------------------------------------------------------------
    # Interactive entry point
    # ------------------------------------------------------------------

    def process_turn(self, query: str) -> str:
        """Process one user query and return the assistant's response."""
        response, _, _sp = self._execute_turn(query)
        return response

    def process_turn_with_metadata(self, query: str) -> TurnResult:
        """Process one user query and return the full turn result including provenance."""
        response, retrieved_docs, system_prompt = self._execute_turn(query)
        return TurnResult(
            response=response,
            system_prompt=system_prompt,
            retrieved_docs=retrieved_docs,
        )

    # ------------------------------------------------------------------
    # Batch eval entry point
    # ------------------------------------------------------------------

    def run(self, cfg: DictConfig) -> RAGResult:
        """Run PersonaRAG against one QA dataset item and write result.json.

        Backs up the current persona to ``persona_backup.json`` in the
        Hydra output directory before executing the turn so the caller
        can restore it if desired.
        """
        output_dir = HydraConfig.get().runtime.output_dir
        os.makedirs(output_dir, exist_ok=True)

        backup_path = os.path.join(output_dir, "persona_backup.json")
        persona_store.backup(self._persona_path, backup_path)
        logger.info("Persona backed up to %s", backup_path)

        loader = get_loader(cfg.dataset)
        dataset = loader.load()
        item = loader.get_item(dataset, cfg.item_index)

        response, retrieved_docs, _ = self._execute_turn(item.question)
        logger.info("Gold answer: %s", item.answer)

        result = RAGResult(
            question_id=item.id,
            question=item.question,
            retrieved_chunks=[doc.page_content for doc in retrieved_docs],
            generated_answer=response,
            gold_answer=item.answer,
            gold_titles=item.gold_titles,
            gold_answer_aliases=item.gold_answer_aliases,
            gold_evidence=item.gold_evidence,
            k=self._top_k,
            retrieved_chunks_metadata=[doc.metadata for doc in retrieved_docs],
        )

        output_path = os.path.join(output_dir, "result.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        logger.info("Results written to %s", output_path)
        return result
