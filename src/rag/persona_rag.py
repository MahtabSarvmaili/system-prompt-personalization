"""Personalized RAG strategy using a per-user persona and customized system prompt."""

import logging

from omegaconf import DictConfig

from embeddings.embedder_factory import get_embedder
from generation.generator_factory import get_generator
from generation.prompt_builder import build_personalized_prompt
from persona import conversation_history, persona_store
from persona.persona_extractor import extract_update
from persona.system_prompt_builder import build_system_prompt
from retrieval.vector_retriever import VectorRetriever
from vectorstores.vectorstore_factory import get_vector_store

logger = logging.getLogger(__name__)


class PersonaRAG:
    """Interactive, stateful RAG pipeline with per-user persona adaptation.

    Designed for within-process multi-turn sessions. Heavy resources
    (embedder, vector store, generators) are initialised once in the
    constructor and reused across every call to :meth:`process_turn`.
    The persona JSON and conversation history JSONL persist on disk
    between sessions automatically.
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

    def process_turn(self, query: str) -> str:
        """Process one user query and return the assistant's response.

        Side effects (executed after the response is generated):
        - Persona JSON is updated with any newly inferred attributes.
        - The query/response turn is appended to the conversation history.
        """
        # 1. Load current persona and build system prompt
        profile = persona_store.load(self._persona_path)
        system_prompt = build_system_prompt(profile, self._system_prompt_gen)
        logger.info("System prompt:\n%s", system_prompt)

        # 2. Retrieve relevant documents
        retrieved_docs = self._retriever.retrieve(query, self._top_k)
        logger.info("Retrieved %d document(s).", len(retrieved_docs))

        # 3. Build answer prompt with recent history + retrieved context
        answer_history = conversation_history.recent(self._history_path, self._answer_window)
        prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
        logger.info("Answer prompt:\n%s", prompt)

        # 4. Generate answer using the personalized system prompt
        response = self._answer_gen.generate(prompt, system_prompt=system_prompt)
        logger.info("Response:\n%s", response)

        # 5. Update persona from this turn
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

        # 6. Append turn to history
        conversation_history.append(self._history_path, query, response)

        return response
