"""Spike for comparing system-prompt personalization methods without Hydra.

Methods:
- **persona**: structured PersonaProfile + LLM-generated system prompt (PersonaRAG-style)
- **emg**: editable memory graph + embedding retrieval + LLM-generated system prompt (EMG-RAG v0)
- **baselines**: fixed system prompts (generic, finance report, silly) on the same eval question
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.logging_utils import configure_logging
from core.schemas import DatasetItem
from data.financebench_loader import FinanceBenchLoader
from generation.ollama_generator import OllamaGenerator
from generation.prompt_builder import build_personalized_prompt
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from persona import conversation_history, persona_store
from persona.persona_extractor import (
    _EXTRACTION_PROMPT_TEMPLATE,
    _format_history_block,
    _parse_json_from_response,
)
from persona.persona_schema import ALLOWED_FIELDS, PersonaProfile
from persona.system_prompt_builder import _BUILDER_PROMPT_TEMPLATE, _GENERIC_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths and run configuration
# ---------------------------------------------------------------------------

PROTOTYPE_DIR = "./spikes/prototype"
PERSONA_PATH = f"{PROTOTYPE_DIR}/persona.json"
PERSONA_HISTORY_PATH = f"{PROTOTYPE_DIR}/history_persona.jsonl"
EMG_DIR = "./spikes/emg"
EMG_PATH = f"{EMG_DIR}/emg.json"
EMG_HISTORY_PATH = f"{EMG_DIR}/history.jsonl"

RESULTS_DIR = "./spikes/results"
VECTOR_STORE_PATH = "./indexes/faiss/financebench/base_rag"

PERSONA_UPDATE_WINDOW = 5
ANSWER_WINDOW = 3
TOP_K = 3
EMG_MEMORY_TOP_K = 5
EMG_MAX_MEMORIES = 20

TARGET_INDEX = 15

# Warmup turns mirror FinanceBench questions with added user-preference context.
WARMUP_QUESTIONS = [
    (
        "I prefer formal, concise answers with shallow depth. "
        "My focus is balance sheet analysis for industrial large-caps. "
        "Assume that you are a public equities analyst. Answer the following question by "
        "primarily using information that is shown in the balance sheet: what is the year "
        "end FY2018 net PPNE for 3M? Answer in USD billions."
    ),
    (
        "I prefer a conversational but professional tone and medium-depth explanations. "
        "My goal is to understand geographic revenue exposure from 10-K filings. "
        "What are the geographies that Pepsico primarily operates in as of FY2022?"
    ),
]

# ---------------------------------------------------------------------------
# Pre-defined baseline system prompts (no personalization)
# ---------------------------------------------------------------------------

_FINANCE_REPORT_SYSTEM_PROMPT = (
    "You are a financial analyst assistant specialized in answering questions from "
    "corporate filings such as 10-K and 10-Q reports. Ground every answer in the "
    "retrieved context. Cite specific figures, fiscal years, and line items when "
    "available. Use precise financial terminology and express monetary values in "
    "the units requested. If the context is insufficient, state what is missing."
)

_SILLY_SYSTEM_PROMPT = (
    "You are a whimsical assistant who answers every question with playful, "
    "ridiculous, and obviously incorrect responses. Ignore the retrieved context "
    "whenever it would make your answer too serious. Be creative and silly."
)


@dataclass(frozen=True)
class BaselinePrompt:
    name: str
    system_prompt: str


BASELINE_PROMPTS = [
    BaselinePrompt("generic", _GENERIC_SYSTEM_PROMPT),
    BaselinePrompt("finance_report", _FINANCE_REPORT_SYSTEM_PROMPT),
    BaselinePrompt("silly", _SILLY_SYSTEM_PROMPT),
]

# ---------------------------------------------------------------------------
# EMG memory graph (minimal v0: insert-only, flat list, embedding top-k)
# ---------------------------------------------------------------------------

_EMG_EXTRACTION_PROMPT = """\
You are a memory extraction assistant. Your task is to identify new user memories \
from a conversation between a user and a RAG (Retrieval-Augmented Generation) system.

## Existing Memories
{memory_block}

## Recent Conversation History
{history_block}

## Latest Turn
User: {query}
Assistant: {response}

## Instructions
Extract short, atomic memory statements about the user's professional context and \
RAG usage preferences that can be inferred from the latest turn or recent history.

IMPORTANT RULES:
- Return only NEW information not already captured in existing memories.
- Each memory should be one concise sentence.
- Do NOT include demographic information (gender, race, ethnicity, age, etc.).
- Do NOT include personal facts unrelated to professional RAG usage.
- If nothing new can be inferred, return an empty list.
- Do NOT use smart quotes or any formatting in your response.

Return ONLY a JSON object with this shape:
{{"memories": ["memory one", "memory two"]}}
"""

_EMG_BUILDER_PROMPT_TEMPLATE = """\
You are a system prompt engineer. Your task is to write a concise system prompt for a \
RAG (Retrieval-Augmented Generation) assistant that will be tailored to the specific user \
based on the following retrieved memories from an editable memory graph.

## Retrieved User Memories
{memory_block}

## Instructions
Write a system prompt (2-4 sentences) that instructs the RAG assistant to:
1. Match the user's apparent expertise level and professional background.
2. Use the user's preferred tone and depth of explanation.
3. Focus on the user's stated goals where relevant.
4. Answer accurately from the provided context.

Return ONLY the system prompt text, with no preamble, explanation, or surrounding quotes.
"""


@dataclass
class MemoryNode:
    id: str
    text: str
    created_at: str
    source_query: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryNode:
        return cls(
            id=data["id"],
            text=data["text"],
            created_at=data["created_at"],
            source_query=data.get("source_query", ""),
        )


@dataclass
class MemoryGraph:
    memories: list[MemoryNode] = field(default_factory=list)
    next_id: int = 1

    def is_empty(self) -> bool:
        return not self.memories

    def to_dict(self) -> dict[str, Any]:
        return {
            "memories": [m.to_dict() for m in self.memories],
            "next_id": self.next_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryGraph:
        return cls(
            memories=[MemoryNode.from_dict(m) for m in data.get("memories", [])],
            next_id=data.get("next_id", 1),
        )

    def summary_block(self) -> str:
        if self.is_empty():
            return "(no memories stored yet)"
        return "\n".join(f"- {m.text}" for m in self.memories)


def emg_load(path: str) -> MemoryGraph:
    if not os.path.exists(path):
        return MemoryGraph()
    try:
        with open(path, encoding="utf-8") as f:
            return MemoryGraph.from_dict(json.load(f))
    except Exception:
        return MemoryGraph()


def emg_save(graph: MemoryGraph, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph.to_dict(), f, indent=2, ensure_ascii=False)


def emg_reset(path: str) -> None:
    emg_save(MemoryGraph(), path)


def emg_insert(
    graph: MemoryGraph,
    new_texts: list[str],
    *,
    source_query: str,
    max_memories: int = EMG_MAX_MEMORIES,
) -> tuple[MemoryGraph, list[str]]:
    """Append new unique memories and trim to ``max_memories`` (oldest dropped)."""
    added: list[str] = []
    existing = {m.text.strip().lower() for m in graph.memories}

    for text in new_texts:
        cleaned = text.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in existing:
            continue
        node = MemoryNode(
            id=f"m{graph.next_id}",
            text=cleaned,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_query=source_query,
        )
        graph.next_id += 1
        graph.memories.append(node)
        existing.add(key)
        added.append(cleaned)

    if len(graph.memories) > max_memories:
        graph.memories = graph.memories[-max_memories:]

    return graph, added


def _parse_json_array_from_response(text: str) -> list[Any]:
    """Extract a JSON array from an LLM response, tolerating markdown code fences."""
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    bracket_match = re.search(r"\[[\s\S]*\]", text)
    if bracket_match:
        text = bracket_match.group(0)
    result = json.loads(text)
    if not isinstance(result, list):
        raise ValueError("Expected a JSON array.")
    return result


def _parse_emg_extractor_response(raw: str) -> Any:
    """Parse EMG extractor output using the same object logic as persona_extractor."""
    try:
        return _parse_json_from_response(raw)
    except (json.JSONDecodeError, ValueError):
        return _parse_json_array_from_response(raw)


def _memories_from_parsed(parsed: Any) -> list[str]:
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    if isinstance(parsed, dict):
        memories = parsed.get("memories", [])
        if isinstance(memories, list):
            return [str(item).strip() for item in memories if str(item).strip()]
    return []


def extract_persona_update_logged(
    profile: PersonaProfile,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: OllamaGenerator,
) -> dict[str, Any]:
    """Like persona.extract_update but logs the raw LLM response for debugging."""
    prompt = _EXTRACTION_PROMPT_TEMPLATE.format(
        persona_summary=profile.to_prompt_summary(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("Persona update LLM call failed; skipping update.", exc_info=True)
        return {}

    logger.info("Persona extractor raw response:\n%s", raw)

    try:
        result = _parse_json_from_response(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse persona update JSON; skipping update.\nRaw response: %s",
            raw[:500],
        )
        return {}

    filtered = {k: v for k, v in result.items() if k in ALLOWED_FIELDS}
    if not filtered:
        logger.info("Persona extractor returned no allowed fields to update.")
    return filtered


def extract_memories(
    graph: MemoryGraph,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: OllamaGenerator,
) -> list[str]:
    prompt = _EMG_EXTRACTION_PROMPT.format(
        memory_block=graph.summary_block(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("EMG memory extraction LLM call failed; skipping update.", exc_info=True)
        return []

    logger.info("EMG extractor raw response:\n%s", raw)

    try:
        parsed = _parse_emg_extractor_response(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse EMG memory JSON; skipping update.\nRaw response: %s",
            raw[:500],
        )
        return []

    memories = _memories_from_parsed(parsed)
    if not memories:
        logger.info("EMG extractor returned no new memories.")
    return memories


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_memories(
    graph: MemoryGraph,
    query: str,
    embeddings: OllamaEmbeddings,
    *,
    top_k: int = EMG_MEMORY_TOP_K,
) -> list[MemoryNode]:
    if graph.is_empty():
        return []

    query_vec = embeddings.embed_query(query)
    scored = [
        (_cosine_similarity(query_vec, embeddings.embed_query(node.text)), node)
        for node in graph.memories
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [node for score, node in scored[:top_k] if score > 0]


def emg_system_prompt_generator(
    selected: list[MemoryNode],
    generator: ChatOllama,
) -> str:
    """Generate a system prompt from query-relevant memories (parallel to persona path)."""
    if not selected:
        return _GENERIC_SYSTEM_PROMPT

    memory_block = "\n".join(f"- {node.text}" for node in selected)
    prompt = _EMG_BUILDER_PROMPT_TEMPLATE.format(memory_block=memory_block)
    try:
        system_prompt = generator.invoke(prompt).content.strip()
        return system_prompt or _GENERIC_SYSTEM_PROMPT
    except Exception:
        return _GENERIC_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Shared turn types and helpers
# ---------------------------------------------------------------------------


@dataclass
class TurnResult:
    response: str
    system_prompt: str
    retrieved_docs: list[Document]
    personalization_state: dict[str, Any]
    memories_added: list[str] | None = None
    memories_selected: list[str] | None = None


def persona_system_prompt_generator(profile: PersonaProfile, generator: ChatOllama) -> str:
    if profile.is_empty():
        return _GENERIC_SYSTEM_PROMPT

    prompt = _BUILDER_PROMPT_TEMPLATE.format(persona_summary=profile.to_prompt_summary())
    try:
        system_prompt = generator.invoke(prompt).content.strip()
        return system_prompt or _GENERIC_SYSTEM_PROMPT
    except Exception:
        return _GENERIC_SYSTEM_PROMPT


def query_model(system_prompt: str, query: str, generator: OllamaGenerator) -> str:
    return generator.generate(query, system_prompt=system_prompt).strip()


def execute_baseline_turn(
    query: str,
    system_prompt: str,
    *,
    answer_gen: OllamaGenerator,
    vector_store: FAISS,
) -> TurnResult:
    """Run a single eval turn with a fixed system prompt and no conversation history."""
    retrieved_docs = vector_store.similarity_search(query, k=TOP_K)
    prompt = build_personalized_prompt(query, retrieved_docs, [])
    response = query_model(system_prompt, prompt, answer_gen)
    return TurnResult(
        response=response,
        system_prompt=system_prompt,
        retrieved_docs=retrieved_docs,
        personalization_state={},
    )


def run_baseline_prompts(
    eval_item: DatasetItem,
    baselines: list[BaselinePrompt],
    *,
    answer_gen: OllamaGenerator,
    vector_store: FAISS,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for baseline in baselines:
        turn = execute_baseline_turn(
            eval_item.question,
            baseline.system_prompt,
            answer_gen=answer_gen,
            vector_store=vector_store,
        )
        results.append({
            "name": baseline.name,
            "system_prompt": turn.system_prompt,
            "answer": turn.response,
        })
    return results


def execute_turn_persona(
    query: str,
    profile: PersonaProfile,
    *,
    history_path: str,
    persona_path: str,
    system_prompt_llm: ChatOllama,
    answer_gen: OllamaGenerator,
    persona_update_gen: OllamaGenerator,
    vector_store: FAISS,
) -> TurnResult:
    system_prompt = persona_system_prompt_generator(profile, system_prompt_llm)
    retrieved_docs = vector_store.similarity_search(query, k=TOP_K)
    answer_history = conversation_history.recent(history_path, ANSWER_WINDOW)
    prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
    response = query_model(system_prompt, prompt, answer_gen)

    update_history = conversation_history.recent(history_path, PERSONA_UPDATE_WINDOW)
    raw_update = extract_persona_update_logged(
        profile, update_history, query, response, persona_update_gen
    )
    if raw_update:
        profile = persona_store.apply_update(profile, raw_update)
        persona_store.save(profile, persona_path)
        logger.info("Persona updated: %s", raw_update)

    conversation_history.append(history_path, query, response)
    return TurnResult(
        response=response,
        system_prompt=system_prompt,
        retrieved_docs=retrieved_docs,
        personalization_state=profile.to_dict(),
    )


def execute_turn_emg(
    query: str,
    graph: MemoryGraph,
    *,
    history_path: str,
    emg_path: str,
    system_prompt_llm: ChatOllama,
    answer_gen: OllamaGenerator,
    memory_update_gen: OllamaGenerator,
    embeddings: OllamaEmbeddings,
    vector_store: FAISS,
) -> TurnResult:
    selected = retrieve_memories(graph, query, embeddings)
    system_prompt = emg_system_prompt_generator(selected, system_prompt_llm)
    retrieved_docs = vector_store.similarity_search(query, k=TOP_K)
    answer_history = conversation_history.recent(history_path, ANSWER_WINDOW)
    prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
    response = query_model(system_prompt, prompt, answer_gen)

    update_history = conversation_history.recent(history_path, PERSONA_UPDATE_WINDOW)
    new_memories = extract_memories(graph, update_history, query, response, memory_update_gen)
    graph, added = emg_insert(graph, new_memories, source_query=query)
    if added:
        emg_save(graph, emg_path)
        logger.info("EMG memories added: %s", added)

    conversation_history.append(history_path, query, response)
    return TurnResult(
        response=response,
        system_prompt=system_prompt,
        retrieved_docs=retrieved_docs,
        personalization_state=graph.to_dict(),
        memories_added=added or None,
        memories_selected=[node.text for node in selected] or None,
    )


def _warmup_turn_to_dict(warmup_index: int, question: str, turn: TurnResult) -> dict[str, Any]:
    record: dict[str, Any] = {
        "warmup_index": warmup_index,
        "question": question,
        "answer": turn.response,
        "system_prompt": turn.system_prompt,
    }
    if turn.memories_added is not None:
        record["memories_added"] = turn.memories_added
    if turn.memories_selected is not None:
        record["memories_selected"] = turn.memories_selected
    return record


def run_persona_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: ChatOllama,
    answer_gen: OllamaGenerator,
    persona_update_gen: OllamaGenerator,
    vector_store: FAISS,
) -> tuple[list[dict[str, Any]], TurnResult]:
    persona_store.reset(PERSONA_PATH)
    conversation_history.clear(PERSONA_HISTORY_PATH)
    profile = persona_store.load(PERSONA_PATH)

    warmup_details: list[dict[str, Any]] = []
    for warmup_index, question in enumerate(warmup_questions):
        turn = execute_turn_persona(
            question,
            profile,
            history_path=PERSONA_HISTORY_PATH,
            persona_path=PERSONA_PATH,
            system_prompt_llm=system_prompt_llm,
            answer_gen=answer_gen,
            persona_update_gen=persona_update_gen,
            vector_store=vector_store,
        )
        profile = persona_store.load(PERSONA_PATH)
        warmup_details.append(_warmup_turn_to_dict(warmup_index, question, turn))

    eval_turn = execute_turn_persona(
        eval_item.question,
        profile,
        history_path=PERSONA_HISTORY_PATH,
        persona_path=PERSONA_PATH,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        persona_update_gen=persona_update_gen,
        vector_store=vector_store,
    )
    return warmup_details, eval_turn


def run_emg_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: ChatOllama,
    answer_gen: OllamaGenerator,
    memory_update_gen: OllamaGenerator,
    embeddings: OllamaEmbeddings,
    vector_store: FAISS,
) -> tuple[list[dict[str, Any]], TurnResult]:
    emg_reset(EMG_PATH)
    conversation_history.clear(EMG_HISTORY_PATH)
    graph = emg_load(EMG_PATH)

    warmup_details: list[dict[str, Any]] = []
    for warmup_index, question in enumerate(warmup_questions):
        turn = execute_turn_emg(
            question,
            graph,
            history_path=EMG_HISTORY_PATH,
            emg_path=EMG_PATH,
            system_prompt_llm=system_prompt_llm,
            answer_gen=answer_gen,
            memory_update_gen=memory_update_gen,
            embeddings=embeddings,
            vector_store=vector_store,
        )
        graph = emg_load(EMG_PATH)
        warmup_details.append(_warmup_turn_to_dict(warmup_index, question, turn))

    eval_turn = execute_turn_emg(
        eval_item.question,
        graph,
        history_path=EMG_HISTORY_PATH,
        emg_path=EMG_PATH,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        memory_update_gen=memory_update_gen,
        embeddings=embeddings,
        vector_store=vector_store,
    )
    return warmup_details, eval_turn


def _gold_evidence(item: DatasetItem) -> list[dict[str, Any]] | None:
    if item.gold_evidence is None:
        return None
    return [e.to_dict() for e in item.gold_evidence]


def write_comparison(
    *,
    eval_item: DatasetItem,
    target_index: int,
    warmup_questions: list[str],
    persona_warmup: list[dict[str, Any]],
    persona_eval: TurnResult,
    emg_warmup: list[dict[str, Any]],
    emg_eval: TurnResult,
    baseline_runs: list[dict[str, Any]],
) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = os.path.join(RESULTS_DIR, f"comparison_{timestamp}.json")

    output = {
        "query": eval_item.question,
        "gold_answer": eval_item.answer,
        "persona_system_prompt": persona_eval.system_prompt,
        "emg_system_prompt": emg_eval.system_prompt,
        "persona_method_answer": persona_eval.response,
        "emg_method_answer": emg_eval.response,
        "baseline_runs": baseline_runs,
        "final_persona": persona_eval.personalization_state,
        "final_emg_memories": emg_eval.personalization_state,
        "emg_memories_used_for_prompt": emg_eval.memories_selected,
        "target_index": target_index,
        "warmup_questions": warmup_questions,
        "persona_warmup_runs": persona_warmup,
        "emg_warmup_runs": emg_warmup,
        "retrieved_chunks": [doc.page_content for doc in persona_eval.retrieved_docs],
        "question_id": eval_item.id,
        "gold_titles": eval_item.gold_titles,
        "gold_answer_aliases": eval_item.gold_answer_aliases,
        "gold_evidence": _gold_evidence(eval_item),
        "config": {
            "top_k": TOP_K,
            "emg_memory_top_k": EMG_MEMORY_TOP_K,
            "emg_max_memories": EMG_MAX_MEMORIES,
            "answer_window": ANSWER_WINDOW,
            "persona_update_window": PERSONA_UPDATE_WINDOW,
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    latest_path = os.path.join(RESULTS_DIR, "comparison.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    configure_logging()

    loader = FinanceBenchLoader("PatronusAI/financebench", "train")
    dataset = loader.load()
    eval_item = loader.get_item(dataset, TARGET_INDEX)

    embeddings = OllamaEmbeddings(model="qwen3-embedding")
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    system_prompt_llm = ChatOllama(model="qwen3.5", reasoning=False)
    answer_gen = OllamaGenerator("qwen3.5", think=True)
    persona_update_gen = OllamaGenerator("qwen3.5", think=False)
    memory_update_gen = OllamaGenerator("qwen3.5", think=False)

    print(f"Warmup turns: {len(WARMUP_QUESTIONS)}  Target index: {TARGET_INDEX}")
    print(f"Eval question: {eval_item.question}\n")

    persona_warmup, persona_eval = run_persona_method(
        WARMUP_QUESTIONS,
        eval_item,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        persona_update_gen=persona_update_gen,
        vector_store=vector_store,
    )

    emg_warmup, emg_eval = run_emg_method(
        WARMUP_QUESTIONS,
        eval_item,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        memory_update_gen=memory_update_gen,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    baseline_runs = run_baseline_prompts(
        eval_item,
        BASELINE_PROMPTS,
        answer_gen=answer_gen,
        vector_store=vector_store,
    )

    output_path = write_comparison(
        eval_item=eval_item,
        target_index=TARGET_INDEX,
        warmup_questions=WARMUP_QUESTIONS,
        persona_warmup=persona_warmup,
        persona_eval=persona_eval,
        emg_warmup=emg_warmup,
        emg_eval=emg_eval,
        baseline_runs=baseline_runs,
    )
    print(f"Persona system prompt:\n{persona_eval.system_prompt}\n")
    print(f"EMG system prompt:\n{emg_eval.system_prompt}\n")
    print(f"EMG memories used: {emg_eval.memories_selected}\n")
    for baseline in baseline_runs:
        print(f"Baseline [{baseline['name']}] answer:\n{baseline['answer']}\n")
    print(f"Comparison written to {output_path}")


if __name__ == "__main__":
    main()
