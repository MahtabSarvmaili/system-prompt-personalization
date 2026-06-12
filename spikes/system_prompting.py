"""Spike for comparing system-prompt personalization methods without Hydra.

Methods:
- **persona**: structured PersonaProfile + LLM-generated system prompt (PersonaRAG-style)
- **persona_refined**: persona draft prompt + LLM refinement pass using RAG best practices
- **emg**: editable memory graph + embedding retrieval + LLM-generated system prompt (EMG-RAG v0)
- **mem0g**: entity–relation graph (Mem0g-style) + merge/conflict handling + subgraph retrieval
- **history**: conversation history only — LLM infers preferences when crafting the system prompt (no persona file)
- **baselines**: fixed system prompts (generic, finance report, silly) on the same eval question

Use --vllm run with a local vLLM server for faster generation and better error handling (e.g. thinking mode fallback).
"""

from __future__ import annotations

import argparse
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
from generation.base_generator import BaseGenerator
from generation.ollama_generator import OllamaGenerator
from generation.prompt_builder import build_personalized_prompt
from generation.vllm_generator import VllmGenerator
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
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
PERSONA_REFINED_PATH = f"{PROTOTYPE_DIR}/persona_refined.json"
PERSONA_REFINED_HISTORY_PATH = f"{PROTOTYPE_DIR}/history_persona_refined.jsonl"
EMG_DIR = "./spikes/emg"
EMG_PATH = f"{EMG_DIR}/emg.json"
EMG_HISTORY_PATH = f"{EMG_DIR}/history.jsonl"
MEM0G_DIR = "./spikes/mem0g"
MEM0G_PATH = f"{MEM0G_DIR}/graph.json"
MEM0G_HISTORY_PATH = f"{MEM0G_DIR}/history.jsonl"
HISTORY_DIR = "./spikes/history"
HISTORY_PATH = f"{HISTORY_DIR}/history.jsonl"

RESULTS_DIR = "./spikes/results"
VECTOR_STORE_PATH = "./indexes/faiss/financebench/base_rag"

PERSONA_UPDATE_WINDOW = 5
ANSWER_WINDOW = 3
TOP_K = 3
EMG_MEMORY_TOP_K = 5
EMG_MAX_MEMORIES = 20
MEM0G_TRIPLET_TOP_K = 5
MEM0G_MAX_TRIPLETS = 30
MEM0G_ENTITY_MERGE_THRESHOLD = 0.85
MEM0G_USER_ENTITY_NAME = "user"
HISTORY_SYSTEM_PROMPT_WINDOW = 5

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
# Persona-refined system prompt (draft + RAG best-practices refinement)
# ---------------------------------------------------------------------------

_PERSONA_REFINEMENT_PROMPT_TEMPLATE = """\
You are an expert at crafting system prompts for Retrieval-Augmented Generation (RAG) assistants.

## User Persona
{persona_summary}

## Draft System Prompt
{draft_system_prompt}

## RAG System Prompt Best Practices
- Instruct the model to ground answers strictly in the provided retrieved context.
- Tell the model to admit when context is insufficient rather than hallucinating.
- Keep the prompt concise (2-5 sentences); avoid redundant or conflicting instructions.
- Separate role/personalization from retrieval rules clearly.
- Match tone, depth, and expertise level to the user persona.
- Do not add instructions that contradict the user's stated preferences.
- Avoid vague platitudes; every sentence should be actionable for the downstream model.

## Task
Rewrite the draft system prompt into an improved final version that:
1. Preserves all user-specific personalization from the persona.
2. Applies the RAG best practices above.
3. Removes vagueness, redundancy, or contradictions.

Return ONLY the improved system prompt text, with no preamble or quotes.
"""

# ---------------------------------------------------------------------------
# History-inferred system prompt (no persisted persona)
# ---------------------------------------------------------------------------

_HISTORY_BUILDER_PROMPT_TEMPLATE = """\
You are a system prompt engineer. Your task is to write a concise system prompt for a \
RAG (Retrieval-Augmented Generation) assistant tailored to the specific user, based solely \
on their past conversation with the assistant below.

## Conversation History
{history_block}

## Instructions
Infer the user's professional context, expertise level, tone preferences, depth of \
explanation, and goals from what they said and how they interacted. Then write a system \
prompt (2-4 sentences) that instructs the RAG assistant to:
1. Match the user's apparent expertise level and professional background.
2. Use the user's preferred tone and depth of explanation.
3. Focus on the user's stated goals where relevant.
4. Answer accurately from the provided context.

Do NOT invent preferences that are not supported by the conversation history.
Return ONLY the system prompt text, with no preamble or quotes.
"""


def history_system_prompt_generator(
    recent_turns: list[dict[str, Any]],
    generator: BaseGenerator,
) -> str:
    """Build a system prompt by inferring user preferences from conversation history."""
    if not recent_turns:
        return _GENERIC_SYSTEM_PROMPT

    history_block = _format_history_block(recent_turns)
    prompt = _HISTORY_BUILDER_PROMPT_TEMPLATE.format(history_block=history_block)
    try:
        system_prompt = generator.invoke(prompt).content.strip()
        return system_prompt or _GENERIC_SYSTEM_PROMPT
    except Exception:
        logger.warning("History-based system prompt generation failed.", exc_info=True)
        return _GENERIC_SYSTEM_PROMPT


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
    generator: BaseGenerator,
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
    generator: BaseGenerator,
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
    generator: BaseGenerator,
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
# Mem0g knowledge graph (entity merge, triplet storage, conflict invalidation)
# ---------------------------------------------------------------------------

_MEM0G_EXTRACTION_PROMPT = """\
You are a knowledge-graph extraction assistant for a personalized RAG system. \
Extract entities and relationship triplets about the user's professional context and \
RAG usage preferences from the conversation below.

## Existing Graph
{graph_block}

## Recent Conversation History
{history_block}

## Latest Turn
User: {query}
Assistant: {response}

## Instructions
- Extract entities as short canonical phrases (e.g. "user", "formal tone", "balance sheet analysis").
- Always include "user" as an entity when the user states preferences about themselves.
- Extract relationship triplets: source, relation, destination.
- Use snake_case relation labels (e.g. prefers_tone, focuses_on, has_role, has_goal).
- Return only NEW triplets not already captured in the existing graph.
- Do NOT include demographic or non-professional personal facts.
- If nothing new can be inferred, return empty lists.

Return ONLY a JSON object with this shape:
{{"entities": ["user", "formal tone"], "triplets": [{{"source": "user", "relation": "prefers_tone", "destination": "formal tone"}}]}}
"""

_MEM0G_BUILDER_PROMPT_TEMPLATE = """\
You are a system prompt engineer. Write a concise system prompt for a \
RAG assistant tailored to the user, based on the following retrieved knowledge-graph context.

## Retrieved Graph Context
{graph_block}

## Instructions
Write a system prompt (2-4 sentences) that instructs the RAG assistant to:
1. Match the user's apparent expertise level and professional background.
2. Use the user's preferred tone and depth of explanation.
3. Focus on the user's stated goals where relevant.
4. Answer accurately from the provided context.

Return ONLY the system prompt text, with no preamble or quotes.
"""


@dataclass
class EntityNode:
    id: str
    name: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityNode:
        return cls(id=data["id"], name=data["name"], created_at=data["created_at"])


@dataclass
class Triplet:
    id: str
    source_id: str
    relation: str
    dest_id: str
    created_at: str
    source_query: str
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Triplet:
        return cls(
            id=data["id"],
            source_id=data["source_id"],
            relation=data["relation"],
            dest_id=data["dest_id"],
            created_at=data["created_at"],
            source_query=data.get("source_query", ""),
            valid=data.get("valid", True),
        )


@dataclass
class KnowledgeGraph:
    entities: list[EntityNode] = field(default_factory=list)
    triplets: list[Triplet] = field(default_factory=list)
    next_entity_id: int = 1
    next_triplet_id: int = 1

    def is_empty(self) -> bool:
        return not self.triplets

    def entity_by_id(self, entity_id: str) -> EntityNode | None:
        return next((e for e in self.entities if e.id == entity_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "triplets": [t.to_dict() for t in self.triplets],
            "next_entity_id": self.next_entity_id,
            "next_triplet_id": self.next_triplet_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnowledgeGraph:
        return cls(
            entities=[EntityNode.from_dict(e) for e in data.get("entities", [])],
            triplets=[Triplet.from_dict(t) for t in data.get("triplets", [])],
            next_entity_id=data.get("next_entity_id", 1),
            next_triplet_id=data.get("next_triplet_id", 1),
        )

    def summary_block(self) -> str:
        if not self.triplets:
            return "(no graph triplets stored yet)"
        lines: list[str] = []
        for triplet in self.triplets:
            if not triplet.valid:
                continue
            source = self.entity_by_id(triplet.source_id)
            dest = self.entity_by_id(triplet.dest_id)
            if source and dest:
                lines.append(f"- ({source.name}) --[{triplet.relation}]--> ({dest.name})")
        return "\n".join(lines) if lines else "(no valid graph triplets)"


def mem0g_load(path: str) -> KnowledgeGraph:
    if not os.path.exists(path):
        return _mem0g_empty_graph()
    try:
        with open(path, encoding="utf-8") as f:
            return KnowledgeGraph.from_dict(json.load(f))
    except Exception:
        return _mem0g_empty_graph()


def _mem0g_empty_graph() -> KnowledgeGraph:
    now = datetime.now(timezone.utc).isoformat()
    user = EntityNode(id="e1", name=MEM0G_USER_ENTITY_NAME, created_at=now)
    return KnowledgeGraph(entities=[user], triplets=[], next_entity_id=2, next_triplet_id=1)


def mem0g_save(graph: KnowledgeGraph, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph.to_dict(), f, indent=2, ensure_ascii=False)


def mem0g_reset(path: str) -> None:
    mem0g_save(_mem0g_empty_graph(), path)


def _triplet_text(graph: KnowledgeGraph, triplet: Triplet) -> str:
    source = graph.entity_by_id(triplet.source_id)
    dest = graph.entity_by_id(triplet.dest_id)
    if not source or not dest:
        return ""
    return f"{source.name} {triplet.relation} {dest.name}"


def _find_or_create_entity(
    graph: KnowledgeGraph,
    name: str,
    embeddings: OllamaEmbeddings,
    *,
    merge_threshold: float = MEM0G_ENTITY_MERGE_THRESHOLD,
) -> tuple[KnowledgeGraph, EntityNode, bool]:
    """Return (graph, entity, created). Merge by embedding similarity when close enough."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Entity name must be non-empty.")

    key = cleaned.lower()
    for entity in graph.entities:
        if entity.name.lower() == key:
            return graph, entity, False

    name_vec = embeddings.embed_query(cleaned)
    best_score = 0.0
    best_entity: EntityNode | None = None
    for entity in graph.entities:
        score = _cosine_similarity(name_vec, embeddings.embed_query(entity.name))
        if score > best_score:
            best_score = score
            best_entity = entity

    if best_entity is not None and best_score >= merge_threshold:
        logger.debug(
            "Merged entity %r into existing %r (score=%.3f).",
            cleaned,
            best_entity.name,
            best_score,
        )
        return graph, best_entity, False

    entity = EntityNode(
        id=f"e{graph.next_entity_id}",
        name=cleaned,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    graph.next_entity_id += 1
    graph.entities.append(entity)
    return graph, entity, True


def _parse_mem0g_extraction(raw: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
    entities = raw.get("entities", [])
    triplets = raw.get("triplets", [])
    entity_names = [str(e).strip() for e in entities if str(e).strip()] if isinstance(entities, list) else []
    parsed_triplets: list[dict[str, str]] = []
    if isinstance(triplets, list):
        for item in triplets:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            relation = str(item.get("relation", "")).strip()
            dest = str(item.get("destination", item.get("dest", ""))).strip()
            if source and relation and dest:
                parsed_triplets.append({
                    "source": source,
                    "relation": relation,
                    "destination": dest,
                })
    return entity_names, parsed_triplets


def extract_mem0g_triplets(
    graph: KnowledgeGraph,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: BaseGenerator,
) -> tuple[list[str], list[dict[str, str]]]:
    prompt = _MEM0G_EXTRACTION_PROMPT.format(
        graph_block=graph.summary_block(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("Mem0g extraction LLM call failed; skipping update.", exc_info=True)
        return [], []

    logger.info("Mem0g extractor raw response:\n%s", raw)

    try:
        parsed = _parse_emg_extractor_response(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse Mem0g extraction JSON; skipping update.\nRaw response: %s",
            raw[:500],
        )
        return [], []

    if not isinstance(parsed, dict):
        logger.info("Mem0g extractor returned non-object JSON; skipping update.")
        return [], []

    entity_names, triplets = _parse_mem0g_extraction(parsed)
    if not entity_names and not triplets:
        logger.info("Mem0g extractor returned no new graph data.")
    return entity_names, triplets


def _existing_triplet_keys(graph: KnowledgeGraph) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for triplet in graph.triplets:
        if not triplet.valid:
            continue
        source = graph.entity_by_id(triplet.source_id)
        dest = graph.entity_by_id(triplet.dest_id)
        if source and dest:
            keys.add((source.name.lower(), triplet.relation.lower(), dest.name.lower()))
    return keys


def _invalidate_conflicting_triplets(
    graph: KnowledgeGraph,
    new_triplet: Triplet,
) -> list[str]:
    """Invalidate prior triplets with same (source, relation) but different destination."""
    invalidated: list[str] = []
    for triplet in graph.triplets:
        if not triplet.valid or triplet.id == new_triplet.id:
            continue
        if triplet.source_id == new_triplet.source_id and triplet.relation == new_triplet.relation:
            if triplet.dest_id != new_triplet.dest_id:
                triplet.valid = False
                invalidated.append(triplet.id)
    return invalidated


def mem0g_add_triplets(
    graph: KnowledgeGraph,
    entity_names: list[str],
    raw_triplets: list[dict[str, str]],
    *,
    source_query: str,
    embeddings: OllamaEmbeddings,
    max_triplets: int = MEM0G_MAX_TRIPLETS,
) -> tuple[KnowledgeGraph, list[str], list[str]]:
    """Merge entities, insert triplets, and invalidate conflicting edges."""
    added: list[str] = []
    invalidated: list[str] = []
    existing_keys = _existing_triplet_keys(graph)

    for name in entity_names:
        graph, _, _ = _find_or_create_entity(graph, name, embeddings)

    for raw in raw_triplets:
        graph, source_entity, _ = _find_or_create_entity(graph, raw["source"], embeddings)
        graph, dest_entity, _ = _find_or_create_entity(graph, raw["destination"], embeddings)
        key = (source_entity.name.lower(), raw["relation"].lower(), dest_entity.name.lower())
        if key in existing_keys:
            continue

        triplet = Triplet(
            id=f"t{graph.next_triplet_id}",
            source_id=source_entity.id,
            relation=raw["relation"],
            dest_id=dest_entity.id,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_query=source_query,
            valid=True,
        )
        graph.next_triplet_id += 1
        graph.triplets.append(triplet)
        existing_keys.add(key)
        added.append(_triplet_text(graph, triplet))
        invalidated.extend(_invalidate_conflicting_triplets(graph, triplet))

    valid_triplets = [t for t in graph.triplets if t.valid]
    if len(valid_triplets) > max_triplets:
        drop_count = len(valid_triplets) - max_triplets
        for triplet in graph.triplets:
            if drop_count <= 0:
                break
            if triplet.valid:
                triplet.valid = False
                invalidated.append(triplet.id)
                drop_count -= 1

    return graph, added, invalidated


def retrieve_mem0g_subgraph(
    graph: KnowledgeGraph,
    query: str,
    embeddings: OllamaEmbeddings,
    *,
    top_k: int = MEM0G_TRIPLET_TOP_K,
) -> tuple[list[Triplet], list[Triplet]]:
    """Return (seed triplets, expanded subgraph including 1-hop neighbors)."""
    valid = [t for t in graph.triplets if t.valid]
    if not valid:
        return [], []

    query_vec = embeddings.embed_query(query)
    scored = [
        (_cosine_similarity(query_vec, embeddings.embed_query(_triplet_text(graph, t))), t)
        for t in valid
        if _triplet_text(graph, t)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    seed = [t for score, t in scored[:top_k] if score > 0]

    entity_ids: set[str] = set()
    for triplet in seed:
        entity_ids.add(triplet.source_id)
        entity_ids.add(triplet.dest_id)

    expanded: list[Triplet] = []
    seen: set[str] = set()
    for triplet in valid:
        if triplet.source_id in entity_ids or triplet.dest_id in entity_ids:
            if triplet.id not in seen:
                expanded.append(triplet)
                seen.add(triplet.id)

    return seed, expanded


def format_mem0g_subgraph(graph: KnowledgeGraph, triplets: list[Triplet]) -> str:
    if not triplets:
        return ""
    lines: list[str] = []
    for triplet in triplets:
        text = _triplet_text(graph, triplet)
        if text:
            lines.append(f"- ({text})")
    return "\n".join(lines)


def mem0g_system_prompt_generator(
    graph: KnowledgeGraph,
    triplets: list[Triplet],
    generator: BaseGenerator,
) -> str:
    if not triplets:
        return _GENERIC_SYSTEM_PROMPT

    graph_block = format_mem0g_subgraph(graph, triplets)
    prompt = _MEM0G_BUILDER_PROMPT_TEMPLATE.format(graph_block=graph_block)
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
    system_prompt_draft: str | None = None
    memories_added: list[str] | None = None
    memories_selected: list[str] | None = None
    triplets_added: list[str] | None = None
    triplets_selected: list[str] | None = None
    triplets_invalidated: list[str] | None = None


def persona_system_prompt_generator(profile: PersonaProfile, generator: BaseGenerator) -> str:
    if profile.is_empty():
        return _GENERIC_SYSTEM_PROMPT

    prompt = _BUILDER_PROMPT_TEMPLATE.format(persona_summary=profile.to_prompt_summary())
    try:
        system_prompt = generator.invoke(prompt).content.strip()
        return system_prompt or _GENERIC_SYSTEM_PROMPT
    except Exception:
        return _GENERIC_SYSTEM_PROMPT


def refine_persona_system_prompt(
    draft: str,
    profile: PersonaProfile,
    generator: BaseGenerator,
) -> str:
    """Improve a draft persona system prompt using RAG best-practice guidance."""
    if profile.is_empty() or draft == _GENERIC_SYSTEM_PROMPT:
        return draft

    prompt = _PERSONA_REFINEMENT_PROMPT_TEMPLATE.format(
        persona_summary=profile.to_prompt_summary(),
        draft_system_prompt=draft,
    )
    try:
        refined = generator.invoke(prompt).content.strip()
        if not refined:
            logger.warning("Persona refinement returned empty string; using draft.")
            return draft
        logger.info("Persona refined system prompt:\n%s", refined)
        return refined
    except Exception:
        logger.warning("Persona system prompt refinement failed; using draft.", exc_info=True)
        return draft


def query_model(system_prompt: str, query: str, generator: BaseGenerator) -> str:
    return generator.generate(query, system_prompt=system_prompt).strip()


def execute_baseline_turn(
    query: str,
    system_prompt: str,
    *,
    answer_gen: BaseGenerator,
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
    answer_gen: BaseGenerator,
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
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    persona_update_gen: BaseGenerator,
    vector_store: FAISS,
    refine_system_prompt: bool = False,
) -> TurnResult:
    draft_prompt = persona_system_prompt_generator(profile, system_prompt_llm)
    system_prompt = (
        refine_persona_system_prompt(draft_prompt, profile, system_prompt_llm)
        if refine_system_prompt
        else draft_prompt
    )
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
        system_prompt_draft=draft_prompt if refine_system_prompt else None,
    )


def execute_turn_emg(
    query: str,
    graph: MemoryGraph,
    *,
    history_path: str,
    emg_path: str,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    memory_update_gen: BaseGenerator,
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
    if turn.system_prompt_draft is not None:
        record["system_prompt_draft"] = turn.system_prompt_draft
    if turn.memories_added is not None:
        record["memories_added"] = turn.memories_added
    if turn.memories_selected is not None:
        record["memories_selected"] = turn.memories_selected
    if turn.triplets_added is not None:
        record["triplets_added"] = turn.triplets_added
    if turn.triplets_selected is not None:
        record["triplets_selected"] = turn.triplets_selected
    if turn.triplets_invalidated is not None:
        record["triplets_invalidated"] = turn.triplets_invalidated
    return record


def execute_turn_mem0g(
    query: str,
    graph: KnowledgeGraph,
    *,
    history_path: str,
    mem0g_path: str,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    memory_update_gen: BaseGenerator,
    embeddings: OllamaEmbeddings,
    vector_store: FAISS,
) -> TurnResult:
    _seed, subgraph = retrieve_mem0g_subgraph(graph, query, embeddings)
    system_prompt = mem0g_system_prompt_generator(graph, subgraph, system_prompt_llm)
    retrieved_docs = vector_store.similarity_search(query, k=TOP_K)
    answer_history = conversation_history.recent(history_path, ANSWER_WINDOW)
    prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
    response = query_model(system_prompt, prompt, answer_gen)

    update_history = conversation_history.recent(history_path, PERSONA_UPDATE_WINDOW)
    entity_names, raw_triplets = extract_mem0g_triplets(
        graph, update_history, query, response, memory_update_gen
    )
    graph, added, invalidated = mem0g_add_triplets(
        graph,
        entity_names,
        raw_triplets,
        source_query=query,
        embeddings=embeddings,
    )
    if added or invalidated:
        mem0g_save(graph, mem0g_path)
        if added:
            logger.info("Mem0g triplets added: %s", added)
        if invalidated:
            logger.info("Mem0g triplets invalidated: %s", invalidated)

    conversation_history.append(history_path, query, response)
    selected_text = [_triplet_text(graph, t) for t in _seed if _triplet_text(graph, t)]
    return TurnResult(
        response=response,
        system_prompt=system_prompt,
        retrieved_docs=retrieved_docs,
        personalization_state=graph.to_dict(),
        triplets_added=added or None,
        triplets_selected=selected_text or None,
        triplets_invalidated=invalidated or None,
    )


def run_persona_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    persona_update_gen: BaseGenerator,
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


def run_persona_refined_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    persona_update_gen: BaseGenerator,
    vector_store: FAISS,
) -> tuple[list[dict[str, Any]], TurnResult]:
    persona_store.reset(PERSONA_REFINED_PATH)
    conversation_history.clear(PERSONA_REFINED_HISTORY_PATH)
    profile = persona_store.load(PERSONA_REFINED_PATH)

    warmup_details: list[dict[str, Any]] = []
    for warmup_index, question in enumerate(warmup_questions):
        turn = execute_turn_persona(
            question,
            profile,
            history_path=PERSONA_REFINED_HISTORY_PATH,
            persona_path=PERSONA_REFINED_PATH,
            system_prompt_llm=system_prompt_llm,
            answer_gen=answer_gen,
            persona_update_gen=persona_update_gen,
            vector_store=vector_store,
            refine_system_prompt=True,
        )
        profile = persona_store.load(PERSONA_REFINED_PATH)
        warmup_details.append(_warmup_turn_to_dict(warmup_index, question, turn))

    eval_turn = execute_turn_persona(
        eval_item.question,
        profile,
        history_path=PERSONA_REFINED_HISTORY_PATH,
        persona_path=PERSONA_REFINED_PATH,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        persona_update_gen=persona_update_gen,
        vector_store=vector_store,
        refine_system_prompt=True,
    )
    return warmup_details, eval_turn


def run_emg_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    memory_update_gen: BaseGenerator,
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


def run_mem0g_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    memory_update_gen: BaseGenerator,
    embeddings: OllamaEmbeddings,
    vector_store: FAISS,
) -> tuple[list[dict[str, Any]], TurnResult]:
    mem0g_reset(MEM0G_PATH)
    conversation_history.clear(MEM0G_HISTORY_PATH)
    graph = mem0g_load(MEM0G_PATH)

    warmup_details: list[dict[str, Any]] = []
    for warmup_index, question in enumerate(warmup_questions):
        turn = execute_turn_mem0g(
            question,
            graph,
            history_path=MEM0G_HISTORY_PATH,
            mem0g_path=MEM0G_PATH,
            system_prompt_llm=system_prompt_llm,
            answer_gen=answer_gen,
            memory_update_gen=memory_update_gen,
            embeddings=embeddings,
            vector_store=vector_store,
        )
        graph = mem0g_load(MEM0G_PATH)
        warmup_details.append(_warmup_turn_to_dict(warmup_index, question, turn))

    eval_turn = execute_turn_mem0g(
        eval_item.question,
        graph,
        history_path=MEM0G_HISTORY_PATH,
        mem0g_path=MEM0G_PATH,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        memory_update_gen=memory_update_gen,
        embeddings=embeddings,
        vector_store=vector_store,
    )
    return warmup_details, eval_turn


def execute_turn_history(
    query: str,
    *,
    history_path: str,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    vector_store: FAISS,
) -> TurnResult:
    """Run one turn using conversation history only — no persona file or memory graph."""
    history_for_prompt = conversation_history.recent(
        history_path, HISTORY_SYSTEM_PROMPT_WINDOW
    )
    system_prompt = history_system_prompt_generator(history_for_prompt, system_prompt_llm)
    retrieved_docs = vector_store.similarity_search(query, k=TOP_K)
    answer_history = conversation_history.recent(history_path, ANSWER_WINDOW)
    prompt = build_personalized_prompt(query, retrieved_docs, answer_history)
    response = query_model(system_prompt, prompt, answer_gen)
    conversation_history.append(history_path, query, response)
    return TurnResult(
        response=response,
        system_prompt=system_prompt,
        retrieved_docs=retrieved_docs,
        personalization_state={
            "history_turn_count": len(history_for_prompt),
            "history_used_for_prompt": [
                {"query": t.get("query", ""), "response": t.get("response", "")}
                for t in history_for_prompt
            ],
        },
    )


def run_history_method(
    warmup_questions: list[str],
    eval_item: DatasetItem,
    *,
    system_prompt_llm: BaseGenerator,
    answer_gen: BaseGenerator,
    vector_store: FAISS,
) -> tuple[list[dict[str, Any]], TurnResult]:
    conversation_history.clear(HISTORY_PATH)
    warmup_details: list[dict[str, Any]] = []
    for warmup_index, question in enumerate(warmup_questions):
        turn = execute_turn_history(
            question,
            history_path=HISTORY_PATH,
            system_prompt_llm=system_prompt_llm,
            answer_gen=answer_gen,
            vector_store=vector_store,
        )
        warmup_details.append(_warmup_turn_to_dict(warmup_index, question, turn))

    eval_turn = execute_turn_history(
        eval_item.question,
        history_path=HISTORY_PATH,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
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
    persona_refined_warmup: list[dict[str, Any]],
    persona_refined_eval: TurnResult,
    emg_warmup: list[dict[str, Any]],
    emg_eval: TurnResult,
    mem0g_warmup: list[dict[str, Any]],
    mem0g_eval: TurnResult,
    history_warmup: list[dict[str, Any]],
    history_eval: TurnResult,
    baseline_runs: list[dict[str, Any]],
) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = os.path.join(RESULTS_DIR, f"comparison_{timestamp}.json")

    output = {
        "query": eval_item.question,
        "gold_answer": eval_item.answer,
        "persona_system_prompt": persona_eval.system_prompt,
        "persona_refined_system_prompt": persona_refined_eval.system_prompt,
        "persona_refined_draft_system_prompt": persona_refined_eval.system_prompt_draft,
        "emg_system_prompt": emg_eval.system_prompt,
        "mem0g_system_prompt": mem0g_eval.system_prompt,
        "history_system_prompt": history_eval.system_prompt,
        "persona_method_answer": persona_eval.response,
        "persona_refined_method_answer": persona_refined_eval.response,
        "emg_method_answer": emg_eval.response,
        "mem0g_method_answer": mem0g_eval.response,
        "history_method_answer": history_eval.response,
        "baseline_runs": baseline_runs,
        "final_persona": persona_eval.personalization_state,
        "final_persona_refined": persona_refined_eval.personalization_state,
        "final_emg_memories": emg_eval.personalization_state,
        "final_mem0g_graph": mem0g_eval.personalization_state,
        "emg_memories_used_for_prompt": emg_eval.memories_selected,
        "mem0g_triplets_used_for_prompt": mem0g_eval.triplets_selected,
        "history_used_for_prompt": history_eval.personalization_state.get(
            "history_used_for_prompt"
        ),
        "target_index": target_index,
        "warmup_questions": warmup_questions,
        "persona_warmup_runs": persona_warmup,
        "persona_refined_warmup_runs": persona_refined_warmup,
        "emg_warmup_runs": emg_warmup,
        "mem0g_warmup_runs": mem0g_warmup,
        "history_warmup_runs": history_warmup,
        "retrieved_chunks": [doc.page_content for doc in persona_eval.retrieved_docs],
        "question_id": eval_item.id,
        "gold_titles": eval_item.gold_titles,
        "gold_answer_aliases": eval_item.gold_answer_aliases,
        "gold_evidence": _gold_evidence(eval_item),
        "config": {
            "top_k": TOP_K,
            "emg_memory_top_k": EMG_MEMORY_TOP_K,
            "emg_max_memories": EMG_MAX_MEMORIES,
            "mem0g_triplet_top_k": MEM0G_TRIPLET_TOP_K,
            "mem0g_max_triplets": MEM0G_MAX_TRIPLETS,
            "mem0g_entity_merge_threshold": MEM0G_ENTITY_MERGE_THRESHOLD,
            "answer_window": ANSWER_WINDOW,
            "persona_update_window": PERSONA_UPDATE_WINDOW,
            "history_system_prompt_window": HISTORY_SYSTEM_PROMPT_WINDOW,
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    latest_path = os.path.join(RESULTS_DIR, "comparison.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output_path


@dataclass(frozen=True)
class LlmBackends:
    system_prompt_llm: BaseGenerator
    answer_gen: BaseGenerator
    persona_update_gen: BaseGenerator
    memory_update_gen: BaseGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare system-prompt personalization methods on FinanceBench.",
    )
    parser.add_argument(
        "--vllm",
        action="store_true",
        help=(
            "Use Qwen3.5-4B via vLLM REST API instead of Ollama for LLM calls "
            "(embeddings still use Ollama)."
        ),
    )
    parser.add_argument(
        "--vllm-base-url",
        default="http://localhost:8000",
        help="vLLM server root URL (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--vllm-model",
        default="Qwen/Qwen3.5-4B",
        help="Model name as registered with the vLLM server (default: Qwen/Qwen3.5-4B).",
    )
    return parser.parse_args()


def create_llm_backends(args: argparse.Namespace) -> LlmBackends:
    if args.vllm:
        logger.info(
            "Using vLLM backend: model=%s base_url=%s",
            args.vllm_model,
            args.vllm_base_url,
        )
        common = {"model_name": args.vllm_model, "base_url": args.vllm_base_url}
        return LlmBackends(
            system_prompt_llm=VllmGenerator(**common, think=False),
            answer_gen=VllmGenerator(**common, think=True),
            persona_update_gen=VllmGenerator(**common, think=False),
            memory_update_gen=VllmGenerator(**common, think=False),
        )

    logger.info("Using Ollama backend: model=qwen3.5")
    return LlmBackends(
        system_prompt_llm=OllamaGenerator("qwen3.5", think=False),
        answer_gen=OllamaGenerator("qwen3.5", think=True),
        persona_update_gen=OllamaGenerator("qwen3.5", think=False),
        memory_update_gen=OllamaGenerator("qwen3.5", think=False),
    )


def main() -> None:
    args = parse_args()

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

    llms = create_llm_backends(args)
    system_prompt_llm = llms.system_prompt_llm
    answer_gen = llms.answer_gen
    persona_update_gen = llms.persona_update_gen
    memory_update_gen = llms.memory_update_gen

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

    persona_refined_warmup, persona_refined_eval = run_persona_refined_method(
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

    mem0g_warmup, mem0g_eval = run_mem0g_method(
        WARMUP_QUESTIONS,
        eval_item,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
        memory_update_gen=memory_update_gen,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    history_warmup, history_eval = run_history_method(
        WARMUP_QUESTIONS,
        eval_item,
        system_prompt_llm=system_prompt_llm,
        answer_gen=answer_gen,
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
        persona_refined_warmup=persona_refined_warmup,
        persona_refined_eval=persona_refined_eval,
        emg_warmup=emg_warmup,
        emg_eval=emg_eval,
        mem0g_warmup=mem0g_warmup,
        mem0g_eval=mem0g_eval,
        history_warmup=history_warmup,
        history_eval=history_eval,
        baseline_runs=baseline_runs,
    )
    print(f"Persona system prompt:\n{persona_eval.system_prompt}\n")
    print(f"Persona refined draft:\n{persona_refined_eval.system_prompt_draft}\n")
    print(f"Persona refined system prompt:\n{persona_refined_eval.system_prompt}\n")
    print(f"EMG system prompt:\n{emg_eval.system_prompt}\n")
    print(f"EMG memories used: {emg_eval.memories_selected}\n")
    print(f"Mem0g system prompt:\n{mem0g_eval.system_prompt}\n")
    print(f"Mem0g triplets used: {mem0g_eval.triplets_selected}\n")
    print(f"History system prompt:\n{history_eval.system_prompt}\n")
    print(f"History turns used for prompt: {history_eval.personalization_state.get('history_turn_count')}\n")
    for baseline in baseline_runs:
        print(f"Baseline [{baseline['name']}] answer:\n{baseline['answer']}\n")
    print(f"Comparison written to {output_path}")


if __name__ == "__main__":
    main()
