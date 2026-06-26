"""Simple EMG- and Mem0g-inspired persona extraction for spike experiments."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Generator(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str: ...


EMG_MAX_MEMORIES = 20
EMG_UPDATE_WINDOW = 5
MEM0G_MAX_TRIPLETS = 30
MEM0G_UPDATE_WINDOW = 5
MEM0G_USER_ENTITY_NAME = "user"


_EMG_INCREMENTAL_EXTRACTION_PROMPT = """\
You are a memory extraction assistant for a personalized assistant.

## Existing Memories
{memory_block}

## Recent Conversation History
{history_block}

## Latest Turn
User: {query}
Assistant: {response}

## Task
Extract NEW short, atomic memory statements about the user that can be inferred from \
the latest turn or recent history.

Focus on durable signals such as:
- Professional role, seniority, or domain (e.g. small business owner, employer, student)
- Goals and priorities that recur or are clearly stated
- Expertise level and topical interests evident from how they ask questions
- Communication preferences (tone, depth, format) when supported by evidence
- Assistant or RAG usage preferences when present

Rules:
- Return only NEW information not already captured in existing memories.
- Each memory should be one concise sentence about the user.
- User messages are primary evidence; assistant messages provide supporting context.
- It is acceptable to infer role or domain focus from how the user frames questions, \
even in a single turn, when the framing is explicit (e.g. "as an employer", \
"launching a small business").
- Do NOT treat every factual question as a one-off request if it reveals stable \
user context such as role, domain, or goals.
- Do NOT include names, demographics, sensitive traits, secrets, or unrelated personal facts.
- If nothing new can be inferred, return an empty list.
- Do not use smart quotes or formatting in your response.

Return ONLY JSON:
{{"memories": ["memory one", "memory two"]}}
"""


_MEM0G_EXTRACTION_PROMPT = """\
You are building a lightweight entity-relation graph for a personalized assistant.

## Conversation Evidence
{history_block}

## Task
Extract durable entities and relationship triplets about the user's professional
context, goals, expertise, workflow habits, communication preferences, and
RAG/assistant usage preferences.

Rules:
- Use short canonical entity phrases, such as "user", "concise answers",
  "balance sheet analysis", or "professional tone".
- Always include "user" as an entity when a triplet describes the user.
- Use snake_case relation labels, such as prefers_tone, prefers_depth,
  focuses_on, has_goal, has_role, works_with, or values.
- Do not include names, timezones, demographics, sensitive traits, secrets,
  unrelated personal facts, temporary tasks, or one-off requests.
- Deduplicate overlapping triplets.
- If no useful durable graph facts are supported, return empty lists.
- Do not use smart quotes or formatting in your response.

Return ONLY JSON:
{{
  "entities": ["user", "concise answers"],
  "triplets": [
    {{"source": "user", "relation": "prefers_depth", "destination": "concise answers"}}
  ]
}}
"""


_MEM0G_INCREMENTAL_EXTRACTION_PROMPT = """\
You are updating a lightweight entity-relation graph for a personalized assistant.

## Existing Graph
{graph_block}

## Recent Conversation History
{history_block}

## Latest Turn
User: {query}
Assistant: {response}

## Task
Extract NEW durable entity-relation triplets about the user that can be inferred from \
the latest turn or recent history, and are NOT already captured in the existing graph.

Focus on the user's professional context, goals, expertise, workflow habits, \
communication preferences, and RAG/assistant usage preferences.

Rules:
- Return only NEW triplets not already represented in the existing graph.
- Use short canonical entity phrases, such as "user", "concise answers",
  "balance sheet analysis", or "professional tone".
- Always include "user" as an entity when a triplet describes the user.
- Use snake_case relation labels, such as prefers_tone, prefers_depth,
  focuses_on, has_goal, has_role, works_with, or values.
- Do not include names, timezones, demographics, sensitive traits, secrets,
  unrelated personal facts, temporary tasks, or one-off requests.
- If nothing new can be inferred, return empty lists.
- Do not use smart quotes or formatting in your response.

Return ONLY JSON:
{{
  "entities": ["user", "concise answers"],
  "triplets": [
    {{"source": "user", "relation": "prefers_depth", "destination": "concise answers"}}
  ]
}}
"""


@dataclass
class MemoryNode:
    id: str
    text: str
    created_at: str
    source_turns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryGraph:
    memories: list[MemoryNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"memories": [memory.to_dict() for memory in self.memories]}

    def summary_block(self) -> str:
        if not self.memories:
            return "(no memories stored yet)"
        return "\n".join(f"- {memory.text}" for memory in self.memories)

    def to_prompt_summary(self) -> str:
        if not self.memories:
            return "(no memories extracted)"
        return "\n".join(f"- {memory.text}" for memory in self.memories)


@dataclass
class EntityNode:
    id: str
    name: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Triplet:
    id: str
    source_id: str
    relation: str
    dest_id: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeGraph:
    entities: list[EntityNode] = field(default_factory=list)
    triplets: list[Triplet] = field(default_factory=list)

    def entity_by_id(self, entity_id: str) -> EntityNode | None:
        return next((entity for entity in self.entities if entity.id == entity_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [entity.to_dict() for entity in self.entities],
            "triplets": [triplet.to_dict() for triplet in self.triplets],
        }

    def to_prompt_summary(self) -> str:
        lines = []
        for triplet in self.triplets:
            source = self.entity_by_id(triplet.source_id)
            destination = self.entity_by_id(triplet.dest_id)
            if source and destination:
                lines.append(
                    f"- ({source.name}) --[{triplet.relation}]--> ({destination.name})"
                )
        return "\n".join(lines) if lines else "(no graph triplets extracted)"


def build_emg_from_history(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> MemoryGraph:
    """Extract durable memories incrementally, one turn at a time."""
    graph = MemoryGraph()
    for index, turn in enumerate(conversation_history):
        query = str(turn.get("query", "")).strip()
        response = str(turn.get("response", "")).strip()
        if not query:
            continue

        turn_id = str(turn.get("turn_id") or index + 1)
        prior_turns = conversation_history[max(0, index - EMG_UPDATE_WINDOW) : index]
        new_memories = extract_emg_memories(
            graph,
            prior_turns,
            query,
            response,
            generator,
        )
        graph = insert_emg_memories(graph, new_memories, source_turn=turn_id)
    return graph


def extract_emg_memories(
    graph: MemoryGraph,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: Generator,
) -> list[str]:
    """Extract new memory statements from one conversation turn."""
    prompt = _EMG_INCREMENTAL_EXTRACTION_PROMPT.format(
        memory_block=graph.summary_block(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("EMG memory extraction LLM call failed; skipping turn.", exc_info=True)
        return []

    logger.info("EMG extractor raw response:\n%s", raw)

    try:
        parsed = _parse_emg_extractor_response(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse EMG memory JSON; skipping turn.\nRaw response: %s",
            raw[:500],
        )
        return []

    memories = _memories_from_parsed(parsed)
    if not memories:
        logger.info("EMG extractor returned no new memories for this turn.")
    return memories


def insert_emg_memories(
    graph: MemoryGraph,
    new_texts: list[str],
    *,
    source_turn: str,
    max_memories: int = EMG_MAX_MEMORIES,
) -> MemoryGraph:
    """Append unique memories and trim to ``max_memories`` (oldest dropped)."""
    existing = {memory.text.strip().lower() for memory in graph.memories}
    now = datetime.now(timezone.utc).isoformat()

    for text in new_texts:
        cleaned = text.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in existing:
            continue
        graph.memories.append(
            MemoryNode(
                id=f"m{len(graph.memories) + 1}",
                text=cleaned,
                created_at=now,
                source_turns=[source_turn],
            )
        )
        existing.add(key)

    if len(graph.memories) > max_memories:
        graph.memories = graph.memories[-max_memories:]

    return graph


def build_mem0g_from_history(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> KnowledgeGraph:
    """Extract a compact entity-relation graph incrementally, one turn at a time."""
    graph = _empty_knowledge_graph()
    for index, turn in enumerate(conversation_history):
        query = str(turn.get("query", "")).strip()
        response = str(turn.get("response", "")).strip()
        if not query:
            continue

        prior_turns = conversation_history[max(0, index - MEM0G_UPDATE_WINDOW) : index]
        new_triplets = extract_mem0g_triplets(
            graph,
            prior_turns,
            query,
            response,
            generator,
        )
        graph = insert_mem0g_triplets(graph, new_triplets)
    return graph


def extract_mem0g_triplets(
    graph: KnowledgeGraph,
    recent_turns: list[dict[str, Any]],
    query: str,
    response: str,
    generator: Generator,
) -> list[dict[str, str]]:
    """Extract new triplets from one conversation turn."""
    prompt = _MEM0G_INCREMENTAL_EXTRACTION_PROMPT.format(
        graph_block=graph.to_prompt_summary(),
        history_block=_format_history_block(recent_turns),
        query=query,
        response=response,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning("Mem0g triplet extraction LLM call failed; skipping turn.", exc_info=True)
        return []

    logger.info("Mem0g extractor raw response:\n%s", raw)

    try:
        parsed = _parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse Mem0g triplet JSON; skipping turn.\nRaw response: %s",
            raw[:500],
        )
        return []

    _, raw_triplets = _parse_mem0g_payload(parsed)
    if not raw_triplets:
        logger.info("Mem0g extractor returned no new triplets for this turn.")
    return raw_triplets


def insert_mem0g_triplets(
    graph: KnowledgeGraph,
    raw_triplets: list[dict[str, str]],
    max_triplets: int = MEM0G_MAX_TRIPLETS,
) -> KnowledgeGraph:
    """Insert unique triplets and trim to ``max_triplets`` (oldest dropped)."""
    seen_triplets: set[tuple[str, str, str]] = {
        (
            e_src.name.lower(),
            triplet.relation,
            e_dst.name.lower(),
        )
        for triplet in graph.triplets
        if (e_src := graph.entity_by_id(triplet.source_id))
        and (e_dst := graph.entity_by_id(triplet.dest_id))
    }
    now = datetime.now(timezone.utc).isoformat()
    for raw in raw_triplets:
        source = _find_or_create_entity(graph, raw["source"])
        destination = _find_or_create_entity(graph, raw["destination"])
        relation = _normalize_relation(raw["relation"])
        key = (source.name.lower(), relation, destination.name.lower())
        if not relation or key in seen_triplets:
            continue
        seen_triplets.add(key)
        graph.triplets.append(
            Triplet(
                id=f"t{len(graph.triplets) + 1}",
                source_id=source.id,
                relation=relation,
                dest_id=destination.id,
                created_at=now,
            )
        )

    if len(graph.triplets) > max_triplets:
        graph.triplets = graph.triplets[-max_triplets:]

    return graph


def _empty_knowledge_graph() -> KnowledgeGraph:
    now = datetime.now(timezone.utc).isoformat()
    return KnowledgeGraph(
        entities=[EntityNode(id="e1", name=MEM0G_USER_ENTITY_NAME, created_at=now)]
    )


def _find_or_create_entity(graph: KnowledgeGraph, name: str) -> EntityNode:
    cleaned = name.strip().lower() if name.strip().lower() == "user" else name.strip()
    if not cleaned:
        cleaned = "unspecified"
    for entity in graph.entities:
        if entity.name.lower() == cleaned.lower():
            return entity

    entity = EntityNode(
        id=f"e{len(graph.entities) + 1}",
        name=cleaned,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    graph.entities.append(entity)
    return entity


def _parse_mem0g_payload(parsed: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
    entities = parsed.get("entities", [])
    triplets = parsed.get("triplets", [])
    entity_names = []
    if isinstance(entities, list):
        entity_names = [str(entity).strip() for entity in entities if str(entity).strip()]

    parsed_triplets: list[dict[str, str]] = []
    if isinstance(triplets, list):
        for item in triplets:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            relation = str(item.get("relation", "")).strip()
            destination = str(item.get("destination", item.get("dest", ""))).strip()
            if source and relation and destination:
                parsed_triplets.append(
                    {
                        "source": source,
                        "relation": relation,
                        "destination": destination,
                    }
                )
                entity_names.extend([source, destination])
    return entity_names, parsed_triplets


def _normalize_relation(relation: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", relation.strip().lower())
    return cleaned.strip("_")


def _format_history_block(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(no conversation history)"

    blocks = []
    for index, turn in enumerate(turns, start=1):
        label = str(turn.get("turn_id") or turn.get("timestamp") or f"turn-{index}")
        user = str(turn.get("query") or turn.get("user") or "").strip()
        assistant = str(turn.get("response") or turn.get("assistant") or "").strip()
        blocks.append(f"[{label}]\nUser: {user}\nAssistant: {assistant}")
    return "\n\n".join(blocks)


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    parsed = json.loads(match.group(0) if match else text)
    if not isinstance(parsed, dict):
        raise ValueError("Graph persona response must be a JSON object.")
    return parsed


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
    """Parse EMG extractor output as an object or bare array."""
    try:
        return _parse_json(raw)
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
