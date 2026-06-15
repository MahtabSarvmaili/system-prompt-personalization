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
MEM0G_MAX_TRIPLETS = 30
MEM0G_USER_ENTITY_NAME = "user"


_EMG_EXTRACTION_PROMPT = """\
You are building a lightweight editable memory graph for a personalized assistant.

## Conversation Evidence
{history_block}

## Task
Extract durable, professional user memories from the conversation.

Rules:
- Each memory must be a short, atomic sentence.
- Focus on professional context, goals, expertise, workflow habits, communication
  preferences, and RAG/assistant usage preferences.
- User messages are primary evidence. Assistant messages only provide context.
- Do not include names, timezones, demographics, sensitive traits, secrets,
  unrelated personal facts, temporary tasks, or one-off requests.
- Deduplicate overlapping memories.
- If no useful durable memories are supported, return an empty list.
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
    """Extract a compact list of durable memories from the whole conversation."""
    prompt = _EMG_EXTRACTION_PROMPT.format(
        history_block=_format_history_block(conversation_history)
    )
    try:
        parsed = _parse_json(generator.generate(prompt))
    except Exception:
        logger.warning("EMG persona extraction failed.", exc_info=True)
        return MemoryGraph()

    raw_memories = parsed.get("memories", [])
    if not isinstance(raw_memories, list):
        return MemoryGraph()

    seen: set[str] = set()
    memories: list[MemoryNode] = []
    now = datetime.now(timezone.utc).isoformat()
    for raw in raw_memories:
        text = str(raw).strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        memories.append(
            MemoryNode(
                id=f"m{len(memories) + 1}",
                text=text,
                created_at=now,
            )
        )
        if len(memories) >= EMG_MAX_MEMORIES:
            break
    return MemoryGraph(memories=memories)


def build_mem0g_from_history(
    conversation_history: list[dict[str, Any]],
    generator: Generator,
) -> KnowledgeGraph:
    """Extract a compact entity-relation graph from the whole conversation."""
    prompt = _MEM0G_EXTRACTION_PROMPT.format(
        history_block=_format_history_block(conversation_history)
    )
    try:
        parsed = _parse_json(generator.generate(prompt))
    except Exception:
        logger.warning("Mem0g persona extraction failed.", exc_info=True)
        return _empty_knowledge_graph()

    entity_names, raw_triplets = _parse_mem0g_payload(parsed)
    graph = _empty_knowledge_graph()
    for name in entity_names:
        _find_or_create_entity(graph, name)

    seen_triplets: set[tuple[str, str, str]] = set()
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
        if len(graph.triplets) >= MEM0G_MAX_TRIPLETS:
            break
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
