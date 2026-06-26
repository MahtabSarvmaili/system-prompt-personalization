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


_EMG_EDIT_DECISION_PROMPT = """\
You are managing a personal memory graph.

## Existing Memories
{memory_block}

## Candidate New Facts
{candidates_block}

## Task
For each numbered candidate fact, decide ONE of:
- ADD   – if no existing memory captures this; optionally list ids of related \
existing memories
- UPDATE id=<id> – if an existing memory should be replaced by this more precise \
or current version
- DROP  – if an existing memory already fully covers this

Also list any existing memories made obsolete by the candidates:
- DELETE id=<id> – if an existing memory is directly contradicted or superseded

Rules:
- Use the exact memory ids shown (e.g. m1, m2).
- For ADD, include a "links" list of related existing memory ids when applicable \
(or omit if none).
- Only DELETE a memory if it is clearly superseded; do not delete memories that \
remain valid alongside the new fact.
- If no candidates are given, return an empty operations list.
- Do not use smart quotes or formatting in your response.

Return ONLY JSON:
{{
  "operations": [
    {{"type": "add",    "text": "...", "links": ["m1"]}},
    {{"type": "update", "id": "m2", "text": "..."}},
    {{"type": "drop"}},
    {{"type": "delete", "id": "m3"}}
  ]
}}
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


_MEM0G_MERGE_PROMPT = """\
You are updating a knowledge graph for a personalized assistant.

## Existing Graph Triplets
{existing_block}

## Newly Extracted Triplets
{new_block}

## Task
For each numbered new triplet, decide ONE of:
- ADD    – if no existing triplet captures this relationship
- UPDATE source=<s> relation=<r> dest=<d> new_dest=<nd> – if an existing triplet's \
destination entity should change (e.g. the user's role changed)
- DROP   – if an existing triplet already captures this

Also list any existing triplets that are now obsolete:
- DELETE source=<s> relation=<r> dest=<d> – if directly contradicted by the new facts

Rules:
- Use the exact entity names shown in the existing graph.
- Only DELETE when clearly contradicted; do not delete triplets that remain valid \
alongside the new fact.
- If no new triplets are given, return an empty operations list.
- Do not use smart quotes or formatting in your response.

Return ONLY JSON:
{{
  "operations": [
    {{"type": "add",    "source": "...", "relation": "...", "destination": "..."}},
    {{"type": "update", "source": "...", "relation": "...", "destination": "...",
                        "new_destination": "..."}},
    {{"type": "drop"}},
    {{"type": "delete", "source": "...", "relation": "...", "destination": "..."}}
  ]
}}
"""


@dataclass
class MemoryNode:
    id: str
    text: str
    created_at: str
    source_turns: list[str] = field(default_factory=list)
    related_to: list[str] = field(default_factory=list)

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
        if not new_memories:
            continue
        if graph.memories:
            operations = decide_emg_edits(graph, new_memories, generator)
        else:
            operations = [{"type": "add", "text": m} for m in new_memories]
        graph = apply_emg_operations(graph, operations, source_turn=turn_id)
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


def decide_emg_edits(
    graph: MemoryGraph,
    candidates: list[str],
    generator: Generator,
) -> list[dict[str, Any]]:
    """Ask the LLM to determine ADD/UPDATE/DELETE operations for candidate memories.

    Falls back to plain ADD for every candidate if the LLM call or parse fails.
    """
    if not candidates:
        return []
    prompt = _EMG_EDIT_DECISION_PROMPT.format(
        memory_block=_format_emg_memory_block(graph),
        candidates_block=_format_candidates_block(candidates),
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning(
            "EMG edit-decision LLM call failed; falling back to plain ADD.", exc_info=True
        )
        return [{"type": "add", "text": c} for c in candidates]

    logger.info("EMG edit-decision raw response:\n%s", raw)

    try:
        parsed = _parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse EMG edit-decision JSON; falling back to plain ADD.\nRaw: %s",
            raw[:500],
        )
        return [{"type": "add", "text": c} for c in candidates]

    ops = parsed.get("operations", [])
    if not isinstance(ops, list):
        return [{"type": "add", "text": c} for c in candidates]
    return ops


def apply_emg_operations(
    graph: MemoryGraph,
    operations: list[dict[str, Any]],
    *,
    source_turn: str,
    max_memories: int = EMG_MAX_MEMORIES,
) -> MemoryGraph:
    """Apply ADD/UPDATE/DELETE operations returned by the edit-decision step.

    Pruning after insertion uses source-turn reference count so the most
    frequently reinforced memories are retained over rarely-cited older ones.
    """
    now = datetime.now(timezone.utc).isoformat()

    for op in operations:
        op_type = str(op.get("type", "")).strip().lower()

        if op_type == "add":
            text = str(op.get("text", "")).strip()
            if not text:
                continue
            if any(m.text.strip().lower() == text.lower() for m in graph.memories):
                continue
            links = [str(lnk) for lnk in op.get("links", []) if str(lnk).strip()]
            graph.memories.append(
                MemoryNode(
                    id=f"m{len(graph.memories) + 1}",
                    text=text,
                    created_at=now,
                    source_turns=[source_turn],
                    related_to=links,
                )
            )

        elif op_type == "update":
            node_id = str(op.get("id", "")).strip()
            text = str(op.get("text", "")).strip()
            if not node_id or not text:
                continue
            for memory in graph.memories:
                if memory.id == node_id:
                    memory.text = text
                    if source_turn not in memory.source_turns:
                        memory.source_turns.append(source_turn)
                    break

        elif op_type == "delete":
            node_id = str(op.get("id", "")).strip()
            if not node_id:
                continue
            graph.memories = [m for m in graph.memories if m.id != node_id]

        # "drop" and unknown types: no action

    if len(graph.memories) > max_memories:
        graph.memories = sorted(
            graph.memories,
            key=lambda m: (len(m.source_turns), m.created_at),
            reverse=True,
        )[:max_memories]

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
        graph = merge_mem0g_triplets(graph, new_triplets, generator)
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


def merge_mem0g_triplets(
    graph: KnowledgeGraph,
    raw_triplets: list[dict[str, str]],
    generator: Generator,
    max_triplets: int = MEM0G_MAX_TRIPLETS,
) -> KnowledgeGraph:
    """Merge newly extracted triplets into the graph with LLM-driven conflict resolution.

    Falls back to plain deduplication insert when the graph is still empty or
    when the LLM call / parse fails.
    """
    if not raw_triplets:
        return graph
    if not graph.triplets:
        return insert_mem0g_triplets(graph, raw_triplets, max_triplets=max_triplets)

    new_block = "\n".join(
        f"{i + 1}. ({t['source']}) --[{t['relation']}]--> ({t['destination']})"
        for i, t in enumerate(raw_triplets)
    )
    prompt = _MEM0G_MERGE_PROMPT.format(
        existing_block=graph.to_prompt_summary(),
        new_block=new_block,
    )
    try:
        raw = generator.generate(prompt)
    except Exception:
        logger.warning(
            "Mem0g merge LLM call failed; falling back to plain insert.", exc_info=True
        )
        return insert_mem0g_triplets(graph, raw_triplets, max_triplets=max_triplets)

    logger.info("Mem0g merge raw response:\n%s", raw)

    try:
        parsed = _parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        logger.warning(
            "Could not parse Mem0g merge JSON; falling back to plain insert.\nRaw: %s",
            raw[:500],
        )
        return insert_mem0g_triplets(graph, raw_triplets, max_triplets=max_triplets)

    operations = parsed.get("operations", [])
    if not isinstance(operations, list):
        return insert_mem0g_triplets(graph, raw_triplets, max_triplets=max_triplets)

    return _apply_mem0g_operations(graph, operations, max_triplets=max_triplets)


def _format_emg_memory_block(graph: MemoryGraph) -> str:
    """Format existing memories with their ids for the edit-decision prompt."""
    if not graph.memories:
        return "(no memories stored yet)"
    return "\n".join(f"[{m.id}] {m.text}" for m in graph.memories)


def _format_candidates_block(candidates: list[str]) -> str:
    """Format candidate facts as a numbered list for the edit-decision prompt."""
    if not candidates:
        return "(none)"
    return "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))


def _find_triplet(
    graph: KnowledgeGraph,
    src_name: str,
    relation: str,
    dst_name: str,
) -> Triplet | None:
    """Return the first triplet matching (src, relation, dst) by entity name, or None."""
    norm_rel = _normalize_relation(relation)
    for triplet in graph.triplets:
        e_src = graph.entity_by_id(triplet.source_id)
        e_dst = graph.entity_by_id(triplet.dest_id)
        if (
            e_src
            and e_dst
            and e_src.name.lower() == src_name.lower()
            and triplet.relation == norm_rel
            and e_dst.name.lower() == dst_name.lower()
        ):
            return triplet
    return None


def _apply_mem0g_operations(
    graph: KnowledgeGraph,
    operations: list[dict[str, Any]],
    max_triplets: int = MEM0G_MAX_TRIPLETS,
) -> KnowledgeGraph:
    """Apply ADD/UPDATE/DELETE operations from the Mem0g merge step."""
    now = datetime.now(timezone.utc).isoformat()

    for op in operations:
        op_type = str(op.get("type", "")).strip().lower()

        if op_type == "add":
            src_name = str(op.get("source", "")).strip()
            relation = str(op.get("relation", "")).strip()
            dst_name = str(op.get("destination", "")).strip()
            if not src_name or not relation or not dst_name:
                continue
            rel = _normalize_relation(relation)
            if _find_triplet(graph, src_name, rel, dst_name):
                continue
            source = _find_or_create_entity(graph, src_name)
            destination = _find_or_create_entity(graph, dst_name)
            graph.triplets.append(
                Triplet(
                    id=f"t{len(graph.triplets) + 1}",
                    source_id=source.id,
                    relation=rel,
                    dest_id=destination.id,
                    created_at=now,
                )
            )

        elif op_type == "update":
            src_name = str(op.get("source", "")).strip()
            relation = str(op.get("relation", "")).strip()
            dst_name = str(op.get("destination", "")).strip()
            new_dst_name = str(op.get("new_destination", "")).strip()
            if not src_name or not relation or not dst_name or not new_dst_name:
                continue
            existing = _find_triplet(graph, src_name, relation, dst_name)
            if existing:
                new_dst = _find_or_create_entity(graph, new_dst_name)
                existing.dest_id = new_dst.id

        elif op_type == "delete":
            src_name = str(op.get("source", "")).strip()
            relation = str(op.get("relation", "")).strip()
            dst_name = str(op.get("destination", "")).strip()
            if not src_name or not relation or not dst_name:
                continue
            existing = _find_triplet(graph, src_name, relation, dst_name)
            if existing:
                graph.triplets = [t for t in graph.triplets if t.id != existing.id]

        # "drop" and unknown types: no action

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
