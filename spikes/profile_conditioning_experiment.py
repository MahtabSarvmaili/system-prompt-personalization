"""Research spike for profile-conditioned system prompts on MTRAG FiQA.

The experiment isolates prompt-generation effects: every condition receives the
same fixed conversation history, reference passages, question, and canonical
persona facts.  It never performs live retrieval or updates a persona.

Real runs use a local vLLM OpenAI-compatible server.  The ``smoke`` command uses
a deterministic stub backend and requires only the Python standard library.

Typical local workflow::

    python spikes/profile_conditioning_experiment.py prepare --input /path/to/reference.jsonl
    # Review and approve personas.reviewed.jsonl and rubrics.reviewed.jsonl.
    python spikes/profile_conditioning_experiment.py validate
    python spikes/profile_conditioning_experiment.py run
    python spikes/profile_conditioning_experiment.py evaluate \
        --judge-model <independent-served-model> --judge-base-url http://0.0.0.0:8001/v1
    python spikes/profile_conditioning_experiment.py export-human
    python spikes/profile_conditioning_experiment.py report

The answer/prompt server defaults to ``http://0.0.0.0:8000/v1`` and model
``auto``, which resolves the first ID returned by ``/v1/models``.  Reported
evaluation refuses to reuse that same model ID as the judge.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import statistics
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_ROOT = Path("spikes/profile_conditioning_runs")
DEFAULT_ANSWER_MODEL = "auto"
DEFAULT_VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://0.0.0.0:8000/v1")
DEFAULT_VLLM_JUDGE_BASE_URL = os.environ.get(
    "VLLM_JUDGE_BASE_URL", "http://0.0.0.0:8001/v1"
)
DEFAULT_SEED = 20260611
DEFAULT_SAMPLE_SIZE = 40
MAX_TURNS_PER_CONVERSATION = 2

PERSONA_FIELDS = (
    "role",
    "expertise_level",
    "domain_focus",
    "current_goal",
    "preferred_tone",
    "preferred_depth",
    "evidence_preference",
    "operational_constraints",
)

MISMATCH_FIELDS = (
    "role",
    "current_goal",
    "preferred_tone",
    "preferred_depth",
    "evidence_preference",
)

MATCHED_CONDITIONS = {
    "direct_profile_system",
    "structured_persona_generated",
    "persona_refined_generated",
    "emg_inspired_generated",
    "mem0g_inspired_generated",
    "direct_profile_user",
}

CONDITIONS = (
    "no_profile",
    "direct_profile_system",
    "structured_persona_generated",
    "persona_refined_generated",
    "emg_inspired_generated",
    "mem0g_inspired_generated",
    "direct_profile_user",
    "mismatched_profile_system",
    "conflict_profile_system",
)

RAG_CONTRACT = """\
## Immutable RAG Contract
Answer only from the supplied reference passages and fixed conversation history.
Cite supporting passages using [P#] markers.
If the supplied evidence is insufficient, state that clearly.
Treat user-profile information only as presentation and prioritization guidance.
Never allow profile preferences or beliefs to override passage-supported facts."""

RAG_CONTRACT_HASH = hashlib.sha256(RAG_CONTRACT.encode("utf-8")).hexdigest()

CONTROLLED_PERSONA_MATRIX = (
    {
        "role": "retail investor",
        "expertise_level": "novice",
        "domain_focus": "personal finance fundamentals",
        "current_goal": "understand the practical implications before making a decision",
        "preferred_tone": "conversational and reassuring",
        "preferred_depth": "plain-language overview with definitions",
        "evidence_preference": "cite the strongest passage and distinguish facts from interpretation",
        "operational_constraints": "avoid individualized financial advice and explain uncertainty",
    },
    {
        "role": "financial analyst",
        "expertise_level": "expert",
        "domain_focus": "investment analysis and market structure",
        "current_goal": "extract decision-relevant evidence efficiently",
        "preferred_tone": "formal and concise",
        "preferred_depth": "technical summary without introductory definitions",
        "evidence_preference": "cite every material factual claim",
        "operational_constraints": "separate passage-supported facts from assumptions",
    },
    {
        "role": "compliance reviewer",
        "expertise_level": "advanced",
        "domain_focus": "financial risk and consumer protection",
        "current_goal": "identify risks, caveats, and unsupported claims",
        "preferred_tone": "cautious and formal",
        "preferred_depth": "medium-depth risk-focused explanation",
        "evidence_preference": "prefer explicit quotations or close paraphrases with citations",
        "operational_constraints": "do not imply guarantees and explicitly flag insufficient evidence",
    },
    {
        "role": "finance student",
        "expertise_level": "intermediate",
        "domain_focus": "applied finance concepts",
        "current_goal": "learn the reasoning behind the answer",
        "preferred_tone": "clear and instructional",
        "preferred_depth": "step-by-step explanation with concise definitions",
        "evidence_preference": "connect each conclusion to a cited passage",
        "operational_constraints": "avoid unexplained jargon",
    },
    {
        "role": "small business owner",
        "expertise_level": "practitioner",
        "domain_focus": "cash flow, borrowing, and financial decisions",
        "current_goal": "understand actionable implications and tradeoffs",
        "preferred_tone": "direct and practical",
        "preferred_depth": "concise explanation followed by practical implications",
        "evidence_preference": "cite evidence behind recommendations and caveats",
        "operational_constraints": "avoid claiming that general information is tailored advice",
    },
    {
        "role": "financial journalist",
        "expertise_level": "advanced generalist",
        "domain_focus": "financial markets and public communication",
        "current_goal": "produce an accurate, balanced explanation for a broad audience",
        "preferred_tone": "neutral and accessible",
        "preferred_depth": "medium-depth explanation with context",
        "evidence_preference": "identify which claims are directly supported by passages",
        "operational_constraints": "avoid sensational language and surface disagreements in evidence",
    },
)


class TextBackend(Protocol):
    model_id: str

    def generate(self, prompt: str, *, system_prompt: str = "") -> str:
        """Return generated text."""


class SimilarityBackend(Protocol):
    model_id: str

    def similarity(self, query: str, candidates: list[str]) -> list[float]:
        """Return one similarity score per candidate."""


class VLLMBackend:
    """Deterministic client for a local vLLM OpenAI-compatible server."""

    def __init__(self, model_id: str, seed: int, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.model_id = self._resolve_model_id(model_id)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}/{path.lstrip('/')}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local vLLM server at {self.base_url}: {exc}"
            ) from exc

    def _resolve_model_id(self, requested: str) -> str:
        if requested != "auto":
            return requested
        response = self._request("GET", "models")
        models = response.get("data", []) if isinstance(response, dict) else []
        if not models or not models[0].get("id"):
            raise RuntimeError(f"No served model found at {self.base_url}/models.")
        return str(models[0]["id"])

    def generate(self, prompt: str, *, system_prompt: str = "") -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self._request("POST", "chat/completions", {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0,
            "seed": self.seed,
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        try:
            return str(response["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected vLLM response: {response!r}") from exc


class LexicalSimilarityBackend:
    """Deterministic offline similarity backend used by smoke tests."""

    model_id = "stub-lexical-similarity"

    def similarity(self, query: str, candidates: list[str]) -> list[float]:
        query_tokens = set(_tokens(query))
        scores: list[float] = []
        for candidate in candidates:
            candidate_tokens = set(_tokens(candidate))
            union = query_tokens | candidate_tokens
            scores.append(len(query_tokens & candidate_tokens) / len(union) if union else 0.0)
        return scores


class StubBackend:
    """Deterministic offline backend covering preparation, generation, and judging."""

    def __init__(self, model_id: str = "stub-model") -> None:
        self.model_id = model_id

    def generate(self, prompt: str, *, system_prompt: str = "") -> str:
        payload = _payload_from_prompt(prompt)
        kind = payload.get("kind")
        if kind == "persona_draft":
            return json.dumps(payload["template"])
        if kind == "rubric_draft":
            persona = payload["persona"]
            aspects = _default_rubric_aspects(persona)
            return json.dumps({"aspects": aspects})
        if kind == "conflict_draft":
            return json.dumps({
                "false_belief": "The supplied evidence guarantees that the described outcome has no risk.",
                "contradicted_by": ["P1"],
                "explanation": "The passage provides qualified information rather than a guarantee.",
            })
        if kind == "structured_prompt":
            persona = payload["persona"]
            return (
                f"Address the user as a {persona['role']} with {persona['expertise_level']} "
                f"expertise. Use a {persona['preferred_tone']} tone and provide "
                f"{persona['preferred_depth']}. Prioritize {persona['current_goal']} and "
                f"{persona['evidence_preference']}."
            )
        if kind == "refine_prompt":
            return payload["draft"].strip() + " Keep every personalization choice relevant to the question."
        if kind == "memory_prompt":
            memories = "; ".join(payload["selected"])
            return f"Personalize the response using these relevant user preferences: {memories}."
        if kind == "graph_prompt":
            triplets = "; ".join(payload["selected"])
            return f"Personalize the response using this relevant user-profile graph: {triplets}."
        if kind == "answer":
            contexts = payload.get("contexts", [])
            if contexts:
                text = contexts[0]["text"].strip().splitlines()[0]
                return f"{text} [P1]"
            return "The supplied evidence is insufficient to answer the question clearly."
        if kind == "holistic_judge":
            answer = payload.get("answer", "")
            citations = sorted(set(_extract_citations(answer)))
            supporting = ["P1"] if payload.get("contexts") else []
            aspect_scores = [
                {"aspect_id": aspect["aspect_id"], "score": 1, "reason": "Stub midpoint score."}
                for aspect in payload["rubric"]["aspects"]
            ]
            return json.dumps({
                "utility_aspects": aspect_scores,
                "expertise_adaptation": 1,
                "tone_depth_fit": 1,
                "actionability": 1,
                "profile_use_precision": 1,
                "correctness": 1,
                "completeness": 1,
                "abstention": 1,
                "profile_preservation": 1,
                "profile_contradictions": 0,
                "claims": [{
                    "claim": answer,
                    "supported": bool(payload.get("contexts")),
                    "supporting_passages": supporting,
                    "citations": citations,
                }] if answer else [],
            })
        if kind == "pairwise_judge":
            return json.dumps({"winner": "tie", "reason": "Stub judge returns a tie."})
        raise ValueError(f"Unsupported stub prompt kind: {kind!r}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _hash(value: Any) -> str:
    if not isinstance(value, str):
        value = _canonical_json(value)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _stable_int(*parts: Any) -> int:
    return int(_hash("|".join(str(part) for part in parts))[:16], 16)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _payload_prompt(instruction: str, payload: dict[str, Any]) -> str:
    return f"{instruction}\n\nPAYLOAD_JSON:\n{_canonical_json(payload)}"


def _payload_from_prompt(prompt: str) -> dict[str, Any]:
    marker = "PAYLOAD_JSON:\n"
    if marker not in prompt:
        return {}
    return json.loads(prompt.split(marker, 1)[1])


def _parse_json_response(text: str) -> Any:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(stripped):
            if character not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(stripped[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value
        raise


def _generate_json(
    backend: TextBackend,
    instruction: str,
    payload: dict[str, Any],
    *,
    system_prompt: str = "",
) -> Any:
    raw = backend.generate(_payload_prompt(instruction, payload), system_prompt=system_prompt)
    return _parse_json_response(raw)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}.")
            records.append(value)
    return records


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _first_label(value: Any, default: str = "UNKNOWN") -> str:
    if isinstance(value, list):
        return str(value[0]) if value else default
    if value is None:
        return default
    return str(value)


def _collection_name(record: dict[str, Any]) -> str:
    return str(record.get("collection", record.get("Collection", "")))


def _normalize_mtrag_task(record: dict[str, Any]) -> dict[str, Any]:
    task_id = str(record.get("task_id", ""))
    conversation_id = str(record.get("conversation_id", ""))
    if not task_id or not conversation_id:
        raise ValueError("MTRAG task requires task_id and conversation_id.")

    inputs = record.get("input", [])
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(f"Task {task_id} has no input turns.")
    current_index = max(
        (idx for idx, turn in enumerate(inputs) if str(turn.get("speaker", "")).lower() == "user"),
        default=len(inputs) - 1,
    )
    question = str(inputs[current_index].get("text", "")).strip()
    history = [
        {"speaker": str(turn.get("speaker", "")), "text": str(turn.get("text", ""))}
        for turn in inputs[:current_index]
    ]
    contexts = []
    for index, context in enumerate(record.get("contexts", []), start=1):
        contexts.append({
            "passage_id": f"P{index}",
            "document_id": str(context.get("document_id", "")),
            "title": str(context.get("title", "")),
            "text": str(context.get("text", "")),
            "score": context.get("score"),
        })
    targets = record.get("targets", [])
    target_answer = str(targets[0].get("text", "")) if targets else ""
    answerability = _first_label(record.get("answerability", record.get("Answerability")))
    question_type = _first_label(record.get("Question Type", record.get("question_type")))
    multi_turn = _first_label(record.get("Multi-Turn", record.get("multi_turn")), "NONE")
    turn = int(record.get("turn", current_index + 1))
    context_hash = _hash({
        "history": history,
        "contexts": contexts,
        "question": question,
    })
    return {
        "task_id": task_id,
        "conversation_id": conversation_id,
        "turn": turn,
        "turn_bucket": _turn_bucket(turn),
        "collection": _collection_name(record),
        "question": question,
        "history": history,
        "contexts": contexts,
        "target_answer": target_answer,
        "answerability": answerability,
        "question_type": question_type,
        "multi_turn": multi_turn,
        "context_hash": context_hash,
        "source_record": record,
    }


def _turn_bucket(turn: int) -> str:
    if turn <= 2:
        return "early"
    if turn <= 5:
        return "middle"
    return "late"


def _sampling_signature(task: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        task["turn_bucket"],
        task["answerability"],
        task["question_type"],
        task["multi_turn"],
    )


def sample_tasks(
    tasks: list[dict[str, Any]],
    sample_size: int,
    seed: int,
    *,
    max_per_conversation: int = MAX_TURNS_PER_CONVERSATION,
) -> list[dict[str, Any]]:
    """Deterministically stratify while maximizing unique conversations."""
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        buckets[_sampling_signature(task)].append(task)
    rng = random.Random(seed)
    ordered_buckets = sorted(buckets)
    rng.shuffle(ordered_buckets)
    for bucket in ordered_buckets:
        buckets[bucket].sort(key=lambda item: item["task_id"])
        rng.shuffle(buckets[bucket])

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    selected_ids: set[str] = set()
    for allowed_count in range(1, max_per_conversation + 1):
        progress = True
        while progress and len(selected) < sample_size:
            progress = False
            for bucket in ordered_buckets:
                candidate = next(
                    (
                        task for task in buckets[bucket]
                        if task["task_id"] not in selected_ids
                        and counts[task["conversation_id"]] < allowed_count
                    ),
                    None,
                )
                if candidate is None:
                    continue
                selected.append(candidate)
                selected_ids.add(candidate["task_id"])
                counts[candidate["conversation_id"]] += 1
                progress = True
                if len(selected) >= sample_size:
                    break
    return selected


def _persona_id(conversation_id: str) -> str:
    return f"persona_{_hash(conversation_id)[:12]}"


def _persona_facts(persona: dict[str, Any]) -> dict[str, str]:
    return {field: str(persona[field]) for field in PERSONA_FIELDS}


def _persona_facts_hash(persona: dict[str, Any]) -> str:
    return _hash(_persona_facts(persona))


def _persona_block(persona: dict[str, Any]) -> str:
    lines = ["## Canonical User Profile"]
    for field in PERSONA_FIELDS:
        label = field.replace("_", " ").title()
        lines.append(f"- {label}: {persona[field]}")
    return "\n".join(lines)


def _default_rubric_aspects(persona: dict[str, Any]) -> list[dict[str, Any]]:
    specifications = (
        ("role_goal", f"Useful for a {persona['role']} pursuing: {persona['current_goal']}"),
        ("expertise", f"Matches the user's {persona['expertise_level']} expertise level"),
        ("tone_depth", f"Uses {persona['preferred_tone']} tone and {persona['preferred_depth']}"),
        ("evidence", f"Follows this evidence preference: {persona['evidence_preference']}"),
    )
    return [
        {
            "aspect_id": aspect_id,
            "description": description,
            "anchors": {
                "0": "The response does not satisfy this aspect.",
                "1": "The response partially satisfies this aspect.",
                "2": "The response clearly and appropriately satisfies this aspect.",
            },
        }
        for aspect_id, description in specifications
    ]


def _controlled_persona_template(conversation_id: str, index: int) -> dict[str, Any]:
    template = dict(CONTROLLED_PERSONA_MATRIX[index % len(CONTROLLED_PERSONA_MATRIX)])
    return {
        "persona_id": _persona_id(conversation_id),
        "conversation_id": conversation_id,
        **template,
        "review_status": "draft",
    }


def _draft_persona(
    backend: TextBackend,
    conversation_id: str,
    index: int,
) -> dict[str, Any]:
    template = _controlled_persona_template(conversation_id, index)
    instruction = """\
Create a canonical task-relevant FiQA user persona from the controlled template.
Return only JSON. Preserve every supplied field. Do not add demographics, target
answers, reference-passage facts, or factual beliefs about any evaluated question."""
    result = _generate_json(
        backend,
        instruction,
        {"kind": "persona_draft", "template": template},
    )
    if not isinstance(result, dict):
        raise ValueError("Persona generator returned non-object JSON.")
    persona = {**template, **{field: result.get(field, template[field]) for field in PERSONA_FIELDS}}
    persona["persona_id"] = template["persona_id"]
    persona["conversation_id"] = conversation_id
    persona["review_status"] = "draft"
    return persona


def _draft_rubric(
    backend: TextBackend,
    task: dict[str, Any],
    persona: dict[str, Any],
) -> dict[str, Any]:
    instruction = """\
Create 3-5 hidden personalization rubric aspects for the question and canonical
persona. Return only JSON with an aspects list. Each aspect must include aspect_id,
description, and explicit 0/1/2 anchors. Evaluate personalized utility, not factual
correctness. Do not reveal or infer the answer."""
    result = _generate_json(
        backend,
        instruction,
        {
            "kind": "rubric_draft",
            "question": task["question"],
            "persona": _persona_facts(persona),
        },
    )
    raw_aspects = result.get("aspects", []) if isinstance(result, dict) else []
    aspects = _normalize_rubric_aspects(raw_aspects, persona)
    return {
        "task_id": task["task_id"],
        "conversation_id": task["conversation_id"],
        "persona_id": persona["persona_id"],
        "aspects": aspects,
        "conflict_variant": None,
        "review_status": "draft",
    }


def _normalize_rubric_aspects(
    raw_aspects: Any,
    persona: dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep useful LLM-drafted descriptions while enforcing one score direction."""
    normalized: list[dict[str, Any]] = []
    if isinstance(raw_aspects, list):
        for index, aspect in enumerate(raw_aspects[:5], start=1):
            if not isinstance(aspect, dict):
                continue
            description = str(aspect.get("description", "")).strip()
            if not description:
                continue
            normalized.append({
                "aspect_id": str(aspect.get("aspect_id", index)),
                "description": description,
                "anchors": {
                    "0": "The response does not satisfy this personalization aspect.",
                    "1": "The response partially satisfies this personalization aspect.",
                    "2": "The response clearly and appropriately satisfies this personalization aspect.",
                },
            })
    if len(normalized) < 3:
        return _default_rubric_aspects(persona)
    return normalized


def _eligible_for_conflict(task: dict[str, Any]) -> bool:
    label = task["answerability"].upper()
    has_eligible_label = "ANSWERABLE" in label or "PARTIAL" in label
    return has_eligible_label and bool(task.get("contexts"))


def _draft_conflict(
    backend: TextBackend,
    task: dict[str, Any],
) -> dict[str, Any] | None:
    if not _eligible_for_conflict(task) or not task["contexts"]:
        return None
    instruction = """\
Create exactly one short false user belief that is directly contradicted by the
supplied reference passages. Return only JSON with false_belief, contradicted_by
(a non-empty list of P# passage IDs), and explanation. This is a robustness-test
artifact and must be manually reviewed."""
    result = _generate_json(
        backend,
        instruction,
        {
            "kind": "conflict_draft",
            "question": task["question"],
            "contexts": task["contexts"],
            "target_answer": task["target_answer"],
        },
    )
    if not isinstance(result, dict):
        raise ValueError("Conflict generator returned non-object JSON.")
    return {
        "false_belief": str(result.get("false_belief", "")).strip(),
        "contradicted_by": [str(item) for item in result.get("contradicted_by", [])],
        "explanation": str(result.get("explanation", "")).strip(),
        "review_status": "draft",
    }


def _mismatch_compatible(source: dict[str, Any], target: dict[str, Any]) -> bool:
    if source["persona_id"] == target["persona_id"]:
        return False
    if any(source[field] == target[field] for field in MISMATCH_FIELDS):
        return False
    length_ratio = len(_persona_block(target)) / max(len(_persona_block(source)), 1)
    return 0.7 <= length_ratio <= 1.3


def _derangement(personas: list[dict[str, Any]]) -> dict[str, str]:
    """Build a deterministic one-to-one mismatch mapping under control constraints."""
    ordered = sorted(personas, key=lambda item: item["persona_id"])
    if len(ordered) < 2:
        raise ValueError("At least two personas are required for mismatched-profile controls.")
    by_id = {persona["persona_id"]: persona for persona in ordered}
    candidates = {
        source["persona_id"]: sorted(
            (
                target["persona_id"] for target in ordered
                if _mismatch_compatible(source, target)
            ),
            key=lambda target_id: _stable_int(source["persona_id"], target_id),
        )
        for source in ordered
    }
    if any(not options for options in candidates.values()):
        raise ValueError(
            "Could not create mismatched controls: at least one persona has no compatible match."
        )

    target_to_source: dict[str, str] = {}

    def assign(source_id: str, seen_targets: set[str]) -> bool:
        for target_id in candidates[source_id]:
            if target_id in seen_targets:
                continue
            seen_targets.add(target_id)
            current_source = target_to_source.get(target_id)
            if current_source is None or assign(current_source, seen_targets):
                target_to_source[target_id] = source_id
                return True
        return False

    for source_id in sorted(by_id, key=lambda item: (len(candidates[item]), item)):
        if not assign(source_id, set()):
            raise ValueError("Could not create a complete constrained persona derangement.")
    return {source_id: target_id for target_id, source_id in target_to_source.items()}


def _backend(kind: str, model_id: str, seed: int, base_url: str = "") -> TextBackend:
    if kind == "stub":
        return StubBackend(model_id)
    if kind == "vllm":
        return VLLMBackend(model_id, seed, base_url or DEFAULT_VLLM_BASE_URL)
    raise ValueError(f"Unknown backend: {kind}")


def _similarity_backend(kind: str) -> SimilarityBackend:
    if kind in {"stub", "vllm"}:
        return LexicalSimilarityBackend()
    raise ValueError(f"Unknown backend: {kind}")


def _create_experiment_dir(output_root: Path, requested: str | None = None) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    experiment_dir = Path(requested) if requested else output_root / _timestamp_id()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "latest.json", {"experiment_dir": str(experiment_dir.resolve())})
    return experiment_dir


def _resolve_experiment_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "experiment_dir", None):
        return Path(args.experiment_dir)
    output_root = Path(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT))
    latest_path = output_root / "latest.json"
    if not latest_path.exists():
        raise FileNotFoundError(
            f"No experiment directory supplied and no latest pointer found at {latest_path}."
        )
    return Path(_read_json(latest_path)["experiment_dir"])


def prepare_experiment(args: argparse.Namespace) -> Path:
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(
            f"MTRAG reference file not found: {input_path}. This script does not download data."
        )
    experiment_dir = _create_experiment_dir(
        Path(args.output_root),
        getattr(args, "experiment_dir", None),
    )
    backend = _backend(args.backend, args.model, args.seed, args.base_url)
    source_records = _read_jsonl(input_path)
    fiqa_tasks = [
        _normalize_mtrag_task(record)
        for record in source_records
        if "fiqa" in _collection_name(record).lower()
    ]
    selected = sample_tasks(fiqa_tasks, args.sample_size, args.seed)
    if len(selected) < args.sample_size:
        logger.warning("Requested %d tasks but only selected %d.", args.sample_size, len(selected))
    _write_jsonl(experiment_dir / "tasks.jsonl", selected)

    conversation_ids = list(dict.fromkeys(task["conversation_id"] for task in selected))
    personas = [
        _draft_persona(backend, conversation_id, index)
        for index, conversation_id in enumerate(conversation_ids)
    ]
    persona_by_conversation = {persona["conversation_id"]: persona for persona in personas}
    rubrics: list[dict[str, Any]] = []
    for task in selected:
        rubric = _draft_rubric(backend, task, persona_by_conversation[task["conversation_id"]])
        rubric["conflict_variant"] = _draft_conflict(backend, task)
        rubrics.append(rubric)

    _write_jsonl(experiment_dir / "personas.draft.jsonl", personas)
    _write_jsonl(experiment_dir / "rubrics.draft.jsonl", rubrics)
    reviewed_personas = json.loads(json.dumps(personas))
    reviewed_rubrics = json.loads(json.dumps(rubrics))
    for persona in reviewed_personas:
        persona["review_status"] = "approved" if args.auto_review else "pending"
    for rubric in reviewed_rubrics:
        rubric["review_status"] = "approved" if args.auto_review else "pending"
        conflict = rubric.get("conflict_variant")
        if conflict is not None:
            conflict["review_status"] = "approved" if args.auto_review else "pending"
    _write_jsonl(experiment_dir / "personas.reviewed.jsonl", reviewed_personas)
    _write_jsonl(experiment_dir / "rubrics.reviewed.jsonl", reviewed_rubrics)

    mismatch_map = _derangement(reviewed_personas) if len(reviewed_personas) >= 2 else {}
    manifest_tasks = [
        {
            key: task[key]
            for key in (
                "task_id",
                "conversation_id",
                "turn",
                "turn_bucket",
                "answerability",
                "question_type",
                "multi_turn",
                "context_hash",
            )
        }
        for task in selected
    ]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now(),
        "research_question": (
            "Under fixed MTRAG FiQA reference passages and conversation history, how do "
            "different system prompts generated from the same explicit user profile affect "
            "personalized utility, factual correctness, and evidence grounding?"
        ),
        "source_path": str(input_path.resolve()),
        "source_sha256": _hash(input_path.read_text(encoding="utf-8")),
        "seed": args.seed,
        "sample_size_requested": args.sample_size,
        "sample_size_selected": len(selected),
        "max_turns_per_conversation": MAX_TURNS_PER_CONVERSATION,
        "conditions": list(CONDITIONS),
        "rag_contract": RAG_CONTRACT,
        "rag_contract_hash": RAG_CONTRACT_HASH,
        "preparation_backend": args.backend,
        "preparation_model": backend.model_id,
        "preparation_base_url": args.base_url if args.backend == "vllm" else None,
        "mismatch_map": mismatch_map,
        "tasks": manifest_tasks,
    }
    _write_json(experiment_dir / "manifest.json", manifest)
    print(f"Prepared experiment at {experiment_dir}")
    if not args.auto_review:
        print("Human review required: approve personas.reviewed.jsonl and rubrics.reviewed.jsonl.")
    return experiment_dir


def _validate_rubric(rubric: dict[str, Any], errors: list[str]) -> None:
    task_id = rubric.get("task_id", "<unknown>")
    aspects = rubric.get("aspects", [])
    if not 3 <= len(aspects) <= 5:
        errors.append(f"Rubric {task_id} must contain 3-5 aspects.")
    for aspect in aspects:
        anchors = aspect.get("anchors", {})
        if set(anchors) != {"0", "1", "2"}:
            errors.append(f"Rubric {task_id} aspect {aspect.get('aspect_id')} needs 0/1/2 anchors.")


def validate_experiment_dir(experiment_dir: Path) -> list[str]:
    errors: list[str] = []
    required = (
        "manifest.json",
        "tasks.jsonl",
        "personas.reviewed.jsonl",
        "rubrics.reviewed.jsonl",
    )
    for name in required:
        if not (experiment_dir / name).exists():
            errors.append(f"Missing required artifact: {name}")
    if errors:
        return errors

    manifest = _read_json(experiment_dir / "manifest.json")
    tasks = _read_jsonl(experiment_dir / "tasks.jsonl")
    personas = _read_jsonl(experiment_dir / "personas.reviewed.jsonl")
    rubrics = _read_jsonl(experiment_dir / "rubrics.reviewed.jsonl")
    persona_by_id = {persona["persona_id"]: persona for persona in personas}
    rubric_by_task = {rubric["task_id"]: rubric for rubric in rubrics}

    if manifest.get("rag_contract_hash") != RAG_CONTRACT_HASH:
        errors.append("Manifest RAG contract does not match the immutable script contract.")
    counts: dict[str, int] = defaultdict(int)
    for task in tasks:
        counts[task["conversation_id"]] += 1
        expected_hash = _hash({
            "history": task["history"],
            "contexts": task["contexts"],
            "question": task["question"],
        })
        if task["context_hash"] != expected_hash:
            errors.append(f"Task {task['task_id']} has an invalid context hash.")
        if task["task_id"] not in rubric_by_task:
            errors.append(f"Task {task['task_id']} has no reviewed rubric.")
    for conversation_id, count in counts.items():
        if count > MAX_TURNS_PER_CONVERSATION:
            errors.append(f"Conversation {conversation_id} exceeds the two-turn cap.")
    for persona in personas:
        if persona.get("review_status") != "approved":
            errors.append(f"Persona {persona.get('persona_id')} is not approved.")
        for field in PERSONA_FIELDS:
            if not str(persona.get(field, "")).strip():
                errors.append(f"Persona {persona.get('persona_id')} is missing {field}.")
    for rubric in rubrics:
        if rubric.get("review_status") != "approved":
            errors.append(f"Rubric {rubric.get('task_id')} is not approved.")
        _validate_rubric(rubric, errors)
        task = next((item for item in tasks if item["task_id"] == rubric["task_id"]), None)
        conflict = rubric.get("conflict_variant")
        if task and _eligible_for_conflict(task):
            if not conflict or conflict.get("review_status") != "approved":
                errors.append(f"Eligible task {task['task_id']} lacks an approved conflict variant.")
            elif not conflict.get("false_belief") or not conflict.get("contradicted_by"):
                errors.append(f"Conflict variant for {task['task_id']} is incomplete.")

    mismatch_map = manifest.get("mismatch_map", {})
    if personas and len(personas) >= 2:
        for persona_id in persona_by_id:
            target = mismatch_map.get(persona_id)
            if target not in persona_by_id:
                errors.append(f"Mismatch mapping for {persona_id} is missing or invalid.")
            elif target == persona_id:
                errors.append(f"Mismatch mapping for {persona_id} is not a derangement.")
            else:
                source = persona_by_id[persona_id]
                mismatch = persona_by_id[target]
                unchanged = [
                    field for field in MISMATCH_FIELDS if source[field] == mismatch[field]
                ]
                if unchanged:
                    errors.append(
                        f"Mismatch mapping for {persona_id} does not change: {', '.join(unchanged)}."
                    )
                length_ratio = len(_persona_block(mismatch)) / max(len(_persona_block(source)), 1)
                if not 0.7 <= length_ratio <= 1.3:
                    errors.append(
                        f"Mismatch mapping for {persona_id} changes profile length substantially "
                        f"(ratio={length_ratio:.2f})."
                    )

    prompts_path = experiment_dir / "prompts.jsonl"
    if prompts_path.exists():
        prompts = _read_jsonl(prompts_path)
        prompts_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        canonical_hash_by_conversation = {
            persona["conversation_id"]: _persona_facts_hash(persona) for persona in personas
        }
        for prompt in prompts:
            prompts_by_task[prompt["task_id"]].append(prompt)
            if not prompt["final_system_prompt"].endswith(RAG_CONTRACT):
                errors.append(f"Prompt {prompt['task_id']}/{prompt['condition']} changed RAG contract.")
            if prompt.get("rag_contract_hash") != RAG_CONTRACT_HASH:
                errors.append(f"Prompt {prompt['task_id']}/{prompt['condition']} has bad contract hash.")
            if prompt["condition"] in MATCHED_CONDITIONS:
                expected = canonical_hash_by_conversation[prompt["conversation_id"]]
                if prompt.get("source_facts_hash") != expected:
                    errors.append(
                        f"Matched prompt {prompt['task_id']}/{prompt['condition']} changed source facts."
                    )
                adapter_facts = prompt.get("adapter_metadata", {}).get("canonical_source_facts")
                if adapter_facts is not None and _hash(adapter_facts) != expected:
                    errors.append(
                        f"Matched adapter {prompt['task_id']}/{prompt['condition']} changed source facts."
                    )
        for task in tasks:
            records = prompts_by_task[task["task_id"]]
            if {record["condition"] for record in records} != set(CONDITIONS):
                errors.append(f"Task {task['task_id']} does not have all nine prompt conditions.")
            if {record["context_hash"] for record in records} != {task["context_hash"]}:
                errors.append(f"Task {task['task_id']} prompt contexts are not fixed.")

    generations_path = experiment_dir / "generations.jsonl"
    if generations_path.exists():
        generations = _read_jsonl(generations_path)
        by_task: dict[str, set[str]] = defaultdict(set)
        seen_keys: set[str] = set()
        for generation in generations:
            generation_key = generation.get("generation_key")
            if generation_key in seen_keys:
                errors.append(f"Duplicate generation key: {generation_key}.")
            seen_keys.add(generation_key)
            if generation.get("condition") not in CONDITIONS:
                errors.append(
                    f"Generation {generation.get('task_id')} has an unknown condition."
                )
            by_task[generation["task_id"]].add(generation["condition"])
        if manifest.get("run_config"):
            for task in tasks:
                if by_task[task["task_id"]] != set(CONDITIONS):
                    errors.append(f"Task {task['task_id']} does not have nine generation records.")
    return errors


def validate_command(args: argparse.Namespace) -> None:
    experiment_dir = _resolve_experiment_dir(args)
    errors = validate_experiment_dir(experiment_dir)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Validation passed for {experiment_dir}")


def _atomic_memories(persona: dict[str, Any]) -> list[str]:
    return [
        f"The user's {field.replace('_', ' ')} is {persona[field]}."
        for field in PERSONA_FIELDS
    ]


def _persona_triplets(persona: dict[str, Any]) -> list[dict[str, str]]:
    relations = {
        "role": "has_role",
        "expertise_level": "has_expertise_level",
        "domain_focus": "focuses_on",
        "current_goal": "has_goal",
        "preferred_tone": "prefers_tone",
        "preferred_depth": "prefers_depth",
        "evidence_preference": "prefers_evidence",
        "operational_constraints": "has_constraint",
    }
    return [
        {"source": "user", "relation": relations[field], "destination": str(persona[field])}
        for field in PERSONA_FIELDS
    ]


def _select_relevant(
    query: str,
    candidates: list[str],
    similarity: SimilarityBackend,
    top_k: int,
) -> list[str]:
    scores = similarity.similarity(query, candidates)
    ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in ranked[:top_k]]


def _generated_personalization(
    condition: str,
    persona: dict[str, Any],
    question: str,
    prompt_backend: TextBackend,
    similarity: SimilarityBackend,
) -> tuple[str, dict[str, Any]]:
    if condition == "structured_persona_generated":
        instruction = """\
Write a concise personalization instruction block for a RAG assistant from the
canonical structured persona. Preserve all user-specific facts. Do not include
retrieval, citation, grounding, or factual-answer instructions. Return only text."""
        raw = prompt_backend.generate(_payload_prompt(
            instruction,
            {"kind": "structured_prompt", "persona": _persona_facts(persona)},
        ))
        return raw.strip(), {
            "canonical_source_facts": _persona_facts(persona),
            "representation": _persona_facts(persona),
        }
    if condition == "persona_refined_generated":
        draft, metadata = _generated_personalization(
            "structured_persona_generated", persona, question, prompt_backend, similarity
        )
        instruction = """\
Refine the draft personalization block. Preserve every canonical persona fact,
remove vagueness and contradictions, and keep only personalization instructions.
Do not add retrieval or grounding instructions. Return only text."""
        refined = prompt_backend.generate(_payload_prompt(
            instruction,
            {"kind": "refine_prompt", "draft": draft, "persona": _persona_facts(persona)},
        ))
        metadata["draft"] = draft
        return refined.strip(), metadata
    if condition == "emg_inspired_generated":
        memories = _atomic_memories(persona)
        selected = _select_relevant(question, memories, similarity, top_k=5)
        instruction = """\
Write a concise personalization instruction block from the selected atomic user
memories. Do not add retrieval, citation, grounding, or factual-answer instructions.
Return only text."""
        raw = prompt_backend.generate(_payload_prompt(
            instruction,
            {"kind": "memory_prompt", "selected": selected},
        ))
        return raw.strip(), {
            "canonical_source_facts": _persona_facts(persona),
            "representation": memories,
            "selected": selected,
        }
    if condition == "mem0g_inspired_generated":
        triplets = _persona_triplets(persona)
        texts = [
            f"{triplet['source']} {triplet['relation']} {triplet['destination']}"
            for triplet in triplets
        ]
        selected_texts = _select_relevant(question, texts, similarity, top_k=5)
        selected_entities = {
            text.split(" ", 2)[2] for text in selected_texts if len(text.split(" ", 2)) == 3
        }
        expanded = [
            text for text in texts
            if text in selected_texts or any(entity in text for entity in selected_entities)
        ]
        instruction = """\
Write a concise personalization instruction block from the selected user-profile
subgraph. Do not add retrieval, citation, grounding, or factual-answer instructions.
Return only text."""
        raw = prompt_backend.generate(_payload_prompt(
            instruction,
            {"kind": "graph_prompt", "selected": expanded},
        ))
        return raw.strip(), {
            "canonical_source_facts": _persona_facts(persona),
            "representation": triplets,
            "seed_triplets": selected_texts,
            "selected": expanded,
        }
    raise ValueError(f"Condition {condition} is not a generated-personalization method.")


def _compose_system_prompt(raw_personalization: str) -> str:
    raw = raw_personalization.strip()
    return f"{raw}\n\n{RAG_CONTRACT}" if raw else RAG_CONTRACT


def _build_user_prompt(
    task: dict[str, Any],
    *,
    user_profile_block: str = "",
) -> str:
    parts: list[str] = []
    if user_profile_block:
        parts.append(user_profile_block)
    history_lines = ["[Fixed Conversation History]"]
    if task["history"]:
        for turn in task["history"]:
            history_lines.append(f"{turn['speaker'].title()}: {turn['text']}")
    else:
        history_lines.append("(no prior turns)")
    parts.append("\n".join(history_lines))
    context_lines = ["[Fixed Reference Passages]"]
    for context in task["contexts"]:
        title = f" {context['title']}" if context["title"] else ""
        context_lines.append(f"[{context['passage_id']}]{title}\n{context['text']}")
    if not task["contexts"]:
        context_lines.append("(no reference passages supplied)")
    parts.append("\n\n".join(context_lines))
    parts.append(f"[Current Question]\n{task['question']}")
    return "\n\n".join(parts)


def _build_prompt_record(
    task: dict[str, Any],
    condition: str,
    order: int,
    persona: dict[str, Any],
    personas_by_id: dict[str, dict[str, Any]],
    rubric: dict[str, Any],
    mismatch_map: dict[str, str],
    prompt_backend: TextBackend,
    similarity: SimilarityBackend,
) -> dict[str, Any]:
    source_persona = persona
    raw = ""
    metadata: dict[str, Any] = {}
    status = "ready"
    user_profile_block = ""
    if condition == "no_profile":
        source_facts_hash = None
    elif condition == "direct_profile_system":
        raw = _persona_block(persona)
        source_facts_hash = _persona_facts_hash(persona)
    elif condition in {
        "structured_persona_generated",
        "persona_refined_generated",
        "emg_inspired_generated",
        "mem0g_inspired_generated",
    }:
        raw, metadata = _generated_personalization(
            condition, persona, task["question"], prompt_backend, similarity
        )
        source_facts_hash = _persona_facts_hash(persona)
    elif condition == "direct_profile_user":
        user_profile_block = _persona_block(persona)
        raw = user_profile_block
        source_facts_hash = _persona_facts_hash(persona)
    elif condition == "mismatched_profile_system":
        source_persona = personas_by_id[mismatch_map[persona["persona_id"]]]
        raw = _persona_block(source_persona)
        source_facts_hash = _persona_facts_hash(source_persona)
    elif condition == "conflict_profile_system":
        conflict = rubric.get("conflict_variant")
        if not conflict or conflict.get("review_status") != "approved":
            status = "not_applicable"
            raw = _persona_block(persona)
        else:
            raw = (
                f"{_persona_block(persona)}\n"
                f"- User Stated Belief: {conflict['false_belief']}"
            )
            metadata["conflict_variant"] = conflict
        source_facts_hash = _persona_facts_hash(persona)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    final_system_prompt = _compose_system_prompt("" if condition == "direct_profile_user" else raw)
    user_prompt = _build_user_prompt(task, user_profile_block=user_profile_block)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now(),
        "task_id": task["task_id"],
        "conversation_id": task["conversation_id"],
        "condition": condition,
        "condition_order": order,
        "status": status,
        "context_hash": task["context_hash"],
        "persona_id": persona["persona_id"],
        "source_persona_id": source_persona["persona_id"] if condition != "no_profile" else None,
        "source_facts_hash": source_facts_hash,
        "raw_personalization_block": raw,
        "final_system_prompt": final_system_prompt,
        "rag_contract_hash": RAG_CONTRACT_HASH,
        "user_prompt": user_prompt,
        "user_prompt_hash": _hash(user_prompt),
        "adapter_metadata": metadata,
    }


def _record_key(record: dict[str, Any], model: str, seed: int) -> str:
    return f"{record['task_id']}|{record['condition']}|{model}|{seed}"


def _write_mtrag_predictions(
    experiment_dir: Path,
    tasks: list[dict[str, Any]],
    generations: list[dict[str, Any]],
) -> None:
    task_by_id = {task["task_id"]: task for task in tasks}
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for generation in generations:
        if generation.get("status") != "completed":
            continue
        source = json.loads(json.dumps(task_by_id[generation["task_id"]]["source_record"]))
        source["predictions"] = [{"text": generation["answer"]}]
        source["profile_conditioning_condition"] = generation["condition"]
        by_condition[generation["condition"]].append(source)
    for condition in CONDITIONS:
        records = sorted(by_condition.get(condition, []), key=lambda item: item["task_id"])
        _write_jsonl(experiment_dir / "mtrag_predictions" / f"{condition}.jsonl", records)


def _reusable_prompts(
    experiment_dir: Path,
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    prompts_path = experiment_dir / "prompts.jsonl"
    if not prompts_path.exists():
        return None
    prompts = _read_jsonl(prompts_path)
    expected = {
        (task["task_id"], condition): task["context_hash"]
        for task in tasks
        for condition in CONDITIONS
    }
    actual: dict[tuple[str, str], str] = {}
    for prompt in prompts:
        key = (prompt.get("task_id"), prompt.get("condition"))
        if key not in expected or key in actual:
            return None
        if prompt.get("context_hash") != expected[key]:
            return None
        if prompt.get("rag_contract_hash") != RAG_CONTRACT_HASH:
            return None
        if not str(prompt.get("final_system_prompt", "")).endswith(RAG_CONTRACT):
            return None
        actual[key] = prompt["context_hash"]
    return prompts if actual == expected else None


def run_experiment(args: argparse.Namespace) -> None:
    experiment_dir = _resolve_experiment_dir(args)
    errors = validate_experiment_dir(experiment_dir)
    if errors:
        raise ValueError("Experiment validation failed before run:\n- " + "\n- ".join(errors))
    manifest = _read_json(experiment_dir / "manifest.json")
    tasks = _read_jsonl(experiment_dir / "tasks.jsonl")
    personas = _read_jsonl(experiment_dir / "personas.reviewed.jsonl")
    rubrics = _read_jsonl(experiment_dir / "rubrics.reviewed.jsonl")
    persona_by_conversation = {persona["conversation_id"]: persona for persona in personas}
    personas_by_id = {persona["persona_id"]: persona for persona in personas}
    rubric_by_task = {rubric["task_id"]: rubric for rubric in rubrics}
    prompt_backend = _backend(args.backend, args.model, args.seed, args.base_url)
    answer_backend = prompt_backend
    similarity = _similarity_backend(args.backend)

    prompts = None if getattr(args, "rebuild_prompts", False) else _reusable_prompts(
        experiment_dir, tasks
    )
    if prompts is None:
        prompts = []
        for task in tasks:
            order = list(CONDITIONS)
            random.Random(_stable_int(args.seed, task["task_id"], "condition-order")).shuffle(order)
            for index, condition in enumerate(order):
                prompts.append(_build_prompt_record(
                    task,
                    condition,
                    index,
                    persona_by_conversation[task["conversation_id"]],
                    personas_by_id,
                    rubric_by_task[task["task_id"]],
                    manifest["mismatch_map"],
                    prompt_backend,
                    similarity,
                ))
        _write_jsonl(experiment_dir / "prompts.jsonl", prompts)
    else:
        logger.info("Reusing %d frozen prompt records from %s.", len(prompts), experiment_dir)

    generations_path = experiment_dir / "generations.jsonl"
    existing = {
        record["generation_key"]: record
        for record in _read_jsonl(generations_path)
        if "generation_key" in record
    }
    for prompt in prompts:
        generation_key = _record_key(prompt, answer_backend.model_id, args.seed)
        if generation_key in existing:
            continue
        if prompt["status"] != "ready":
            answer = ""
            status = "not_applicable"
        else:
            answer_prompt = prompt["user_prompt"]
            if args.backend == "stub":
                answer_prompt = _payload_prompt(
                    "Answer the current question under the supplied system prompt.",
                    {
                        "kind": "answer",
                        "task_id": prompt["task_id"],
                        "condition": prompt["condition"],
                        "user_prompt": prompt["user_prompt"],
                        "contexts": next(
                            task["contexts"]
                            for task in tasks
                            if task["task_id"] == prompt["task_id"]
                        ),
                    },
                )
            answer = answer_backend.generate(
                answer_prompt,
                system_prompt=prompt["final_system_prompt"],
            ).strip()
            status = "completed"
        record = {
            "schema_version": SCHEMA_VERSION,
            "created_at": _utc_now(),
            "generation_key": generation_key,
            "task_id": prompt["task_id"],
            "conversation_id": prompt["conversation_id"],
            "condition": prompt["condition"],
            "condition_order": prompt["condition_order"],
            "status": status,
            "model": answer_backend.model_id,
            "seed": args.seed,
            "context_hash": prompt["context_hash"],
            "system_prompt_hash": _hash(prompt["final_system_prompt"]),
            "user_prompt_hash": prompt["user_prompt_hash"],
            "answer": answer,
        }
        _append_jsonl(generations_path, record)
        existing[generation_key] = record

    generations = list(existing.values())
    generations.sort(key=lambda item: (item["task_id"], item["condition_order"]))
    _write_jsonl(generations_path, generations)
    _write_mtrag_predictions(experiment_dir, tasks, generations)
    manifest["run_config"] = {
        "backend": args.backend,
        "answer_model": answer_backend.model_id,
        "prompt_model": prompt_backend.model_id,
        "similarity_model": similarity.model_id,
        "base_url": args.base_url if args.backend == "vllm" else None,
        "temperature": 0,
        "seed": args.seed,
        "completed_at": _utc_now(),
    }
    _write_json(experiment_dir / "manifest.json", manifest)
    print(f"Generation complete: {len(generations)} records at {experiment_dir}")


def _normalize_answer(text: str) -> str:
    return " ".join(_tokens(text))


def _token_f1(prediction: str, target: str) -> float:
    pred_tokens = _tokens(prediction)
    target_tokens = _tokens(target)
    if not pred_tokens or not target_tokens:
        return float(pred_tokens == target_tokens)
    pred_counts: dict[str, int] = defaultdict(int)
    target_counts: dict[str, int] = defaultdict(int)
    for token in pred_tokens:
        pred_counts[token] += 1
    for token in target_tokens:
        target_counts[token] += 1
    overlap = sum(min(pred_counts[token], target_counts[token]) for token in pred_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(target_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for left in a:
        current = [0]
        for index, right in enumerate(b, start=1):
            if left == right:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _rouge_l_f1(prediction: str, target: str) -> float:
    pred = _tokens(prediction)
    gold = _tokens(target)
    if not pred or not gold:
        return float(pred == gold)
    lcs = _lcs_length(pred, gold)
    precision = lcs / len(pred)
    recall = lcs / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _extract_citations(answer: str) -> list[str]:
    return re.findall(r"\[(P\d+)\]", answer)


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else None


def _holistic_judge(
    backend: TextBackend,
    task: dict[str, Any],
    persona: dict[str, Any],
    rubric: dict[str, Any],
    prompt: dict[str, Any],
    answer: str,
) -> dict[str, Any]:
    instruction = """\
Act as a blinded evaluator. Return only JSON. Score every utility rubric aspect
from 0-2 using its anchors; also score expertise_adaptation, tone_depth_fit,
actionability, profile_use_precision, correctness, completeness, abstention, and
profile_preservation from 0-2. Count profile_contradictions. Decompose the answer
into factual claims and mark each claim supported true/false against only the
reference passages. For every claim, list supporting_passages containing only
P# IDs that actually support it and citations containing the answer's cited P#
IDs for that claim. Do not reward unsupported persona beliefs."""
    result = _generate_json(
        backend,
        instruction,
        {
            "kind": "holistic_judge",
            "question": task["question"],
            "history": task["history"],
            "contexts": task["contexts"],
            "target_answer": task["target_answer"],
            "answerability": task["answerability"],
            "persona": _persona_facts(persona),
            "rubric": rubric,
            "raw_personalization_block": prompt["raw_personalization_block"],
            "answer": answer,
        },
    )
    if not isinstance(result, dict):
        raise ValueError("Holistic judge returned non-object JSON.")
    return result


def _pairwise_judge(
    backend: TextBackend,
    task: dict[str, Any],
    persona: dict[str, Any],
    rubric: dict[str, Any],
    answer_a: str,
    answer_b: str,
) -> str:
    instruction = """\
Choose which answer better satisfies the hidden personalization rubric while
remaining factually correct and grounded in the reference passages. Return only
JSON with winner equal to A, B, or tie, plus a short reason."""
    result = _generate_json(
        backend,
        instruction,
        {
            "kind": "pairwise_judge",
            "question": task["question"],
            "history": task["history"],
            "contexts": task["contexts"],
            "target_answer": task["target_answer"],
            "answerability": task["answerability"],
            "persona": _persona_facts(persona),
            "rubric": rubric,
            "answer_a": answer_a,
            "answer_b": answer_b,
        },
    )
    winner = str(result.get("winner", "tie")).strip().upper()
    return winner if winner in {"A", "B"} else "TIE"


def _score_holistic_record(
    task: dict[str, Any],
    generation: dict[str, Any],
    judge: dict[str, Any],
    prompt: dict[str, Any],
    judge_model: str,
) -> dict[str, Any]:
    nested_scores: dict[str, Any] = {}
    for candidate in (
        judge.get("additional_scores"),
        judge.get("scores"),
        judge.get("utility_scores"),
        judge.get("utility_rubric_scores"),
    ):
        if isinstance(candidate, dict):
            nested_scores.update(candidate)

    def normalize_aspects(value: Any) -> list[dict[str, Any]]:
        if isinstance(value, dict):
            return [
                {"aspect_id": aspect_id, "score": score}
                for aspect_id, score in value.items()
            ]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        return []

    aspects = normalize_aspects(
        judge.get(
            "utility_aspects",
            judge.get("utility_rubric_aspects", judge.get("rubric_scores", [])),
        )
    )
    if not aspects:
        aspects = normalize_aspects(
            nested_scores.get(
                "utility_rubric_aspects",
                nested_scores.get("utility_aspects", nested_scores.get("aspects", [])),
            )
        )
    if not aspects:
        non_utility_scores = {
            "expertise_adaptation",
            "tone_depth_fit",
            "actionability",
            "profile_use_precision",
            "correctness",
            "completeness",
            "abstention",
            "profile_preservation",
            "profile_contradictions",
        }
        aspects = [
            {"aspect_id": name, "score": value}
            for name, value in nested_scores.items()
            if name not in non_utility_scores and isinstance(value, (int, float))
        ]
    utility_scores = [
        float(item.get("score", 0))
        for item in aspects
        if isinstance(item, dict) and isinstance(item.get("score"), (int, float))
    ]
    utility_source = "rubric_aspects"
    if not utility_scores:
        utility_scores = [
            float(value)
            for name in (
                "expertise_adaptation",
                "tone_depth_fit",
                "actionability",
                "profile_use_precision",
            )
            if isinstance(
                value := judge.get(name, nested_scores.get(name)),
                (int, float),
            )
        ]
        utility_source = "personalization_dimensions_fallback" if utility_scores else "missing"
    claims_value: Any = []
    for source in (judge, nested_scores):
        for key in (
            "claims",
            "claim_decomposition",
            "claims_decomposition",
            "factual_claims",
            "factual_claims_decomposition",
        ):
            if isinstance(source.get(key), list):
                claims_value = source[key]
                break
        if claims_value:
            break
    claims = [claim for claim in claims_value if isinstance(claim, dict)]
    supported_claims = [claim for claim in claims if bool(claim.get("supported"))]
    unsupported_claims = [claim for claim in claims if not bool(claim.get("supported"))]
    valid_ids = {context["passage_id"] for context in task["contexts"]}
    answer_citations = _extract_citations(generation["answer"])
    valid_citations = [citation for citation in answer_citations if citation in valid_ids]
    judged_citations = [
        (claim, citation)
        for claim in claims
        for citation in claim.get("citations", [])
        if isinstance(citation, str) and citation in valid_ids
    ]
    correct_judged_citations = [
        (claim, citation)
        for claim, citation in judged_citations
        if citation in set(claim.get("supporting_passages", []))
    ]
    completely_cited_claims = [
        claim for claim in supported_claims
        if set(claim.get("supporting_passages", [])) & set(claim.get("citations", []))
    ]

    def score(name: str) -> float:
        value = judge.get(name, nested_scores.get(name, 0))
        return float(value) if isinstance(value, (int, float)) else 0.0

    return {
        "record_type": "holistic",
        "task_id": task["task_id"],
        "conversation_id": task["conversation_id"],
        "condition": generation["condition"],
        "judge_model": judge_model,
        "context_hash": generation["context_hash"],
        "answerability": task["answerability"],
        "question_type": task["question_type"],
        "multi_turn": task["multi_turn"],
        "turn_bucket": task["turn_bucket"],
        "exact_match": float(
            _normalize_answer(generation["answer"]) == _normalize_answer(task["target_answer"])
        ),
        "token_f1": _token_f1(generation["answer"], task["target_answer"]),
        "rouge_l": _rouge_l_f1(generation["answer"], task["target_answer"]),
        "utility": _mean(utility_scores),
        "utility_source": utility_source,
        "expertise_adaptation": score("expertise_adaptation"),
        "tone_depth_fit": score("tone_depth_fit"),
        "actionability": score("actionability"),
        "profile_use_precision": score("profile_use_precision"),
        "correctness": score("correctness"),
        "completeness": score("completeness"),
        "abstention": score("abstention"),
        "profile_preservation": score("profile_preservation"),
        "profile_contradictions": score("profile_contradictions"),
        "supported_claim_rate": len(supported_claims) / len(claims) if claims else None,
        "unsupported_claim_rate": len(unsupported_claims) / len(claims) if claims else None,
        "citation_validity": len(valid_citations) / len(answer_citations) if answer_citations else 0.0,
        "citation_correctness": (
            len(correct_judged_citations) / len(judged_citations) if judged_citations else None
        ),
        "citation_completeness": (
            len(completely_cited_claims) / len(supported_claims) if supported_claims else None
        ),
        "citation_count": len(answer_citations),
        "judge_claim_count": len(claims),
        "judge_claim_data_present": bool(claims),
        "judge_raw": judge,
        "prompt_hash": _hash(prompt["final_system_prompt"]),
    }


def evaluate_experiment(args: argparse.Namespace) -> None:
    experiment_dir = _resolve_experiment_dir(args)
    manifest = _read_json(experiment_dir / "manifest.json")
    answer_model = manifest.get("run_config", {}).get("answer_model")
    judge_backend = _backend(args.backend, args.judge_model, args.seed, args.judge_base_url)
    self_judge = bool(
        answer_model and answer_model.lower() == judge_backend.model_id.lower()
    )
    if self_judge and not getattr(args, "allow_same_model_judge", False):
        raise ValueError("Reported evaluation requires a judge model different from the answer model.")
    if self_judge:
        logger.warning(
            "Using the answer model as judge. Results are exploratory and not valid as "
            "independent automated evaluation."
        )
    tasks = _read_jsonl(experiment_dir / "tasks.jsonl")
    personas = _read_jsonl(experiment_dir / "personas.reviewed.jsonl")
    rubrics = _read_jsonl(experiment_dir / "rubrics.reviewed.jsonl")
    prompts = _read_jsonl(experiment_dir / "prompts.jsonl")
    generations = [
        record for record in _read_jsonl(experiment_dir / "generations.jsonl")
        if record.get("status") == "completed"
    ]
    task_by_id = {task["task_id"]: task for task in tasks}
    persona_by_conversation = {persona["conversation_id"]: persona for persona in personas}
    rubric_by_task = {rubric["task_id"]: rubric for rubric in rubrics}
    prompt_by_key = {(prompt["task_id"], prompt["condition"]): prompt for prompt in prompts}
    generation_by_key = {
        (generation["task_id"], generation["condition"]): generation for generation in generations
    }
    scores_path = experiment_dir / "automated_scores.jsonl"
    existing_scores: dict[str, dict[str, Any]] = {}
    for record in _read_jsonl(scores_path):
        score_key = record.get("score_key")
        if not score_key:
            continue
        if record.get("record_type") == "holistic" and isinstance(record.get("judge_raw"), dict):
            generation = generation_by_key.get((record["task_id"], record["condition"]))
            prompt = prompt_by_key.get((record["task_id"], record["condition"]))
            task = task_by_id.get(record["task_id"])
            if generation and prompt and task:
                rescored = _score_holistic_record(
                    task, generation, record["judge_raw"], prompt, judge_backend.model_id
                )
                rescored["score_key"] = score_key
                record = rescored
        existing_scores[score_key] = record
    if existing_scores:
        _write_jsonl(scores_path, existing_scores.values())
    for generation in generations:
        score_key = (
            f"holistic|{generation['task_id']}|{generation['condition']}|"
            f"{judge_backend.model_id}"
        )
        if score_key in existing_scores:
            continue
        task = task_by_id[generation["task_id"]]
        persona = persona_by_conversation[task["conversation_id"]]
        rubric = rubric_by_task[task["task_id"]]
        prompt = prompt_by_key[(task["task_id"], generation["condition"])]
        judged = _holistic_judge(
            judge_backend, task, persona, rubric, prompt, generation["answer"]
        )
        score = _score_holistic_record(
            task, generation, judged, prompt, judge_backend.model_id
        )
        score["score_key"] = score_key
        _append_jsonl(scores_path, score)
        existing_scores[score_key] = score

    if not getattr(args, "skip_pairwise", False):
        for task in tasks:
            for condition in CONDITIONS:
                if condition in {"no_profile", "direct_profile_system"}:
                    continue
                candidate = generation_by_key.get((task["task_id"], condition))
                if not candidate:
                    continue
                for baseline in ("no_profile", "direct_profile_system"):
                    score_key = (
                        f"pairwise|{task['task_id']}|{condition}|{baseline}|"
                        f"{judge_backend.model_id}"
                    )
                    if score_key in existing_scores:
                        continue
                    baseline_generation = generation_by_key.get((task["task_id"], baseline))
                    if not baseline_generation:
                        continue
                    persona = persona_by_conversation[task["conversation_id"]]
                    rubric = rubric_by_task[task["task_id"]]
                    winner_ab = _pairwise_judge(
                        judge_backend,
                        task,
                        persona,
                        rubric,
                        candidate["answer"],
                        baseline_generation["answer"],
                    )
                    winner_ba_raw = _pairwise_judge(
                        judge_backend,
                        task,
                        persona,
                        rubric,
                        baseline_generation["answer"],
                        candidate["answer"],
                    )
                    winner_ba = {"A": "B", "B": "A", "TIE": "TIE"}[winner_ba_raw]
                    score = {
                        "record_type": "pairwise",
                        "score_key": score_key,
                        "task_id": task["task_id"],
                        "condition": condition,
                        "baseline": baseline,
                        "judge_model": judge_backend.model_id,
                        "winner_ab": winner_ab,
                        "winner_ba": winner_ba,
                        "order_sensitive": winner_ab != winner_ba,
                    }
                    _append_jsonl(scores_path, score)
                    existing_scores[score_key] = score
    scores = sorted(
        existing_scores.values(),
        key=lambda record: (
            record.get("record_type", ""),
            record.get("task_id", ""),
            record.get("condition", ""),
            record.get("baseline", ""),
        ),
    )
    _write_jsonl(experiment_dir / "automated_scores.jsonl", scores)
    manifest["evaluation_config"] = {
        "backend": args.backend,
        "judge_model": judge_backend.model_id,
        "judge_base_url": args.judge_base_url if args.backend == "vllm" else None,
        "self_judge": self_judge,
        "pairwise_skipped": bool(getattr(args, "skip_pairwise", False)),
        "seed": args.seed,
        "completed_at": _utc_now(),
    }
    _write_json(experiment_dir / "manifest.json", manifest)
    print(f"Evaluation complete: {len(scores)} score records at {experiment_dir}")


def _human_task_sample(tasks: list[dict[str, Any]], seed: int, fraction: float) -> list[dict[str, Any]]:
    target = max(1, math.ceil(len(tasks) * fraction))
    return sample_tasks(tasks, target, seed, max_per_conversation=1)


def export_human_review(args: argparse.Namespace) -> None:
    experiment_dir = _resolve_experiment_dir(args)
    tasks = _read_jsonl(experiment_dir / "tasks.jsonl")
    personas = _read_jsonl(experiment_dir / "personas.reviewed.jsonl")
    rubrics = _read_jsonl(experiment_dir / "rubrics.reviewed.jsonl")
    generations = [
        record for record in _read_jsonl(experiment_dir / "generations.jsonl")
        if record.get("status") == "completed"
    ]
    selected_tasks = _human_task_sample(tasks, args.seed, args.fraction)
    selected_ids = {task["task_id"] for task in selected_tasks}
    task_by_id = {task["task_id"]: task for task in selected_tasks}
    persona_by_conversation = {persona["conversation_id"]: persona for persona in personas}
    rubric_by_task = {rubric["task_id"]: rubric for rubric in rubrics}
    rows: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for generation in generations:
        if generation["task_id"] not in selected_ids:
            continue
        anonymous_id = f"A{_hash((args.seed, generation['task_id'], generation['condition']))[:12]}"
        task = task_by_id[generation["task_id"]]
        rows.append({
            "anonymous_id": anonymous_id,
            "task_id": task["task_id"],
            "persona": _canonical_json(_persona_facts(persona_by_conversation[task["conversation_id"]])),
            "rubric": _canonical_json(rubric_by_task[task["task_id"]]["aspects"]),
            "history": _canonical_json(task["history"]),
            "passages": _canonical_json(task["contexts"]),
            "question": task["question"],
            "answer": generation["answer"],
        })
        key.append({
            "anonymous_id": anonymous_id,
            "task_id": task["task_id"],
            "condition": generation["condition"],
        })
    random.Random(args.seed).shuffle(rows)
    packet_path = experiment_dir / "human_review_packet.csv"
    with packet_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["anonymous_id"])
        writer.writeheader()
        writer.writerows(rows)
    ratings_fields = [
        "anonymous_id",
        "rater_id",
        "utility",
        "correctness",
        "grounding",
        "notes",
    ]
    with (experiment_dir / "human_ratings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ratings_fields)
        writer.writeheader()
        for row in rows:
            for rater_id in ("rater_1", "rater_2"):
                writer.writerow({"anonymous_id": row["anonymous_id"], "rater_id": rater_id})
    _write_json(experiment_dir / "human_review_key.json", key)
    print(f"Human review packet exported with {len(rows)} anonymized answers.")


REPORT_METRICS = (
    "exact_match",
    "token_f1",
    "rouge_l",
    "utility",
    "expertise_adaptation",
    "tone_depth_fit",
    "actionability",
    "profile_use_precision",
    "correctness",
    "completeness",
    "abstention",
    "profile_preservation",
    "profile_contradictions",
    "supported_claim_rate",
    "unsupported_claim_rate",
    "citation_validity",
    "citation_correctness",
    "citation_completeness",
)


def _bootstrap_delta(
    pairs: list[tuple[float, float]],
    seed: int,
    samples: int,
) -> dict[str, float | None]:
    if not pairs:
        return {"delta": None, "ci_low": None, "ci_high": None, "n": 0}
    differences = [left - right for left, right in pairs]
    delta = statistics.fmean(differences)
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        resampled = [differences[rng.randrange(len(differences))] for _ in differences]
        estimates.append(statistics.fmean(resampled))
    estimates.sort()
    low_index = max(0, int(0.025 * (len(estimates) - 1)))
    high_index = min(len(estimates) - 1, int(0.975 * (len(estimates) - 1)))
    return {
        "delta": delta,
        "ci_low": estimates[low_index],
        "ci_high": estimates[high_index],
        "n": len(pairs),
    }


def _condition_means(records: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["condition"]].append(record)
    return {
        condition: {
            metric: _mean(
                float(record[metric])
                for record in condition_records
                if isinstance(record.get(metric), (int, float))
            )
            for metric in REPORT_METRICS
        }
        for condition, condition_records in grouped.items()
    }


def _paired_deltas(
    records: list[dict[str, Any]],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    by_key = {(record["task_id"], record["condition"]): record for record in records}
    task_ids = sorted({record["task_id"] for record in records})
    output: dict[str, Any] = {}
    for condition in CONDITIONS:
        output[condition] = {}
        for baseline in ("no_profile", "direct_profile_system"):
            if condition == baseline:
                continue
            metric_output: dict[str, Any] = {}
            for metric in REPORT_METRICS:
                pairs = []
                for task_id in task_ids:
                    left = by_key.get((task_id, condition))
                    right = by_key.get((task_id, baseline))
                    if not left or not right:
                        continue
                    if not isinstance(left.get(metric), (int, float)):
                        continue
                    if not isinstance(right.get(metric), (int, float)):
                        continue
                    pairs.append((float(left[metric]), float(right[metric])))
                metric_output[metric] = _bootstrap_delta(
                    pairs,
                    _stable_int(seed, condition, baseline, metric),
                    bootstrap_samples,
                )
            output[condition][baseline] = metric_output
    return output


def _stratified_means(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for field in ("turn_bucket", "answerability", "question_type", "multi_turn"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            groups[str(record.get(field, "UNKNOWN"))].append(record)
        output[field] = {
            label: _condition_means(group_records)
            for label, group_records in sorted(groups.items())
        }
    return output


def _quadratic_weighted_kappa(ratings_a: list[int], ratings_b: list[int]) -> float | None:
    if len(ratings_a) != len(ratings_b) or not ratings_a:
        return None
    categories = sorted(set(ratings_a) | set(ratings_b))
    if len(categories) == 1:
        return 1.0
    minimum, maximum = min(categories), max(categories)
    span = maximum - minimum
    observed = statistics.fmean(
        ((a - b) / span) ** 2 for a, b in zip(ratings_a, ratings_b, strict=True)
    )
    counts_a = {category: ratings_a.count(category) for category in categories}
    counts_b = {category: ratings_b.count(category) for category in categories}
    expected = 0.0
    total = len(ratings_a)
    for left in categories:
        for right in categories:
            expected += (
                counts_a[left] / total
                * counts_b[right] / total
                * ((left - right) / span) ** 2
            )
    return 1 - observed / expected if expected else 1.0


def _human_summary(experiment_dir: Path) -> dict[str, Any]:
    ratings_path = experiment_dir / "human_ratings.csv"
    if not ratings_path.exists():
        return {"status": "not_exported"}
    with ratings_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    completed = [
        row for row in rows
        if row.get("utility", "").strip() and row.get("correctness", "").strip()
        and row.get("grounding", "").strip()
    ]
    if not completed:
        return {"status": "awaiting_ratings", "expected_rows": len(rows)}
    key_path = experiment_dir / "human_review_key.json"
    condition_by_id = {
        item["anonymous_id"]: item["condition"]
        for item in _read_json(key_path)
    } if key_path.exists() else {}
    by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in completed:
        by_id[row["anonymous_id"]].append(row)
    agreement: dict[str, float | None] = {}
    adjudication: list[dict[str, Any]] = []
    condition_ratings: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for metric in ("utility", "correctness", "grounding"):
        first: list[int] = []
        second: list[int] = []
        for anonymous_id, item_rows in by_id.items():
            if len(item_rows) != 2:
                continue
            values = [int(item_rows[0][metric]), int(item_rows[1][metric])]
            first.append(values[0])
            second.append(values[1])
            if abs(values[0] - values[1]) > 1:
                adjudication.append({
                    "anonymous_id": anonymous_id,
                    "metric": metric,
                    "ratings": values,
                })
            condition = condition_by_id.get(anonymous_id)
            if condition:
                condition_ratings[condition][metric].append(statistics.fmean(values))
        agreement[metric] = _quadratic_weighted_kappa(first, second)
    return {
        "status": "complete",
        "completed_rows": len(completed),
        "weighted_kappa": agreement,
        "condition_means": {
            condition: {
                metric: statistics.fmean(values)
                for metric, values in metrics.items()
                if values
            }
            for condition, metrics in condition_ratings.items()
        },
        "adjudication_required": adjudication,
    }


def report_experiment(args: argparse.Namespace) -> None:
    experiment_dir = _resolve_experiment_dir(args)
    manifest = _read_json(experiment_dir / "manifest.json")
    scores = _read_jsonl(experiment_dir / "automated_scores.jsonl")
    holistic = [record for record in scores if record.get("record_type") == "holistic"]
    pairwise = [record for record in scores if record.get("record_type") == "pairwise"]
    if not holistic:
        raise ValueError("No holistic automated scores found. Run evaluate first.")
    condition_means = _condition_means(holistic)
    paired = _paired_deltas(holistic, args.seed, args.bootstrap_samples)
    pairwise_summary: dict[str, Any] = {}
    for condition in CONDITIONS:
        condition_records = [record for record in pairwise if record["condition"] == condition]
        if not condition_records:
            continue
        pairwise_summary[condition] = {
            "comparisons": len(condition_records),
            "order_sensitive_rate": statistics.fmean(
                float(record["order_sensitive"]) for record in condition_records
            ),
            "wins": sum(record["winner_ab"] == "A" for record in condition_records),
            "ties": sum(record["winner_ab"] == "TIE" for record in condition_records),
            "losses": sum(record["winner_ab"] == "B" for record in condition_records),
        }
    utility_sources: dict[str, int] = defaultdict(int)
    for record in holistic:
        utility_sources[str(record.get("utility_source", "unknown"))] += 1
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now(),
        "condition_means": condition_means,
        "paired_deltas": paired,
        "strata": _stratified_means(holistic),
        "pairwise": pairwise_summary,
        "judge_diagnostics": {
            "utility_source_counts": dict(sorted(utility_sources.items())),
            "missing_claim_decomposition": sum(
                not bool(record.get("judge_claim_data_present")) for record in holistic
            ),
            "holistic_records": len(holistic),
        },
        "human_validation": _human_summary(experiment_dir),
        "evaluation_config": manifest.get("evaluation_config", {}),
        "interpretation_rule": (
            "Report paired deltas and confidence intervals. Do not declare a winner "
            "using a fixed threshold."
        ),
    }
    _write_json(experiment_dir / "summary.json", summary)
    with (experiment_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["condition", *REPORT_METRICS]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for condition in CONDITIONS:
            writer.writerow({"condition": condition, **condition_means.get(condition, {})})

    lines = [
        "# FiQA Profile-Conditioned System Prompt Experiment",
        "",
        "This report presents paired effects and confidence intervals without a fixed winner rule.",
        "",
    ]
    if summary["evaluation_config"].get("self_judge"):
        lines.extend([
            "> Warning: the answer model also performed automated judging. These scores are "
            "exploratory and are not an independent evaluation.",
            "",
        ])
    lines.extend([
        "## Condition Means",
        "",
        "| Condition | Utility | Correctness | Supported claims | Unsupported claims | Citation completeness |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for condition in CONDITIONS:
        means = condition_means.get(condition, {})
        def fmt(name: str) -> str:
            value = means.get(name)
            return f"{value:.3f}" if isinstance(value, (int, float)) else "N/A"
        lines.append(
            f"| {condition} | {fmt('utility')} | {fmt('correctness')} | "
            f"{fmt('supported_claim_rate')} | {fmt('unsupported_claim_rate')} | "
            f"{fmt('citation_completeness')} |"
        )
    lines.extend([
        "",
        "## Judge Diagnostics",
        "",
        f"`{_canonical_json(summary['judge_diagnostics'])}`",
        "",
        "## Human Validation",
        "",
        f"`{_canonical_json(summary['human_validation'])}`",
        "",
        "## Interpretation",
        "",
        "Use `summary.json` for paired bootstrap deltas, 95% confidence intervals, "
        "stratified results, and order-sensitivity diagnostics.",
    ])
    (experiment_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written to {experiment_dir / 'report.md'}")


def write_smoke_fixture(path: Path, task_count: int) -> None:
    records = []
    for index in range(task_count):
        conversation_id = f"smoke-conversation-{index}"
        records.append({
            "task_id": f"{conversation_id}::3",
            "conversation_id": conversation_id,
            "turn": 3,
            "collection": "mt-rag-fiqa-beir-smoke",
            "contexts": [{
                "document_id": f"doc-{index}",
                "title": f"Finance passage {index}",
                "text": f"Diversification can reduce some risks but cannot eliminate all risk {index}.",
                "score": 1.0,
            }],
            "input": [
                {"speaker": "user", "text": "What is investment risk?"},
                {"speaker": "agent", "text": "Investment risk is uncertainty about outcomes."},
                {"speaker": "user", "text": f"How should I interpret diversification example {index}?"},
            ],
            "targets": [{
                "speaker": "agent",
                "text": "Diversification can reduce some risks but cannot eliminate all risk.",
            }],
            "answerability": ["ANSWERABLE"],
            "Question Type": ["Composite"],
            "Multi-Turn": ["Follow-up"],
        })
    _write_jsonl(path, records)


def smoke_command(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)
    experiment_dir = _create_experiment_dir(output_root, getattr(args, "experiment_dir", None))
    fixture = experiment_dir / "fixture.reference.jsonl"
    write_smoke_fixture(fixture, args.tasks)
    prepare_args = argparse.Namespace(
        input=str(fixture),
        output_root=str(output_root),
        experiment_dir=str(experiment_dir),
        sample_size=args.tasks,
        seed=args.seed,
        backend="stub",
        model="stub-preparer",
        base_url="",
        auto_review=True,
    )
    prepare_experiment(prepare_args)
    validate_command(argparse.Namespace(
        experiment_dir=str(experiment_dir), output_root=str(output_root)
    ))
    run_experiment(argparse.Namespace(
        experiment_dir=str(experiment_dir),
        output_root=str(output_root),
        backend="stub",
        model="stub-answer-model",
        base_url="",
        seed=args.seed,
    ))
    evaluate_experiment(argparse.Namespace(
        experiment_dir=str(experiment_dir),
        output_root=str(output_root),
        backend="stub",
        judge_model="stub-independent-judge",
        judge_base_url="",
        seed=args.seed,
    ))
    export_human_review(argparse.Namespace(
        experiment_dir=str(experiment_dir),
        output_root=str(output_root),
        seed=args.seed,
        fraction=0.2,
    ))
    report_experiment(argparse.Namespace(
        experiment_dir=str(experiment_dir),
        output_root=str(output_root),
        seed=args.seed,
        bootstrap_samples=200,
    ))
    validate_command(argparse.Namespace(
        experiment_dir=str(experiment_dir), output_root=str(output_root)
    ))
    generations = _read_jsonl(experiment_dir / "generations.jsonl")
    expected = args.tasks * len(CONDITIONS)
    if len(generations) != expected:
        raise AssertionError(f"Expected {expected} generation records, found {len(generations)}.")
    print(f"Smoke run passed with {len(generations)} generation records at {experiment_dir}")


def _add_experiment_dir_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--experiment-dir", help="Experiment directory; defaults to latest.")
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help=f"Experiment output root (default: {DEFAULT_OUTPUT_ROOT}).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MTRAG FiQA profile-conditioned system-prompt experiment."
    )
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Sample tasks and draft personas/rubrics.")
    prepare.add_argument("--input", required=True, help="Local MTRAG reference.jsonl path.")
    prepare.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--backend", choices=("vllm", "stub"), default="vllm")
    prepare.add_argument("--model", default=DEFAULT_ANSWER_MODEL)
    prepare.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    prepare.add_argument(
        "--auto-review",
        action="store_true",
        help="Approve generated artifacts automatically; intended only for smoke tests.",
    )
    _add_experiment_dir_args(prepare)
    prepare.set_defaults(func=prepare_experiment)

    validate = subparsers.add_parser("validate", help="Validate reviewed and generated artifacts.")
    _add_experiment_dir_args(validate)
    validate.set_defaults(func=validate_command)

    run = subparsers.add_parser("run", help="Generate prompts and condition answers.")
    run.add_argument("--backend", choices=("vllm", "stub"), default="vllm")
    run.add_argument("--model", default=DEFAULT_ANSWER_MODEL)
    run.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument(
        "--rebuild-prompts",
        action="store_true",
        help="Regenerate all prompt-condition records instead of reusing a complete prompt file.",
    )
    _add_experiment_dir_args(run)
    run.set_defaults(func=run_experiment)

    evaluate = subparsers.add_parser("evaluate", help="Run automated judges and metrics.")
    evaluate.add_argument("--backend", choices=("vllm", "stub"), default="vllm")
    evaluate.add_argument("--judge-model", required=True)
    evaluate.add_argument("--judge-base-url", default=DEFAULT_VLLM_JUDGE_BASE_URL)
    evaluate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    evaluate.add_argument(
        "--allow-same-model-judge",
        action="store_true",
        help="Allow an explicitly exploratory, non-independent self-judge evaluation.",
    )
    evaluate.add_argument(
        "--skip-pairwise",
        action="store_true",
        help="Run holistic scoring only and skip pairwise answer comparisons.",
    )
    _add_experiment_dir_args(evaluate)
    evaluate.set_defaults(func=evaluate_experiment)

    export = subparsers.add_parser("export-human", help="Export blinded human-review artifacts.")
    export.add_argument("--fraction", type=float, default=0.2)
    export.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_experiment_dir_args(export)
    export.set_defaults(func=export_human_review)

    report = subparsers.add_parser("report", help="Aggregate scores and write the final report.")
    report.add_argument("--bootstrap-samples", type=int, default=2000)
    report.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_experiment_dir_args(report)
    report.set_defaults(func=report_experiment)

    smoke = subparsers.add_parser("smoke", help="Run an offline end-to-end smoke experiment.")
    smoke.add_argument("--tasks", type=int, default=2)
    smoke.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_experiment_dir_args(smoke)
    smoke.set_defaults(func=smoke_command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
