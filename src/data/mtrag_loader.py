"""Load MT-RAG reference records from JSONL."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MtragTurn:
    turn: int
    question: str
    baseline_answer: str
    original_question: str | None = None


@dataclass(frozen=True)
class MtragRecord:
    index: int
    conversation_id: str
    task_id: str
    turn: int
    task_type: str
    dataset: str
    contexts: list[dict[str, Any]]
    turns: list[MtragTurn]
    raw: dict[str, Any]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "task_id": self.task_id,
            "turn": self.turn,
            "task_type": self.task_type,
            "dataset": self.dataset,
            "question_type": self.raw.get("Question Type"),
            "multi_turn": self.raw.get("Multi-Turn"),
            "answerability": self.raw.get("Answerability"),
            "collection": self.raw.get("Collection"),
        }


def load_mtrag_record(path: str | Path, index: int) -> MtragRecord:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no == index:
                raw = json.loads(line)
                return _parse_record(raw, index)
    raise IndexError(f"Index {index} out of range in {path}")


def parse_turns(raw: dict[str, Any]) -> list[MtragTurn]:
    input_msgs = raw.get("input", [])
    targets = raw.get("targets", [])
    agent_in_input = [
        m["text"] for m in input_msgs if m.get("speaker") == "agent"
    ]
    user_msgs = [
        m["text"] for m in input_msgs if m.get("speaker") == "user"
    ]

    turns: list[MtragTurn] = []
    for i, question in enumerate(user_msgs):
        if i < len(agent_in_input):
            baseline = agent_in_input[i]
        elif i == len(user_msgs) - 1 and targets:
            baseline = targets[0]["text"]
        else:
            baseline = ""
        turns.append(MtragTurn(turn=i + 1, question=question, baseline_answer=baseline))
    return turns


def _parse_record(raw: dict[str, Any], index: int) -> MtragRecord:
    return MtragRecord(
        index=index,
        conversation_id=raw.get("conversation_id", ""),
        task_id=raw.get("task_id", ""),
        turn=int(raw.get("turn", 0)),
        task_type=raw.get("task_type", ""),
        dataset=raw.get("dataset", ""),
        contexts=raw.get("contexts", []),
        turns=parse_turns(raw),
        raw=raw,
    )
