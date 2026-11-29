"""Exercise the public commands with authored replies for one fictional conversation."""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from generation.vllm_generator import VllmGenerator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import biomedical_persona_eval as evaluate
import biomedical_persona_eval_analysis as analysis
import biomedical_user_placement_eval as placement
import biomedical_persona_eval_paper as paper


class FixtureReplies:
    def __init__(self):
        self.replies = json.loads((HERE / "replies.json").read_text())
        record = json.loads((HERE / "conversation.jsonl").read_text())
        self.answers = {q["text"]: a["text"] for q, a in zip(record["turns"][::2], record["turns"][1::2])}
        self.calls = 0
        self.unmatched = set()

    def generate(self, prompt, system_prompt=None):
        self.calls += 1
        if "[Question]\n" in prompt and prompt.rsplit("[Question]\n", 1)[1] in self.answers:
            return self.answers[prompt.rsplit("[Question]\n", 1)[1]]
        instruction = system_prompt or prompt
        if instruction.startswith(("Given a question and an answer", "You extract the atomic")):
            for answer in self.answers.values():
                if answer in prompt:
                    return json.dumps({"claims": [answer]})
        if instruction.startswith("You are reviewing a conversation") and "Name: preferred_format\n" in prompt:
            return json.dumps({"value": "brief answers", "source": "explicit", "source_turns": ["1"]})
        for prefix, response in self.replies.items():
            if instruction.startswith(prefix):
                return response if isinstance(response, str) else json.dumps(response)
        self.unmatched.add(instruction.splitlines()[0])
        raise ValueError(f"No fixture reply for {instruction[:80]!r}")


def run_command(module, arguments, log):
    with patch.object(sys, "argv", [module.__file__, *map(str, arguments)]), contextlib.redirect_stdout(log):
        module.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    data = HERE / "conversation.jsonl"
    shared = ["--input", data, "--model", "fixture-generator", "--judge-model", "fixture-judge"]
    system = [*shared, "--run-dir", root / "system", "--all-conversations"]
    user = [*shared, "--source-run-dir", root / "system", "--run-dir", root / "user", "--conversation-indices", "0"]
    replies = FixtureReplies()
    with (root / "demo.log").open("w", encoding="utf-8") as log, patch.object(VllmGenerator, "generate", replies.generate):
        for mode in ("--generate-only", "--evaluate-only"):
            run_command(evaluate, [*system, mode], log)
        for mode in ("--generate-only", "--evaluate-only"):
            run_command(placement, [*user, mode], log)
        run_command(placement, [*user, "--compare-wins", "--paper-table", root / "placement.csv"], log)
        if replies.unmatched:
            raise ValueError(f"Unrecognized prompts in fixture: {sorted(replies.unmatched)}")
        # Exact cl100k_base counts of the fixed example strings. This keeps the
        # demo offline even before tiktoken has downloaded its vocabulary.
        counts = json.loads((HERE / "token_counts.json").read_text())
        def fixture_tokens(text):
            return counts[hashlib.sha256(text.encode()).hexdigest()]
        with patch.object(analysis, "_count_tokens", fixture_tokens), patch.object(paper, "_count_tokens", fixture_tokens):
            run_command(analysis, ["--paper-only", "--results-dir", root / "system" / "evaluations",
                                  "--dataset-source", data, "--output-dir", root / "report"], log)
    print(f"Demo completed with {replies.calls} fixture replies. Scores are illustrative.")
    print(f"Report: {root / 'report' / 'paper.html'}")
    print(f"Placement counts: {root / 'placement.csv'}")


if __name__ == "__main__":
    main()
