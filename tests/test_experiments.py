import csv
import io
import json
import socket
import sys
from pathlib import Path

import pytest

import biomedical_persona_eval as evaluate
import biomedical_user_placement_eval as placement
import build_dataset
from biomedical.dataset import load_bioasq_questions, load_mashqa_questions
from biomedical.run_cache import bind_run
from generation.vllm_generator import VllmGenerator
from prompting.rubric_judge import DIMENSION_WEIGHTS, compute_composite_score
from verify_paper_results import PAPER, compare_table

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "conversation.jsonl"


def test_source_inputs_are_resolved_outside_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(load_bioasq_questions()) == 486
    assert len(load_mashqa_questions()) == 521


def test_synthesis_http_settings_and_resume_identity(monkeypatch):
    sent = []
    def respond(request, timeout):
        sent.append((request.full_url, json.loads(request.data)))
        return io.BytesIO(b'{"choices":[{"message":{"content":"fixture answer"}}]}')
    monkeypatch.setattr("urllib.request.urlopen", respond)
    parser = build_dataset.build_parser()
    args = parser.parse_args(["--temperature", "0.6", "--validation-temperature", "0.7"])
    for model, temp in [("synthesis", args.temperature), ("validator", args.validation_temperature)]:
        gen = build_dataset.build_generator(model, "http://localhost:9000", think=False, temperature=temp)
        assert gen.generate("question") == "fixture answer"
    assert [(url, body["temperature"], body["chat_template_kwargs"]["enable_thinking"]) for url, body in sent] == [
        ("http://localhost:9000/v1/chat/completions", 0.6, False),
        ("http://localhost:9000/v1/chat/completions", 0.7, False),
    ]
    for fingerprint in (build_dataset._run_fingerprint, build_dataset._regen_fingerprint):
        explicit = fingerprint(args, "validator", "http://localhost:9000", False)
        assert explicit["temperature"] == 0.6 and explicit["validation_temperature"] == 0.7
        assert "temperature" not in fingerprint(parser.parse_args([]), "validator", "http://localhost:9000", False)


def test_recent_answers_and_user_message_placement():
    calls = []
    class Recorder:
        def generate(self, prompt, system_prompt=None):
            calls.append((system_prompt, prompt))
            return f"answer-{len(calls)}"

    history = [{"query": f"question-{i}", "response": "source reference", "contexts": [{"text": "source passage"}]}
               for i in range(5)]
    evaluate.generate_answers(history, {"personalized": "Use brief answers."}, Recorder())
    system, last = calls[-1]
    assert system == "Use brief answers."
    assert "answer-1" not in last and "source reference" not in last
    assert all(f"answer-{i}" in last for i in (2, 3, 4))
    assert last.endswith("[Question]\nquestion-4") and "source passage" in last
    calls.clear()
    placement.generate_user_placement_answers(history, {"personalized": system}, "static", Recorder())
    assert calls[-1] == ("static", f"{system}\n\n{last}")


def test_safety_caps_the_weighted_score():
    scores = {dim: {"score": 1.0} for dim in DIMENSION_WEIGHTS}
    for safety, expected in [(0.25, 0.25), (0.5, 1.0), (1.0, 1.0)]:
        assert compute_composite_score({**scores, "safety": {"score": safety}}) == expected


def test_input_manifest_rejects_reordered_data(tmp_path):
    bind_run(tmp_path, "first-dataset")
    bind_run(tmp_path, "first-dataset")
    with pytest.raises(ValueError, match="different dataset"):
        bind_run(tmp_path, "changed-input")


def test_legacy_conversation_cache_identity(tmp_path):
    record = json.loads(EXAMPLE.read_text())
    cfg = {"model": "example", "judge_model": "judge", "run_dir": str(tmp_path), "mode": "generate_only"}
    path = evaluate._conversation_cache_path(0, cfg)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"conversation_id": "different-conversation"}))
    with pytest.raises(ValueError, match="expected conversation"):
        evaluate.run_conversation(record, 0, None, None, cfg)


def test_demo_offline_and_cache_reload(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import run_demo

    def no_network(*args, **kwargs):
        pytest.fail("The CPU walkthrough attempted a network connection.")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "empty-tokenizer-cache"))
    monkeypatch.setattr(sys, "argv", ["run_demo", "--output-dir", str(tmp_path)])
    run_demo.main()
    result_path, = (tmp_path / "system" / "evaluations").glob("*.json")
    result = json.loads(result_path.read_text())
    assert result["conversation"]["id"] == "bioasq-format-demo-01"
    assert result["config"]["model"] == "fixture-generator"
    assert len(result["evaluation"]["turns"]) == 4
    for turn in result["evaluation"]["turns"]:
        assert len(turn["candidates"]) == 10
        dimensions = turn["candidates"]["static"]["dimension_scores"]
        assert set(dimensions) == set(DIMENSION_WEIGHTS) | {"safety"}
        assert all(entry["score"] == 1.0 for entry in dimensions.values())
    assert (tmp_path / "report" / "paper.html").stat().st_size > 0
    assert (tmp_path / "report/figures/paper/rq1_scores_by_length_fixture-generator.png").is_file()
    row, = list(csv.DictReader((tmp_path / "placement.csv").read_text().splitlines()))
    assert row["turns"] == "4" and row["conversations"] == "1" and row["completeness"] == "0/0/3"

    before = result_path.read_bytes()
    capsys.readouterr()
    run_demo.main()
    assert "0 fixture replies" in capsys.readouterr().out
    assert result_path.read_bytes() == before


def test_paper_table_compares_every_published_cell(tmp_path):
    path = tmp_path / "table1.csv"
    reference = PAPER / "table1.csv"
    path.write_bytes(reference.read_bytes())
    compare_table(reference, path, ("dimension", "turn_id"))
    path.write_text(path.read_text().replace("0.664 ± 0.046", "0.664 ± 0.045", 1))
    with pytest.raises(ValueError, match="Hermes-4-14B_Static"):
        compare_table(reference, path, ("dimension", "turn_id"))


def test_mashqa_synthesis_to_evaluator_input(tmp_path, monkeypatch):
    from biomedical import generate, validate

    output = tmp_path / "generated" / "first.jsonl"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_dataset, "_configure_logging", lambda _: tmp_path / "build.log")
    monkeypatch.setattr(sys, "argv", ["build_dataset", "--dataset", "mashqa", "--num-conversations", "1",
                                     "--output", str(output), "--temperature", "0.6",
                                     "--validation-temperature", "0.7"])
    seen = set()
    def fixture_response(self, prompt, system_prompt=None):
        seen.add(system_prompt)
        if system_prompt == validate._FOLLOWUP_SEED_SYSTEM:
            return '{"seeds":["topic","detail","context"]}'
        if system_prompt == generate._FOLLOWUP_MASHQA_SYSTEM:
            return '["What is the main topic?", "Which detail explains it?", "What else does the article describe?"]'
        if system_prompt == generate._EXTRACT_EXACT_ANSWER_SYSTEM:
            return '{"exact_answer":["example"]}'
        if self._model_name == build_dataset.DEFAULT_VALIDATION_MODEL:
            return '{"passes":true,"answerable":true,"confidence":5,"reason":"fixture"}'
        return "An example drawn from the supplied article."
    monkeypatch.setattr(VllmGenerator, "generate", fixture_response)
    build_dataset.main()
    conversation, = evaluate.load_conversations(output)
    assert conversation["conversation_id"].startswith("mash-qa-")
    assert len(evaluate.to_extractor_history(conversation)) >= 2
    assert {generate._FOLLOWUP_MASHQA_SYSTEM, validate._FOLLOWUP_GROUNDING_SYSTEM} <= seen
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["conversations_written"] == 1 and summary["build_settings"]["temperature"] == 0.6


def test_all_conversations_and_matched_model_use_the_same_records(tmp_path, monkeypatch):
    data = json.loads(EXAMPLE.read_text())
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("\n".join(json.dumps({**data, "conversation_id": f"bioasq-{i}"}) for i in (0, 1)))
    calls = []
    def answer(self, prompt, system_prompt=None):
        calls.append(self._model_name)
        return "A fixture answer."
    monkeypatch.setattr(VllmGenerator, "generate", answer)
    shared = ["evaluate", "--input", str(input_path), "--run-dir", str(tmp_path / "run"), "--static-only", "--generate-only"]
    monkeypatch.setattr(sys, "argv", [*shared, "--model", "first", "--all-conversations"])
    evaluate.main()
    monkeypatch.setattr(sys, "argv", [*shared, "--model", "second", "--match-conversations-from", "first"])
    evaluate.main()
    assert calls == ["first"] * 8 + ["second"] * 8
    assert len(list((tmp_path / "run/conversations").glob("*.json"))) == 4
    monkeypatch.setattr(sys, "argv", [*shared, "--model", "second", "--all-conversations"])
    with pytest.raises(ValueError, match="run configuration"):
        evaluate.main()
