"""Offline tests for the FiQA profile-conditioning research spike."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from spikes import profile_conditioning_experiment as experiment


class ProfileConditioningExperimentTests(unittest.TestCase):
    def test_sampling_is_deterministic_and_caps_conversations(self) -> None:
        tasks = []
        for conversation_index in range(4):
            for turn in range(1, 5):
                tasks.append({
                    "task_id": f"c{conversation_index}::{turn}",
                    "conversation_id": f"c{conversation_index}",
                    "turn": turn,
                    "turn_bucket": experiment._turn_bucket(turn),
                    "answerability": "ANSWERABLE",
                    "question_type": "Composite",
                    "multi_turn": "Follow-up",
                })
        first = experiment.sample_tasks(tasks, 8, 123)
        second = experiment.sample_tasks(tasks, 8, 123)
        self.assertEqual(
            [task["task_id"] for task in first],
            [task["task_id"] for task in second],
        )
        counts: dict[str, int] = {}
        for task in first:
            counts[task["conversation_id"]] = counts.get(task["conversation_id"], 0) + 1
        self.assertLessEqual(max(counts.values()), 2)

    def test_contract_composition_and_citation_parsing(self) -> None:
        final = experiment._compose_system_prompt("Personalize this response.")
        self.assertTrue(final.endswith(experiment.RAG_CONTRACT))
        self.assertEqual(experiment._extract_citations("Supported [P1] and [P12]."), ["P1", "P12"])

    def test_normalizes_capitalized_mtrag_fields(self) -> None:
        record = {
            "task_id": "task-1",
            "conversation_id": "conversation-1",
            "turn": "2",
            "Collection": "mt-rag-fiqa-beir-test",
            "Answerability": ["PARTIAL"],
            "Question Type": ["Explanation"],
            "Multi-Turn": ["Follow-up"],
            "contexts": [],
            "input": [
                {"speaker": "user", "text": "First question"},
                {"speaker": "agent", "text": "First answer"},
                {"speaker": "user", "text": "Follow-up"},
            ],
            "targets": [{"speaker": "agent", "text": "Target"}],
        }
        normalized = experiment._normalize_mtrag_task(record)
        self.assertEqual(normalized["answerability"], "PARTIAL")
        self.assertEqual(normalized["collection"], "mt-rag-fiqa-beir-test")
        self.assertEqual(normalized["turn"], 2)

    def test_json_parser_tolerates_fences(self) -> None:
        parsed = experiment._parse_json_response('```json\n{"score": 2}\n```')
        self.assertEqual(parsed, {"score": 2})

    def test_holistic_scorer_normalizes_nested_judge_schema(self) -> None:
        task = {
            "task_id": "task",
            "conversation_id": "conversation",
            "answerability": "ANSWERABLE",
            "question_type": "Factoid",
            "multi_turn": "Follow-up",
            "turn_bucket": "early",
            "target_answer": "Supported answer.",
            "contexts": [{"passage_id": "P1"}],
        }
        generation = {
            "condition": "no_profile",
            "context_hash": "context",
            "answer": "Supported answer. [P1]",
        }
        judge = {
            "scores": {
                "utility_rubric_aspects": {"1": 2, "2": 1},
                "correctness": 2,
                "completeness": 1,
            },
            "claim_decomposition": [{
                "claim": "Supported answer.",
                "supported": True,
                "supporting_passages": ["P1"],
                "citations": ["P1"],
            }],
        }
        score = experiment._score_holistic_record(
            task,
            generation,
            judge,
            {"final_system_prompt": "prompt"},
            "judge",
        )
        self.assertEqual(score["utility"], 1.5)
        self.assertEqual(score["correctness"], 2)
        self.assertEqual(score["supported_claim_rate"], 1)
        self.assertEqual(score["citation_correctness"], 1)

        alternate = {
            "utility_scores": {
                "aspects": {"1": 1, "2": 1},
                "correctness": 1,
            },
            "factual_claims": judge["claim_decomposition"],
        }
        score = experiment._score_holistic_record(
            task,
            generation,
            alternate,
            {"final_system_prompt": "prompt"},
            "judge",
        )
        self.assertEqual(score["utility"], 1)
        self.assertEqual(score["correctness"], 1)
        self.assertEqual(score["judge_claim_count"], 1)

        named_aspects = {
            "scores": {
                "accuracy_core_distinction": 2,
                "evidence_support": 1,
                "correctness": 2,
                "completeness": 2,
            },
            "claims_decomposition": judge["claim_decomposition"],
        }
        score = experiment._score_holistic_record(
            task,
            generation,
            named_aspects,
            {"final_system_prompt": "prompt"},
            "judge",
        )
        self.assertEqual(score["utility"], 1.5)
        self.assertEqual(score["correctness"], 2)

        fallback = {
            "scores": {
                "expertise_adaptation": 2,
                "tone_depth_fit": 2,
                "actionability": 1,
                "profile_use_precision": 1,
                "correctness": 2,
            },
        }
        score = experiment._score_holistic_record(
            task,
            generation,
            fallback,
            {"final_system_prompt": "prompt"},
            "judge",
        )
        self.assertEqual(score["utility"], 1.5)
        self.assertEqual(score["utility_source"], "personalization_dimensions_fallback")
        self.assertIsNone(score["supported_claim_rate"])
        self.assertFalse(score["judge_claim_data_present"])

        nested_all = {
            "utility_rubric_scores": {
                "aspects": [{"aspect_id": "1", "score": 2}],
                "correctness": 2,
                "factual_claims_decomposition": judge["claim_decomposition"],
            },
        }
        score = experiment._score_holistic_record(
            task,
            generation,
            nested_all,
            {"final_system_prompt": "prompt"},
            "judge",
        )
        self.assertEqual(score["utility"], 2)
        self.assertEqual(score["correctness"], 2)
        self.assertEqual(score["judge_claim_count"], 1)

    def test_rubric_normalization_enforces_score_direction(self) -> None:
        persona = experiment._controlled_persona_template("conversation", 0)
        raw = [
            {
                "aspect_id": str(index),
                "description": f"Aspect {index}",
                "anchors": {"0": "good", "2": "bad"},
            }
            for index in range(1, 4)
        ]
        normalized = experiment._normalize_rubric_aspects(raw, persona)
        self.assertEqual(len(normalized), 3)
        self.assertIn("does not satisfy", normalized[0]["anchors"]["0"])
        self.assertIn("clearly", normalized[0]["anchors"]["2"])

    def test_derangement_changes_required_fields_with_repeated_templates(self) -> None:
        personas = [
            experiment._controlled_persona_template(f"conversation-{index}", index)
            for index in range(18)
        ]
        mapping = experiment._derangement(personas)
        by_id = {persona["persona_id"]: persona for persona in personas}
        self.assertEqual(set(mapping), set(by_id))
        self.assertEqual(set(mapping.values()), set(by_id))
        for source_id, target_id in mapping.items():
            self.assertTrue(experiment._mismatch_compatible(by_id[source_id], by_id[target_id]))

    def test_three_task_acceptance_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment_dir = root / "acceptance"
            fixture = root / "reference.jsonl"
            experiment.write_smoke_fixture(fixture, 3)
            experiment.prepare_experiment(argparse.Namespace(
                input=str(fixture),
                output_root=str(root),
                experiment_dir=str(experiment_dir),
                sample_size=3,
                seed=77,
                backend="stub",
                model="stub-preparer",
                base_url="",
                auto_review=True,
            ))
            run_args = argparse.Namespace(
                experiment_dir=str(experiment_dir),
                output_root=str(root),
                backend="stub",
                model="stub-answer-model",
                base_url="",
                seed=77,
            )
            experiment.run_experiment(run_args)
            first_generations = experiment._read_jsonl(experiment_dir / "generations.jsonl")
            first_prompts = experiment._read_jsonl(experiment_dir / "prompts.jsonl")
            experiment.run_experiment(run_args)
            second_generations = experiment._read_jsonl(experiment_dir / "generations.jsonl")
            second_prompts = experiment._read_jsonl(experiment_dir / "prompts.jsonl")
            self.assertEqual(len(first_generations), 27)
            self.assertEqual(first_generations, second_generations)
            self.assertEqual(first_prompts, second_prompts)

            prompts = second_prompts
            hashes_by_task: dict[str, set[str]] = {}
            for prompt in prompts:
                hashes_by_task.setdefault(prompt["task_id"], set()).add(prompt["context_hash"])
            self.assertTrue(all(len(hashes) == 1 for hashes in hashes_by_task.values()))
            self.assertEqual(experiment.validate_experiment_dir(experiment_dir), [])

            partial = first_generations[:8]
            experiment._write_jsonl(experiment_dir / "generations.jsonl", partial)
            manifest = experiment._read_json(experiment_dir / "manifest.json")
            manifest.pop("run_config", None)
            experiment._write_json(experiment_dir / "manifest.json", manifest)
            self.assertEqual(experiment.validate_experiment_dir(experiment_dir), [])
            experiment.run_experiment(run_args)
            self.assertEqual(
                len(experiment._read_jsonl(experiment_dir / "generations.jsonl")),
                27,
            )

            evaluate_args = argparse.Namespace(
                experiment_dir=str(experiment_dir),
                output_root=str(root),
                backend="stub",
                judge_model="stub-independent-judge",
                judge_base_url="",
                seed=77,
            )
            experiment.evaluate_experiment(evaluate_args)
            first_scores = experiment._read_jsonl(experiment_dir / "automated_scores.jsonl")
            experiment.evaluate_experiment(evaluate_args)
            second_scores = experiment._read_jsonl(experiment_dir / "automated_scores.jsonl")
            self.assertEqual(first_scores, second_scores)
            experiment.report_experiment(argparse.Namespace(
                experiment_dir=str(experiment_dir),
                output_root=str(root),
                seed=77,
                bootstrap_samples=50,
            ))
            summary = json.loads((experiment_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("paired_deltas", summary)
            self.assertIn("condition_means", summary)


if __name__ == "__main__":
    unittest.main()
