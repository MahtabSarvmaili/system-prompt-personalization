"""One focused test for the Step 1 persona-generation workflow."""

import json
import tempfile
import unittest
from pathlib import Path

from spikes import step1_prepare_conversations_and_personas as step1
from spikes.system_prompt_generator import (
    freeform_personalized_system_prompt,
    personalized_system_prompt,
)


class FakeGenerator:
    calls: list[str]

    def __init__(self) -> None:
        self.calls = []
        self.system_prompt_calls = 0
        self.system_prompt_inputs: list[str] = []
        self.answer_calls: list[tuple[str, str]] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if system_prompt is not None:
            self.answer_calls.append((prompt, system_prompt))
            return f"Generated answer: {prompt}"
        if "## Target Field" in prompt:
            field_name = prompt.split("Name: ", 1)[1].splitlines()[0]
            self.calls.append(field_name)
            if field_name == "technical_domains":
                return json.dumps({
                    "value": ["finance"],
                    "confidence": 0.8,
                    "source": "inferred",
                })
            if field_name == "problem_solving_style":
                return json.dumps({
                    "value": ["asks focused follow-up questions"],
                    "confidence": 0.7,
                    "source": "inferred",
                })
            if field_name == "assistant_expectations":
                return '{"value": "clear explanations"}'
            if field_name == "seniority":
                return '{"value": "null"}'
            return '{"value": null}'
        if "complete system prompt" in prompt:
            self.system_prompt_calls += 1
            self.system_prompt_inputs.append(prompt)
            return (
                "You are a helpful assistant. Use finance terminology and answer "
                "focused follow-up questions clearly while adapting explanations "
                "to the user's needs."
            )
        return "# User Persona\n- Interested in finance."


class UnsafeGenerator:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Act as the user and answer from the user's perspective."


class SpecializedGenerator:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return (
            "You are a helpful assistant. Specialize explanations for finance "
            "questions and define technical terms."
        )


class IdentityGenerator:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return "You are a helpful assistant. You specialize in finance."


class Step1PreparationTests(unittest.TestCase):
    def test_one_fiqa_conversation_generates_both_personas(self) -> None:
        records = [
            {
                "conversation_id": "conversation-a",
                "Collection": "mt-rag-fiqa-test",
                "input": [{"speaker": "user", "text": "What is a 13F?"}],
                "targets": [{"speaker": "agent", "text": "It is an SEC filing."}],
            },
            {
                "conversation_id": "conversation-a",
                "Collection": "mt-rag-fiqa-test",
                "input": [
                    {"speaker": "user", "text": "What is a 13F?"},
                    {"speaker": "agent", "text": "It is an SEC filing."},
                    {"speaker": "user", "text": "Who must file it?"},
                ],
                "targets": [{"speaker": "agent", "text": "Institutional managers."}],
            },
        ]

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mtrag.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            generator = FakeGenerator()
            history, structured, freeform, system_prompts, answer_record = (
                step1.run_example(path, 0, generator)
            )

        self.assertEqual(len(history), 2)
        self.assertEqual(structured["technical_domains"]["value"], ["finance"])
        self.assertEqual(
            structured["problem_solving_style"]["value"],
            ["asks focused follow-up questions"],
        )
        self.assertEqual(
            structured["assistant_expectations"]["value"],
            ["clear explanations"],
        )
        self.assertIsNone(structured["seniority"]["value"])
        self.assertIn("Interested in finance", freeform)
        self.assertEqual(len(generator.calls), 32)
        self.assertEqual(len(set(generator.calls)), 32)
        self.assertEqual(generator.system_prompt_calls, 4)
        self.assertIn("helpful assistant", system_prompts["static"])
        self.assertIn("finance terminology", system_prompts["structured_persona"])
        for name, system_prompt in system_prompts.items():
            if name != "static":
                self.assertNotEqual(system_prompt, system_prompts["static"])
        for system_prompt in system_prompts.values():
            lowered = system_prompt.lower()
            self.assertNotIn("impersonat", lowered)
            self.assertNotIn("role-play", lowered)
        structured_inputs = generator.system_prompt_inputs[:2]
        freeform_inputs = generator.system_prompt_inputs[2:]
        self.assertTrue(
            all("## Structured Persona Evidence" in prompt for prompt in structured_inputs)
        )
        self.assertTrue(
            all("## Free-Form User Persona" in prompt for prompt in freeform_inputs)
        )
        self.assertTrue(all("technical_domains" in prompt for prompt in structured_inputs))
        self.assertTrue(
            all("Interested in finance" not in prompt for prompt in structured_inputs)
        )
        self.assertTrue(all("Interested in finance" in prompt for prompt in freeform_inputs))
        self.assertTrue(all("technical_domains" not in prompt for prompt in freeform_inputs))
        self.assertEqual(
            personalized_system_prompt({"role": "analyst"}, UnsafeGenerator()),
            system_prompts["static"],
        )
        self.assertIn(
            "Specialize explanations for finance questions",
            personalized_system_prompt({"role": "analyst"}, SpecializedGenerator()),
        )
        self.assertIn(
            "Specialize explanations for finance questions",
            freeform_personalized_system_prompt(
                "The user asks detailed finance questions.",
                SpecializedGenerator(),
            ),
        )
        self.assertEqual(
            freeform_personalized_system_prompt(
                "The user asks detailed finance questions.",
                IdentityGenerator(),
            ),
            system_prompts["static"],
        )
        self.assertEqual(answer_record["conversation"]["conversation_id"], "conversation-a")
        self.assertEqual(
            answer_record["questions"],
            ["What is a 13F?", "Who must file it?"],
        )
        self.assertEqual(
            answer_record["answers"],
            ["It is an SEC filing.", "Institutional managers."],
        )
        self.assertEqual(
            set(answer_record["generated_answers"]),
            set(system_prompts),
        )
        self.assertTrue(
            all(len(answers) == 2 for answers in answer_record["generated_answers"].values())
        )
        self.assertEqual(len(generator.answer_calls), 10)


if __name__ == "__main__":
    unittest.main()
