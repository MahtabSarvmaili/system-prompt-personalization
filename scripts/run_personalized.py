"""Interactive entry point for the personalized RAG session loop."""

import argparse

import hydra
from omegaconf import DictConfig

from core.logging_utils import configure_logging
from rag.persona_rag import PersonaRAG

# Python 3.14 + Hydra argparse compatibility patch (mirrors run_rag.py)
_original_check_help = argparse.ArgumentParser._check_help


def _patched_check_help(self, action):
    try:
        _original_check_help(self, action)
    except ValueError as exc:
        if "badly formed help string" not in str(exc):
            raise


argparse.ArgumentParser._check_help = _patched_check_help


@hydra.main(config_path="../conf", config_name="personalized", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging()
    rag = PersonaRAG(cfg)

    print("\nPersonalized RAG session started.")
    print("Type your question and press Enter. Type 'exit' or 'quit' to end the session.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not query:
            continue

        if query.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        response = rag.process_turn(query)
        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    main()
