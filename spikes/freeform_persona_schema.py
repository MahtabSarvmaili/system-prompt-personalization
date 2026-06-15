"""Free-form Markdown persona model and file storage."""

from dataclasses import dataclass
import os
import tempfile


@dataclass
class FreeFormPersona:
    """A compact user persona represented as free-form Markdown."""

    markdown: str = ""

    def is_empty(self) -> bool:
        return not self.markdown.strip()

    def to_prompt_summary(self) -> str:
        return self.markdown.strip() or "(no persona data collected yet)"


def load(path: str) -> FreeFormPersona:
    if not os.path.exists(path):
        return FreeFormPersona()
    with open(path, encoding="utf-8") as file:
        return FreeFormPersona(file.read().strip())


def save(persona: FreeFormPersona, path: str) -> None:
    """Atomically save the persona as a Markdown file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.NamedTemporaryFile(
        "w", dir=parent, delete=False, suffix=".tmp", encoding="utf-8"
    ) as temporary:
        temporary.write(persona.markdown.strip())
        temporary.write("\n")
        temporary_path = temporary.name
    os.replace(temporary_path, path)
