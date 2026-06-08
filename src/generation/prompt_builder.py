"""Assemble RAG prompts from retrieved documents."""

from typing import Any

from langchain_core.documents import Document


def build_base_prompt(question: str, retrieved_docs: list[Document]) -> str:
    """Build a prompt without metadata or citation instructions."""
    context_block = ""
    for idx, doc in enumerate(retrieved_docs):
        context_block += (
            f"Document {idx + 1}:\n"
            f"{doc.page_content}\n\n"
        )

    return (
        "Use the following context to answer the question.\n\nContext:\n"
        + context_block
        + "\n\nQuestion:\n"
        + question
    )


def build_metadata_prompt(question: str, retrieved_docs: list[Document]) -> str:
    """Build a prompt that includes metadata and asks the model to cite chunk_index."""
    context_block = ""
    for idx, doc in enumerate(retrieved_docs):
        context_block += (
            f"Document {idx + 1}:\n"
            f"{doc.page_content}\n"
            f"Metadata: {doc.metadata}\n\n"
        )

    return (
        "Use the following context to answer the question. "
        "Please cite the chunk_index of the relevant chunks used in your answer."
        "\n\nContext:\n"
        + context_block
        + "\n\nQuestion:\n"
        + question
    )


def build_personalized_prompt(
    question: str,
    retrieved_docs: list[Document],
    recent_history: list[dict[str, Any]],
) -> str:
    """Build a prompt that includes recent conversation history and retrieved context.

    The system prompt is passed separately to the generator and is NOT included
    here. This function assembles only the user-facing prompt content.
    """
    parts: list[str] = []

    if recent_history:
        history_lines = ["[Conversation History]"]
        for turn in recent_history:
            history_lines.append(f"User: {turn.get('query', '')}")
            history_lines.append(f"Assistant: {turn.get('response', '')}")
        parts.append("\n".join(history_lines))

    context_block = ""
    for idx, doc in enumerate(retrieved_docs):
        context_block += f"Document {idx + 1}:\n{doc.page_content}\n\n"
    parts.append("[Retrieved Context]\n" + context_block.rstrip())

    parts.append(f"[Question]\n{question}")

    return "\n\n".join(parts)
