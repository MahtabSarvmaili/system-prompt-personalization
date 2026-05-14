"""Assemble RAG prompts from retrieved documents."""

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
