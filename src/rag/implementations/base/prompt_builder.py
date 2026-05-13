from langchain_core.documents import Document

def build_prompt(question: str, retrieved_docs: list[Document]) -> str:
    """
    Assemble the RAG prompt from a question and a ranked list of retrieved
    documents.

    Args:
        question:       The user question to answer.
        retrieved_docs: Ordered list of Documents from similarity search.

    Returns:
        A fully-formatted prompt string ready to pass to the chat model.
    """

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