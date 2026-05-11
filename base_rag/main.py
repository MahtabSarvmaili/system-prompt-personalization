import argparse

import datasets
import hydra
from omegaconf import DictConfig
from langchain_community.utils.math import cosine_similarity
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Hydra 1.3 and Python 3.14 can raise on non-string help values used internally.
# This keeps argparse compatible until Hydra updates for Python 3.14.
_original_check_help = argparse.ArgumentParser._check_help


def _patched_check_help(self, action):
    try:
        _original_check_help(self, action)
    except ValueError as exc:
        if "badly formed help string" not in str(exc):
            raise


argparse.ArgumentParser._check_help = _patched_check_help


def run(cfg: DictConfig) -> None:
    embeddings = OllamaEmbeddings(model=cfg.models.embedding)
    model = ChatOllama(model=cfg.models.chat)

    hotpotqa_items = datasets.load_dataset(
        cfg.dataset.name,
        cfg.dataset.config,
        split=cfg.dataset.split,
    )

    if not 1 <= cfg.item_index <= 10:
        raise ValueError("item_index must be an integer between 1 and 10.")

    item_index = cfg.item_index - 1
    if item_index >= len(hotpotqa_items):
        raise ValueError(
            f"item_index {cfg.item_index} is out of bounds for split of size {len(hotpotqa_items)}."
        )
    question = hotpotqa_items[item_index]["question"]
    question_vector = embeddings.embed_query(question)

    all_splits = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
        add_start_index=True,
    )

    for item in hotpotqa_items:
        context_titles = item["context"]["title"]
        context_sentences = item["context"]["sentences"]

        paragraph_text = ""
        for title, sentences in zip(context_titles, context_sentences):
            paragraph_text += f"Title: {title}\nContent: {'\n'.join(sentences)}\n\n"

        if paragraph_text:
            all_splits += text_splitter.split_text(paragraph_text)

    vectors = embeddings.embed_documents(all_splits)
    sorted_chunk_vectors = sorted(
        enumerate(zip(all_splits, vectors)),
        key=lambda x: cosine_similarity([question_vector], [x[1][1]])[0][0],
        reverse=True,
    )

    top_chunks = sorted_chunk_vectors[: cfg.retrieval.top_k]
    best_matches = "\n".join([match[1][0] for match in top_chunks])

    query = (
        "Use the following context to answer the question.\n\nContext:\n"
        + best_matches
        + "\n\nQuestion:\n"
        + question
    )

    print(f"\nQuery to the model:\n{query}\n")
    response = model.invoke(query)
    print(f"Model response:\n{response.content}\n")
    print(f"Actual answer:\n{hotpotqa_items[item_index]['answer']}\n")


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()

