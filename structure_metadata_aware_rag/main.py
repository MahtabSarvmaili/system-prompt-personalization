import argparse
import json
import os
import faiss
import strip_markdown
from py_compile import main

import datasets
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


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

    item_index = cfg.item_index - 1
    if item_index >= len(hotpotqa_items):
        raise ValueError(
            f"item_index {cfg.item_index} is out of bounds for split of size {len(hotpotqa_items)}."
        )
    
    vector_store = None

    try:
        vector_store = FAISS.load_local(
            cfg.vector_store.directory, embeddings, allow_dangerous_deserialization=True
        )
        print(f"Vector store loaded with {vector_store.index.ntotal} vectors.")
    except:
        print("Creating a new vector store...")

        index = faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))
    
        vector_store = FAISS(
            embedding_function=embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
        )

        split_docs = []
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg.retrieval.chunk_size,
            chunk_overlap=cfg.retrieval.chunk_overlap,
        )

        for item in hotpotqa_items:
            context_titles = item["context"]["title"]
            context_sentences = item["context"]["sentences"]

            doc = None
            for title, sentences in zip(context_titles, context_sentences):
                doc = Document(
                    page_content=f"{'\n'.join(sentences)}\n\n",
                    metadata={"sample_id": item["id"],
                            "title": title,
                            "dataset": cfg.dataset.name},
                )

                if doc is not None:
                    split_docs += text_splitter.split_documents([doc])
                    chunk_counter = 0
                    for split_doc in split_docs:
                        split_doc.metadata["chunk_index"] = chunk_counter
                        chunk_counter += 1

        vector_store.add_documents(split_docs)
        vector_store.save_local(cfg.vector_store.directory)
        print(f"Created and saved vector store with {vector_store.index.ntotal} vectors.")
        store_path = os.path.join(cfg.vector_store.directory, "chunks.json")
    
        for doc in split_docs:
            with open(store_path, "a", encoding="utf-8") as f:
                json.dump({
                    "page_content": doc.page_content,
                    "metadata": doc.metadata
                }, f)
                f.write("\n")

    question = hotpotqa_items[item_index]["question"]

    similar_docs = vector_store.similarity_search(question, k=cfg.retrieval.top_k)

    best_matches = ""

    for idx, doc in enumerate(similar_docs):
        best_matches += f"Document {idx + 1}:\n{doc.page_content}\nMetadata: {doc.metadata}\n\n"

    query = (
        "Use the following context to answer the question. Please cite the chunk_index of the relevant chunks used in your answer.\n\nContext:\n"
        + best_matches
        + "\n\nQuestion:\n"
        + question
    )

    print(f"\nQuery to the model:\n{query}\n")
    response = model.invoke(query)
    print(f"Model response:\n{response.content}\n")
    print(f"Actual answer:\n{hotpotqa_items[item_index]['answer']}\n")

    gold_answer = hotpotqa_items[item_index]["answer"]
    gold_docs = hotpotqa_items[item_index]["context"]["title"]

    successful_retrievals = 0

    nth_doc = 1
    relevant_found = False
    mrr = 0

    for doc in similar_docs:
        if any(title in doc.metadata.get("title", "") for title in gold_docs):
            successful_retrievals += 1
            if not relevant_found:
                mrr = 1 / nth_doc
            relevant_found = True
        elif not relevant_found:
            nth_doc += 1

    recall = successful_retrievals / len(gold_docs) if len(gold_docs) > 0 else 0
    precision = successful_retrievals / cfg.retrieval.top_k

    print(f"Recall@{cfg.retrieval.top_k}: {recall}")
    print(f"Precision@{cfg.retrieval.top_k}: {precision:.2f}")
    print(f"MRR: {mrr}")

    remove_map = str.maketrans("", "", "!?.,;\"'()")

    stripped_response = strip_markdown.strip_markdown(response.content.translate(remove_map)).strip().lower()

    em = 1 if stripped_response == gold_answer.strip().lower() else 0

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Exact Match: {em}")
    print(f"F1 Score: {f1:.2f}")

    is_valid_answer = em == 1 or f1 >= 0.8

    print(f"Is the model's answer considered valid? {'Yes' if is_valid_answer else 'No'}")

    result = {
        "question_id": hotpotqa_items[item_index]["id"],
        "question": question,
        "retrieved_chunks": [doc.page_content for doc in similar_docs],
        "generated_answer": response.content,
        "gold_answer": gold_answer,
        "k": cfg.retrieval.top_k,
        "recall": recall,
        "precision": precision,
        "mrr": mrr,
        "em": em,
        "f1": f1,
    }

    output_dir = HydraConfig.get().runtime.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()