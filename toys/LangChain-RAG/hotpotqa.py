import datasets
import timeit
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = OllamaEmbeddings(model="embeddinggemma")

vector_store = InMemoryVectorStore(embeddings)

print("Fetching HotpotQA dataset and converting to Document format...")

# Currently only loading a subset of the dataset since using the full dataset can take a long time to process and add to the vector store.
hotpotqa_dataset = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:2000]")

docs = [
    Document(
        page_content="\n".join([
            f"Question: {hpqa['question']}",
            f"Answer: {hpqa['answer']}",
            f"Type: {hpqa['type']}",
            f"Level: {hpqa['level']}",
            f"Supporting Facts:': {hpqa['supporting_facts']}",
            f"Context:': {hpqa['context']}"
        ]),
        metadata={"id": hpqa["id"]}
    )
    for hpqa in hotpotqa_dataset
]

print(f"Converted {len(docs)} entries from the HotpotQA dataset into Document format.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)

all_splits = text_splitter.split_documents(docs)

print(f"Split documents into {len(all_splits)} chunks.")

print("Adding documents to the vector store...")

document_ids = []
start = timeit.default_timer()

batch_size = 1000
for i in range(0, len(all_splits), batch_size):
    b_start = timeit.default_timer()
    batch = all_splits[i:i + batch_size]
    document_ids += vector_store.add_documents(documents=batch)
    b_end = timeit.default_timer()
    print("Added batch of {} documents to the vector store in {:.2f} seconds.".format(len(batch), b_end - b_start))

end = timeit.default_timer()

print(f"Added {len(document_ids)} documents to the vector store in {end - start:.2f} seconds.")

simple_query = "What country is Macquarie University located in?"

print(f"Performing similarity search for query: '{simple_query}'")

similar_docs = vector_store.similarity_search(query=simple_query, k=5)

print(f"Retrieved {len(similar_docs)} similar documents:")
for idx, doc in enumerate(similar_docs, start=1):
    print(f"\nDocument {idx}:")
    print(f"ID: {doc.metadata['id']}")
    print(f"Content: {doc.page_content[:200]}...")  # Print the first 200 characters of the content

complex_query = "What is something that Randal Kleiser and Kyle Schickner have in common? Also name an elected US president that was a democrat."

print(f"\nPerforming similarity search for complex query: '{complex_query}'")

similar_docs = vector_store.similarity_search(query=complex_query, k=5)

print(f"Retrieved {len(similar_docs)} similar documents:")
for idx, doc in enumerate(similar_docs, start=1):
    print(f"\nDocument {idx}:")
    print(f"ID: {doc.metadata['id']}")
    print(f"Content: {doc.page_content[:200]}...")  # Print the first 200 characters of the content