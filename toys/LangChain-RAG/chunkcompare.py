import datasets
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.utils.math import cosine_similarity

embeddings = OllamaEmbeddings(model="qwen3-embedding")

print("Fetching HotpotQA item...")

hotpotqa_item = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:1]")

context_titles  = hotpotqa_item["context"]["title"][0]
context_sentences = hotpotqa_item["context"]["sentences"][0]

paragraph_text = ""

for paragraph_idx, (title, sentences) in enumerate(zip(context_titles, context_sentences)):
    paragraph_text += f"Title: {title}\nContext: {'\n'.join(sentences)}\n\n"
    if not paragraph_text:
        continue
    
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)

all_splits = text_splitter.split_text(paragraph_text)

print("Split document into {} chunks.".format(len(all_splits)))

question = hotpotqa_item["question"][0]

question_vector = embeddings.embed_query(question)

print(f"Question: {question}\n")

vectors = embeddings.embed_documents(all_splits)

best_match_num = None
best_similarity = -1

for index, (split, vector) in enumerate(zip(all_splits, vectors)):
    print(f"Chunk {index} content:\n{split}\n")
    similarity = cosine_similarity([question_vector], [vector])[0][0]
    print(f"Similarity for chunk {index}: {similarity:.4f}\n")
    if similarity > best_similarity:
        best_similarity = similarity
        best_match_num = index

print(f"\nBest matching chunk: {best_match_num}")
print(f"Similarity: {best_similarity:.4f}")

