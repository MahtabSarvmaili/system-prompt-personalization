import datasets
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.utils.math import cosine_similarity

embeddings = OllamaEmbeddings(model="qwen3-embedding")

model = ChatOllama(model="qwen3.5")

print("Fetching HotpotQA items...")

hotpotqa_items = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:10]")

for item_idx, item in enumerate(hotpotqa_items):
    print(f"\nProcessing item {item_idx + 1}...")

    context_titles = item["context"]["title"]
    context_sentences = item["context"]["sentences"]

    paragraph_text = ""

    for paragraph_idx, (title, sentences) in enumerate(zip(context_titles, context_sentences)):
        paragraph_text += f"Title: {title}\nContent: {'\n'.join(sentences)}\n\n"
        if not paragraph_text:
            continue
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # chunk size (characters)
        chunk_overlap=200,  # chunk overlap (characters)
        add_start_index=True,  # track index in original document
    )

    all_splits = text_splitter.split_text(paragraph_text)

    print("Split document into {} chunks.".format(len(all_splits)))

    question = item["question"]

    question_vector = embeddings.embed_query(question)

    print(f"Question: {question}\n")

    vectors = embeddings.embed_documents(all_splits)

    best_match = ""
    best_match_num = None
    best_similarity = -1

    sorted_chunk_vectors = sorted(enumerate(zip(all_splits, vectors)), key=lambda x: cosine_similarity([question_vector], [x[1][1]])[0][0], reverse=True)

    print("Chunks sorted by similarity:")
    for index, (split, vector) in sorted_chunk_vectors:
        similarity = cosine_similarity([question_vector], [vector])[0][0]
        print(f"Chunk {index} - Similarity: {similarity:.4f} - Content:\n{split}\n------------------------------\n")

    best_matches = "\n".join([x[1][0] for x in sorted_chunk_vectors[:3]])  # Get top 3 matches

    query = "Use the following context to answer the question.\n\nContext:\n" + best_matches + "\n\nQuestion:\n" + question

    print(f"\nQuery to the model:\n{query}\n")

    response = model.invoke(query)

    print(f"Model response:\n{response.content}\n")

    print(f"Actual answer:\n{item['answer']}\n")