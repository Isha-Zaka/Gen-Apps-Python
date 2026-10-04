import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


load_dotenv()


file_path = Path("data/knowledge.txt")

text = file_path.read_text()


def split_text(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    
    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size"
        )
    
    words = text.split()
    
    chunks = []
    
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]
        
        chunk = " ".join(chunk_words)

        chunks.append(chunk)


    return chunks



def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    return dot_product / (magnitude_a * magnitude_b)


chunks = split_text(text)

# for index, chunk in enumerate(chunks):
#     print(f"\n--- Chunk {index + 1} ---")
#     print(chunk)


model = SentenceTransformer("all-MiniLM-L6-v2")


vector_store = []

for index, chunk in enumerate(chunks):
    embedding = model.encode(chunk)

    vector_store.append({
        "chunk_id": index + 1,
        "source": file_path.name,
        "text": chunk,
        "embedding": embedding,
    })


question = input("\nAsk a question: ")

question_embedding = model.encode(question)


results = []

for item in vector_store:
    score = cosine_similarity(
        question_embedding,
        item["embedding"]
    )

    results.append({
        "chunk_id": item["chunk_id"],
        "source":item["source"],
        "text": item["text"],
        "score": score,
    })


results.sort(
    key=lambda item: item["score"],
    reverse=True
)

top_k = 2
    
top_results = results[:top_k]


# for index, result in enumerate(top_results):
#     print("\nRetrieved:")
#     print("Source:", result["source"])
#     print("Chunk:", result["chunk_id"])
#     print("Score:", result["score"])
#     print("Text:", result["text"])
    


# ---------------------------------
# Build context
# ---------------------------------

context_parts = []

for result in top_results:
    context_parts.append(result["text"])


context = "\n\n".join(context_parts)


# ---------------------------------
# Build RAG prompt
# ---------------------------------

prompt = f"""
You are a helpful knowledge assistant.

Answer the question using only the provided context.

If the answer cannot be found in the context,
say that you don't have enough information.

Context:
{context}

Question:
{question}

Answer:
"""


# ---------------------------------
# Create Groq client
# ---------------------------------

api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=api_key
)


# ---------------------------------
# Generate answer
# ---------------------------------

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": prompt,
        }
    ],
)


answer = response.choices[0].message.content


print("\nAnswer:")
print(answer)

print("\nSources:")
for result in top_results:
    print(
        f"- {result['source']}  ",
        f"chunk {result['chunk_id']}"
    )