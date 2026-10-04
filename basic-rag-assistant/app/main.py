import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


load_dotenv()


file_path = Path("data/knowledge.txt")

text = file_path.read_text()


def split_text(text: str, chunk_size: int = 200) -> list[str]:
    chunks = []

    for start in range(0, len(text), chunk_size):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

    return chunks


def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    return dot_product / (magnitude_a * magnitude_b)


chunks = split_text(text)


model = SentenceTransformer("all-MiniLM-L6-v2")


vector_store = []

for chunk in chunks:
    embedding = model.encode(chunk)

    vector_store.append({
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
#     print(f"\n--- Result {index + 1} ---")
#     print(result["text"])
#     print("Similarity:", result["score"])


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