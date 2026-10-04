from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


file_path = Path("data/knowledge.txt")

text = file_path.read_text()



def split_text(text:str, chunk_size:int=200)->list[str]:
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

while True:
    question = input("\nAsk a question: ")

    question_embedding = model.encode(question)


    result = []
    
    for item in vector_store:
        score = cosine_similarity(
            question_embedding,
            item["embedding"]
        )
        
        result.append({
            "text":item["text"],
            "score":score
        })

        result.sort(key=lambda item:item["score"],
                    reverse=True)
        
        best_result = result[0]


    print("Most relevant chunk \n")
    print(best_result["text"])
    
    print("\nSimilarity score:")
    print(best_result["score"])