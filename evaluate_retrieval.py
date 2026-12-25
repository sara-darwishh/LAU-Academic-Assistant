
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# 1. Locate project files
folder = Path(__file__).parent

embeddings_path = folder / "embeddings.json"
questions_path = folder / "retrieval_evaluation.json"


# 2. Load embeddings
with embeddings_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# 3. Load evaluation questions
with questions_path.open("r", encoding="utf-8") as file:
    questions = json.load(file)


# 4. Load the embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# 5. Evaluate retrieval
top_k = 2
successful = 0

print("\n===== RETRIEVAL EVALUATION =====")

for item in questions:

    question = item["question"]
    expected_ids = set(item["expected_chunk_ids"])

    # Convert question into an embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Calculate similarity with all chunks
    scores = []

    for chunk in chunks:
        chunk_embedding = np.array(chunk["embedding"])

        similarity = float(
            np.dot(query_embedding, chunk_embedding)
        )

        scores.append((similarity, chunk["chunk_id"]))

    # Rank chunks
    scores.sort(key=lambda item: item[0], reverse=True)

    # Select top 2
    retrieved_ids = [
        chunk_id for score, chunk_id in scores[:top_k]
    ]

    # Check whether expected evidence was retrieved
    hit = bool(expected_ids.intersection(retrieved_ids))

    if hit:
        successful += 1

    print(f"\nQuestion {item['id']}: {question}")
    print(f"Expected chunks: {sorted(expected_ids)}")
    print(f"Retrieved chunks: {retrieved_ids}")
    print(f"Result: {'PASSED' if hit else 'FAILED'}")


# 6. Calculate Recall@2
recall_at_k = successful / len(questions)

print("\n===== FINAL RESULTS =====")
print(f"Total questions: {len(questions)}")
print(f"Successful retrievals: {successful}")
print(f"Failed retrievals: {len(questions) - successful}")
print(f"Recall@{top_k}: {recall_at_k:.2%}")
