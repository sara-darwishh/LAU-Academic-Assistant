
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# 1. Locate the embeddings file
folder = Path(__file__).parent
embeddings_path = folder / "embeddings.json"


# 2. Load the saved embeddings
with embeddings_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# 3. Load the same embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# 4. Ask the student a question
question = input("\nAsk an LAU academic question: ").strip()

if not question:
    raise SystemExit("Please enter a question.")


# 5. Convert the question into an embedding
query_embedding = model.encode(
    question,
    normalize_embeddings=True
)


# 6. Compare the question with every chunk
scores = []

for chunk in chunks:

    chunk_embedding = np.array(chunk["embedding"])

    similarity = float(np.dot(query_embedding, chunk_embedding))

    scores.append((similarity, chunk))


# 7. Sort chunks from most relevant to least relevant
scores.sort(key=lambda item: item[0], reverse=True)


# 8. Display the two most relevant chunks
print("\n===== MOST RELEVANT CHUNKS =====")

for score, chunk in scores[:2]:

    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"Similarity: {score:.4f}")
    print(f"Text: {chunk['text']}")
    print(f"Source: {chunk['metadata']['source_url']}")
