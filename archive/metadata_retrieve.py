
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# 1. Load metadata-enhanced embeddings
folder = Path(__file__).parent
embeddings_path = folder / "metadata_embeddings.json"

with embeddings_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# 2. Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def retrieve_metadata(question, k=2):
    """
    Retrieve chunks using metadata-enhanced embeddings.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    # Embed the user's question
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Compare question with every enhanced chunk
    scores = []

    for chunk in chunks:
        chunk_embedding = np.array(chunk["embedding"])

        similarity = float(
            np.dot(query_embedding, chunk_embedding)
        )

        scores.append((similarity, chunk))

    # Sort by similarity
    scores.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return scores[:k]
