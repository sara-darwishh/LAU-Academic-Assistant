
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# Locate and load the saved embeddings
folder = Path(__file__).parent
embeddings_path = folder / "embeddings.json"

with embeddings_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# Load the embedding model once
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def retrieve(question, k=2):
    """
    Retrieve the k most relevant chunks for a question.

    Returns a list of (similarity_score, chunk) tuples.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    # Convert the question into an embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Calculate similarity with every chunk
    scores = []

    for chunk in chunks:
        chunk_embedding = np.array(chunk["embedding"])
        similarity = float(np.dot(query_embedding, chunk_embedding))
        scores.append((similarity, chunk))

    # Sort from most relevant to least relevant
    scores.sort(key=lambda item: item[0], reverse=True)

    return scores[:k]
