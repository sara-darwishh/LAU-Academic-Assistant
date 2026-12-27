
import json
import re
from pathlib import Path


# Locate and load the saved chunks
folder = Path(__file__).parent
chunks_path = folder / "chunks.json"

with chunks_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


def tokenize(text):
    """
    Convert text into lowercase words.
    """
    return re.findall(r"\b[\w-]+\b", text.lower())


def retrieve_keywords(question, k=2):
    """
    Retrieve chunks using keyword overlap.

    Returns a list of (score, chunk) tuples.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    question_words = set(tokenize(question))

    scores = []

    for chunk in chunks:

        chunk_words = set(tokenize(chunk["text"]))

        # Count matching words
        matching_words = question_words & chunk_words

        # Calculate keyword overlap
        score = len(matching_words) / len(question_words)

        scores.append((score, chunk))

    # Sort from highest to lowest score
    scores.sort(key=lambda item: item[0], reverse=True)

    return scores[:k]
