
from retrieve import retrieve
from keyword_retrieve import retrieve_keywords


def retrieve_hybrid(question, k=2):
    """
    Combine semantic and keyword retrieval scores.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    # Retrieve all available chunks from both methods
    semantic_results = retrieve(question, k=100)
    keyword_results = retrieve_keywords(question, k=100)

    # Store scores using chunk IDs
    semantic_scores = {
        chunk["chunk_id"]: score
        for score, chunk in semantic_results
    }

    keyword_scores = {
        chunk["chunk_id"]: score
        for score, chunk in keyword_results
    }

    combined_results = []

    # Combine the scores
    for chunk_id, semantic_score in semantic_scores.items():

        keyword_score = keyword_scores.get(chunk_id, 0.0)

        hybrid_score = (
            0.7 * semantic_score
            + 0.3 * keyword_score
        )

        chunk = next(
            chunk
            for score, chunk in semantic_results
            if chunk["chunk_id"] == chunk_id
        )

        combined_results.append(
            (hybrid_score, chunk)
        )

    # Sort by combined score
    combined_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return combined_results[:k]
