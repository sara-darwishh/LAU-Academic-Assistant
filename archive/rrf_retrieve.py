
from retrieve import retrieve
from keyword_retrieve import retrieve_keywords


def retrieve_rrf(question, k=2, rrf_constant=60):
    """
    Combine semantic and keyword rankings using
    Reciprocal Rank Fusion (RRF).
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    if rrf_constant < 0:
        raise ValueError("RRF constant cannot be negative.")

    # Retrieve all chunks using both methods
    semantic_results = retrieve(question, k=100)
    keyword_results = retrieve_keywords(question, k=100)

    # Store the chunks by their IDs
    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for score, chunk in semantic_results
    }

    # Initialize the combined scores
    rrf_scores = {
        chunk_id: 0.0
        for chunk_id in chunks_by_id
    }

    # Add semantic ranking contributions
    for rank, (score, chunk) in enumerate(semantic_results, start=1):
        chunk_id = chunk["chunk_id"]
        rrf_scores[chunk_id] += 1 / (rrf_constant + rank)

    # Add keyword ranking contributions
    for rank, (score, chunk) in enumerate(keyword_results, start=1):
        chunk_id = chunk["chunk_id"]
        rrf_scores[chunk_id] += 1 / (rrf_constant + rank)

    # Combine scores with their corresponding chunks
    combined_results = [
        (score, chunks_by_id[chunk_id])
        for chunk_id, score in rrf_scores.items()
    ]

    # Sort from highest RRF score to lowest
    combined_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return combined_results[:k]
