
def validate_evidence_ids(evidence_ids, retrieved_chunks):
    """
    Validate that all cited evidence IDs exist in the retrieved chunks.

    Returns a list of unique, valid evidence IDs.

    Raises ValueError if an ID is invalid.
    """

    if not isinstance(evidence_ids, list):
        raise ValueError("Evidence IDs must be a list.")

    retrieved_ids = {
        chunk["chunk_id"]
        for chunk in retrieved_chunks
    }

    valid_ids = []

    for evidence_id in evidence_ids:

        if not isinstance(evidence_id, str):
            raise ValueError("An evidence ID must be a string.")

        if evidence_id not in retrieved_ids:
            raise ValueError(
                f"Gemini returned an invalid evidence ID: {evidence_id}"
            )

        if evidence_id not in valid_ids:
            valid_ids.append(evidence_id)

    return valid_ids
