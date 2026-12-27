
from keyword_retrieve import retrieve_keywords


question = "Does a WF count as one of my course repeats?"

results = retrieve_keywords(question, k=2)

print("\n===== KEYWORD RETRIEVAL TEST =====")

for score, chunk in results:
    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"Keyword score: {score:.4f}")
    print(f"Text: {chunk['text']}")
