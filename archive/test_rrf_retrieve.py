
from rrf_retrieve import retrieve_rrf

question = "Does a WF count as one of my course repeats?"

results = retrieve_rrf(question, k=2)

print("\n===== RRF RETRIEVAL TEST =====")

for score, chunk in results:
    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"RRF score: {score:.6f}")
    print(f"Text: {chunk['text']}")
