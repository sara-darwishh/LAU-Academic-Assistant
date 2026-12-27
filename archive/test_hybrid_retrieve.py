
from hybrid_retrieve import retrieve_hybrid


question = "Does a WF count as one of my course repeats?"

results = retrieve_hybrid(question, k=2)

print("\n===== HYBRID RETRIEVAL TEST =====")

for score, chunk in results:
    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"Hybrid score: {score:.4f}")
    print(f"Text: {chunk['text']}")
