
from retrieve import retrieve

question = "What grade prevents me from repeating a course?"

results = retrieve(question, k=2)

print("\n===== RETRIEVAL TEST =====")

for score, chunk in results:
    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"Similarity: {score:.4f}")
    print(f"Text: {chunk['text']}")
