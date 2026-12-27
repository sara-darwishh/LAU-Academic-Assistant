
from retrieve import retrieve


# Ask the student a question
question = input("\nAsk an LAU academic question: ").strip()

if not question:
    raise SystemExit("Please enter a question.")


# Retrieve the two most relevant chunks
results = retrieve(question, k=2)


# Display the results
print("\n===== MOST RELEVANT CHUNKS =====")

for score, chunk in results:
    print(f"\nChunk: {chunk['chunk_id']}")
    print(f"Similarity: {score:.4f}")
    print(f"Text: {chunk['text']}")
    print(f"Source: {chunk['metadata']['source_url']}")

