
from metadata_retrieve import retrieve_metadata

questions = [
    "Can I retake a course if I got a C+?",
    "What happens if I still cannot pass a course after repeating it twice?"
]

for question in questions:

    print(f"\nQuestion: {question}")

    results = retrieve_metadata(question, k=2)

    for score, chunk in results:
        print(
            f"Chunk: {chunk['chunk_id']} | "
            f"Similarity: {score:.4f}"
        )
