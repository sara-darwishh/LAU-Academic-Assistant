
import json
from pathlib import Path

from retrieve import retrieve


# 1. Locate and load evaluation questions
folder = Path(__file__).parent
questions_path = folder / "retrieval_evaluation.json"

with questions_path.open("r", encoding="utf-8") as file:
    questions = json.load(file)


# 2. Evaluate retrieval
top_k = 2
successful_at_1 = 0
successful_at_2 = 0
reciprocal_ranks = []

print("\n===== RETRIEVAL EVALUATION =====")

for item in questions:

    question = item["question"]
    expected_ids = set(item["expected_chunk_ids"])

    # Use our shared retrieval function
    results = retrieve(question, k=top_k)

    retrieved_ids = [
        chunk["chunk_id"] for score, chunk in results
    ]

    # Find the rank of the first relevant chunk
    relevant_rank = None

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in expected_ids:
            relevant_rank = rank
            break

    # Calculate Recall@1 and Recall@2 hits
    if relevant_rank == 1:
        successful_at_1 += 1

    if relevant_rank is not None:
        successful_at_2 += 1
        reciprocal_ranks.append(1 / relevant_rank)
    else:
        reciprocal_ranks.append(0)

    print(f"\nQuestion {item['id']}: {question}")
    print(f"Expected chunks: {sorted(expected_ids)}")
    print(f"Retrieved chunks: {retrieved_ids}")
    print(f"Result: {'PASSED' if relevant_rank else 'FAILED'}")


# 3. Calculate final metrics
total = len(questions)

recall_at_1 = successful_at_1 / total
recall_at_2 = successful_at_2 / total
mrr_at_2 = sum(reciprocal_ranks) / total


# 4. Display results
print("\n===== FINAL RESULTS =====")
print(f"Total questions: {total}")
print(f"Recall@1: {recall_at_1:.2%}")
print(f"Recall@2: {recall_at_2:.2%}")
print(f"MRR@2: {mrr_at_2:.2f}")
