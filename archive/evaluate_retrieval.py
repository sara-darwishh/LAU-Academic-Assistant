
import json
from pathlib import Path
from datetime import datetime

from retrieve import retrieve


# 1. Load evaluation questions
folder = Path(__file__).parent
questions_path = folder / "retrieval_evaluation.json"

with questions_path.open("r", encoding="utf-8") as file:
    questions = json.load(file)


# 2. Evaluate retrieval
top_k = 2

recall_at_1_scores = []
recall_at_2_scores = []
reciprocal_ranks = []

print("\n===== RETRIEVAL EVALUATION =====")

for item in questions:

    question = item["question"]
    expected_ids = set(item["expected_chunk_ids"])

    results = retrieve(question, k=top_k)

    retrieved_ids = [
        chunk["chunk_id"] for score, chunk in results
    ]

    # Calculate how many relevant chunks were found
    relevant_at_1 = set(retrieved_ids[:1]) & expected_ids
    relevant_at_2 = set(retrieved_ids[:2]) & expected_ids

    recall_at_1 = len(relevant_at_1) / len(expected_ids)
    recall_at_2 = len(relevant_at_2) / len(expected_ids)

    recall_at_1_scores.append(recall_at_1)
    recall_at_2_scores.append(recall_at_2)

    # Find the rank of the first relevant result
    relevant_rank = None

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in expected_ids:
            relevant_rank = rank
            break

    reciprocal_rank = (
        1 / relevant_rank if relevant_rank else 0
    )

    reciprocal_ranks.append(reciprocal_rank)

    print(f"\nQuestion {item['id']}: {question}")
    print(f"Expected chunks: {sorted(expected_ids)}")
    print(f"Retrieved chunks: {retrieved_ids}")
    print(f"Recall@1: {recall_at_1:.2%}")
    print(f"Recall@2: {recall_at_2:.2%}")


# 3. Calculate final metrics
total = len(questions)

mean_recall_at_1 = sum(recall_at_1_scores) / total
mean_recall_at_2 = sum(recall_at_2_scores) / total
mrr_at_2 = sum(reciprocal_ranks) / total


# 4. Display results
print("\n===== FINAL RESULTS =====")
print(f"Total questions: {total}")
print(f"Mean Recall@1: {mean_recall_at_1:.2%}")
print(f"Mean Recall@2: {mean_recall_at_2:.2%}")
print(f"MRR@2: {mrr_at_2:.2f}")

# Save baseline results
baseline = {
    "method": "semantic",
    "embedding_model": "all-MiniLM-L6-v2",
    "total_questions": total,
    "mean_recall_at_1": mean_recall_at_1,
    "mean_recall_at_2": mean_recall_at_2,
    "mrr_at_2": mrr_at_2,
    "timestamp": datetime.now().isoformat()
}

baseline_path = folder / "semantic_baseline.json"

with baseline_path.open("w", encoding="utf-8") as file:
    json.dump(baseline, file, indent=4)

print("\nBaseline saved to semantic_baseline.json")