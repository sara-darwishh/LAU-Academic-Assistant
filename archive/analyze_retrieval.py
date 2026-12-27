
import json
from pathlib import Path

from retrieve import retrieve


# 1. Load evaluation questions
folder = Path(__file__).parent
questions_path = folder / "retrieval_evaluation.json"

with questions_path.open("r", encoding="utf-8") as file:
    questions = json.load(file)


# 2. Analyze semantic retrieval
top_k = 2

correct_at_1 = 0
correct_at_2 = 0

errors = []
second_rank = []

print("\n===== SEMANTIC RETRIEVAL ERROR ANALYSIS =====")

for item in questions:

    question = item["question"]
    expected_ids = set(item["expected_chunk_ids"])

    results = retrieve(question, k=top_k)

    retrieved_ids = [
        chunk["chunk_id"] for score, chunk in results
    ]

    relevant_at_1 = set(retrieved_ids[:1]) & expected_ids
    relevant_at_2 = set(retrieved_ids[:2]) & expected_ids

    if relevant_at_1:
        correct_at_1 += 1

    if relevant_at_2 == expected_ids:
        correct_at_2 += 1

    # Identify questions where the first result is wrong
    if not relevant_at_1:
        if relevant_at_2:
            category = "Correct chunk ranked second"
            second_rank.append(item["id"])
        else:
            category = "Correct chunk missing from top 2"

        errors.append({
            "question_id": item["id"],
            "question": question,
            "expected": sorted(expected_ids),
            "retrieved": retrieved_ids,
            "category": category
        })


# 3. Display the report
print("\n===== QUESTIONS NEEDING IMPROVEMENT =====")

for error in errors:
    print(f"\nQuestion {error['question_id']}: {error['question']}")
    print(f"Expected: {error['expected']}")
    print(f"Retrieved: {error['retrieved']}")
    print(f"Problem: {error['category']}")


# 4. Summary
total = len(questions)

print("\n===== SUMMARY =====")
print(f"Total questions: {total}")
print(f"Correct at rank 1: {correct_at_1}/{total}")
print(f"Correct at rank 2: {correct_at_2}/{total}")
print(f"Questions needing improvement: {len(errors)}")


# 5. Save report
report = {
    "method": "semantic",
    "total_questions": total,
    "correct_at_1": correct_at_1,
    "correct_at_2": correct_at_2,
    "questions_needing_improvement": errors
}

output_path = folder / "retrieval_error_analysis.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\nReport saved to retrieval_error_analysis.json")
