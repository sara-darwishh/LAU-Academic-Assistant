
import json
from pathlib import Path

from retrieve import retrieve


# 1. Load both evaluation datasets
folder = Path(__file__).parent

answerable_path = folder / "retrieval_evaluation.json"
unanswerable_path = folder / "retrieval_unanswerable.json"

with answerable_path.open("r", encoding="utf-8") as file:
    answerable_questions = json.load(file)

with unanswerable_path.open("r", encoding="utf-8") as file:
    unanswerable_questions = json.load(file)


# 2. Analyze answerable questions
results = []

print("\n===== ANSWERABLE QUESTIONS =====")

for item in answerable_questions:
    question = item["question"]
    expected_ids = set(item["expected_chunk_ids"])

    retrieved = retrieve(question, k=100)

    relevant_scores = [
        score
        for score, chunk in retrieved
        if chunk["chunk_id"] in expected_ids
    ]

    irrelevant_scores = [
        score
        for score, chunk in retrieved
        if chunk["chunk_id"] not in expected_ids
    ]

    top_score = retrieved[0][0] if retrieved else None
    second_score = retrieved[1][0] if len(retrieved) > 1 else None

    best_relevant = max(relevant_scores) if relevant_scores else None
    best_irrelevant = max(irrelevant_scores) if irrelevant_scores else None

    score_margin = (
        top_score - second_score
        if top_score is not None and second_score is not None
        else None
    )

    top_chunk_id = retrieved[0][1]["chunk_id"] if retrieved else None

    result = {
        "question_id": item["id"],
        "question": question,
        "category": "answerable",
        "expected_chunk_ids": list(expected_ids),
        "top_chunk_id": top_chunk_id,
        "top_score": top_score,
        "second_score": second_score,
        "score_margin": score_margin,
        "best_relevant_score": best_relevant,
        "best_irrelevant_score": best_irrelevant
    }

    results.append(result)

    print(f"\nQuestion {item['id']}: {question}")
    print(f"Top chunk: {top_chunk_id}")
    print(f"Top score: {top_score:.4f}")
    print(f"Score margin: {score_margin:.4f}")
    print(f"Best relevant score: {best_relevant:.4f}")


# 3. Analyze unanswerable questions
print("\n===== UNANSWERABLE QUESTIONS =====")

for item in unanswerable_questions:
    question = item["question"]

    retrieved = retrieve(question, k=100)

    top_score = retrieved[0][0] if retrieved else None
    second_score = retrieved[1][0] if len(retrieved) > 1 else None

    score_margin = (
        top_score - second_score
        if top_score is not None and second_score is not None
        else None
    )

    top_chunk_id = retrieved[0][1]["chunk_id"] if retrieved else None

    result = {
        "question_id": item["id"],
        "question": question,
        "category": "unanswerable",
        "expected_chunk_ids": [],
        "top_chunk_id": top_chunk_id,
        "top_score": top_score,
        "second_score": second_score,
        "score_margin": score_margin,
        "best_relevant_score": None,
        "best_irrelevant_score": top_score
    }

    results.append(result)

    print(f"\nQuestion {item['id']}: {question}")
    print(f"Top chunk: {top_chunk_id}")
    print(f"Top score: {top_score:.4f}")
    print(f"Score margin: {score_margin:.4f}")


# 4. Compare score distributions
answerable_scores = [
    item["top_score"]
    for item in results
    if item["category"] == "answerable"
    and item["top_score"] is not None
]

unanswerable_scores = [
    item["top_score"]
    for item in results
    if item["category"] == "unanswerable"
    and item["top_score"] is not None
]

relevant_scores = [
    item["best_relevant_score"]
    for item in results
    if item["category"] == "answerable"
    and item["best_relevant_score"] is not None
]


print("\n===== SCORE DISTRIBUTION COMPARISON =====")

print(f"Answerable questions: {len(answerable_scores)}")
print(f"Unanswerable questions: {len(unanswerable_scores)}")

print(
    f"Average answerable top score: "
    f"{sum(answerable_scores) / len(answerable_scores):.4f}"
)

print(
    f"Average unanswerable top score: "
    f"{sum(unanswerable_scores) / len(unanswerable_scores):.4f}"
)

print(
    f"Lowest answerable relevant score: "
    f"{min(relevant_scores):.4f}"
)

print(
    f"Highest unanswerable top score: "
    f"{max(unanswerable_scores):.4f}"
)


# 5. Experiment with possible thresholds
print("\n===== THRESHOLD EXPERIMENT =====")

candidate_thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

for threshold in candidate_thresholds:

    accepted_answerable = sum(
        score >= threshold for score in answerable_scores
    )

    rejected_answerable = len(answerable_scores) - accepted_answerable

    accepted_unanswerable = sum(
        score >= threshold for score in unanswerable_scores
    )

    rejected_unanswerable = len(unanswerable_scores) - accepted_unanswerable

    print(f"\nThreshold: {threshold:.2f}")
    print(
        f"Answerable accepted: "
        f"{accepted_answerable}/{len(answerable_scores)}"
    )
    print(
        f"Answerable rejected: "
        f"{rejected_answerable}/{len(answerable_scores)}"
    )
    print(
        f"Unanswerable incorrectly accepted: "
        f"{accepted_unanswerable}/{len(unanswerable_scores)}"
    )
    print(
        f"Unanswerable correctly rejected: "
        f"{rejected_unanswerable}/{len(unanswerable_scores)}"
    )


# 6. Save all results
output_path = folder / "threshold_analysis_results.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("\n===== ANALYSIS COMPLETE =====")
print(f"Total questions analyzed: {len(results)}")
print(f"Results saved to: {output_path.name}")

