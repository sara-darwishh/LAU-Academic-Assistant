
import os
import json
import time
import re
from pathlib import Path

from openai import OpenAI, APIConnectionError, APIStatusError

from eval_utils import (
    PASSED,
    FAILED,
    NOT_EVALUATED,
    call_with_retry,
    is_retryable,
    print_summary
)

from answer_evaluator import evaluate_answer


# 1. Load API settings
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model:
    raise SystemExit(
        "Missing Gemini settings. Check your PowerShell environment variables."
    )


# 2. Locate project files
folder = Path(__file__).parent

rule_path = folder / "rule.txt"
questions_path = folder / "evaluation_questions.json"

if not rule_path.exists() or not questions_path.exists():
    raise SystemExit("Missing rule.txt or evaluation_questions.json.")


# 3. Load LAU rule
rule = rule_path.read_text(encoding="utf-8")


# 4. Load evaluation questions
with questions_path.open("r", encoding="utf-8") as file:
    questions = json.load(file)


# 5. Connect to Gemini
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    max_retries=0
)


# 6. System prompt for the LAU assistant
system_prompt = """
You are an LAU academic rules assistant.

Answer using ONLY the supplied LAU rule.
Do not use general knowledge or invent university policies.

IMPORTANT:
- Read the entire rule before answering.
- Apply numerical limits and restrictions logically.
- Distinguish between "up to two times" and "two additional times".
- If a student has already used the maximum number of permitted repeats,
  explain that another repeat is not permitted.
- Do not refuse a question if its answer can be logically derived
  from the supplied rule.

If the supplied rule does not contain enough information,
say exactly:
"The supplied rule does not contain enough information to answer."

For answerable questions:
- Give a clear answer.
- Explain the relevant rule.
- Quote the exact supporting sentence.
- Identify the source section.
"""


# 7. Citation verification
def check_citation(answer, rule):
    """
    Check whether the answer contains at least one
    exact quotation found in the supplied LAU rule.
    """

    quotes = re.findall(r'"([^"]+)"', answer)

    if not quotes:
        return False

    return any(quote in rule for quote in quotes)


# 8. Evaluation loop
results = []

# First pilot: evaluate only five questions
pilot_questions = questions

for question_number, item in enumerate(pilot_questions, start=1):

    question_id = item["id"]
    category = item["category"]
    question = item["question"]
    expected_answer = item["expected_answer"]


    print(
        f"\nTesting question {question_number}/{len(pilot_questions)}: "
        f"{question}"
    )

    # Space out API requests
    time.sleep(5)

    user_prompt = f"""
LAU RULE:
{rule}

STUDENT QUESTION:
{question}
"""

    result = {
        "id": question_id,
        "category": category,
        "question": question,
        "expected_answer": expected_answer
    }

    try:
        # Generate the assistant's answer
        response = call_with_retry(
            lambda: client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
        )

    except (APIConnectionError, APIStatusError) as error:

        if not is_retryable(error):
            raise

        result["status"] = NOT_EVALUATED
        result["error"] = str(error)
        result["behavior_passed"] = None
        result["citation_passed"] = None
        result["judge_correctness"] = None

    else:

        answer = response.choices[0].message.content or ""

        # Check refusal behavior
        refused = (
            "does not contain enough information" in answer.lower()
        )

        if category == "unanswerable":
            behavior_passed = refused
        else:
            behavior_passed = not refused

        # Check citation
        citation_passed = (
            check_citation(answer, rule)
            if not refused
            else None
        )

        result["actual_answer"] = answer
        result["refused"] = refused
        result["behavior_passed"] = behavior_passed
        result["citation_passed"] = citation_passed
        result["status"] = PASSED if behavior_passed else FAILED

        print(
            "Behavior: "
            + ("PASSED" if behavior_passed else "FAILED")
        )

        if citation_passed is None:
            print("Citation: NOT APPLICABLE (refusal)")
        else:
            print(
                "Citation: "
                + ("PASSED" if citation_passed else "FAILED")
            )

        # Evaluate semantic correctness
        if not refused and behavior_passed:

            # Wait before making the second API call
            time.sleep(5)

            try:
                correctness = evaluate_answer(
                    question=question,
                    expected_answer=expected_answer,
                    actual_answer=answer
                )

                result["judge_correctness"] = correctness["correct"]
                result["judge_reason"] = correctness["reason"]

                print(
                    "Answer correctness: "
                    + (
                        "PASSED"
                        if correctness["correct"]
                        else "FAILED"
                    )
                )

                print(
                    "Evaluator reason: "
                    + correctness["reason"]
                )

            except Exception as error:

                result["judge_correctness"] = None
                result["judge_error"] = str(error)

                print(
                    f"Answer correctness: NOT EVALUATED ({error})"
                )

        else:
            result["judge_correctness"] = None

    results.append(result)


# 9. Behavior summary
print_summary(results)


# 10. Citation summary
citation_results = [
    row for row in results
    if row.get("citation_passed") is not None
]

citation_passed = sum(
    1 for row in citation_results
    if row["citation_passed"]
)

citation_failed = len(citation_results) - citation_passed

print("\n===== CITATION SUMMARY =====")
print(f"Answers checked:    {len(citation_results)}")
print(f"Citations passed:   {citation_passed}")
print(f"Citations failed:   {citation_failed}")

if citation_results:
    print(
        f"Citation accuracy:  "
        f"{citation_passed / len(citation_results):.2%}"
    )
else:
    print("Citation accuracy:  Not available")


# 11. AI correctness summary
judge_results = [
    row for row in results
    if row.get("judge_correctness") is not None
]

judge_passed = sum(
    1 for row in judge_results
    if row["judge_correctness"]
)

judge_failed = len(judge_results) - judge_passed

print("\n===== AI ANSWER CORRECTNESS SUMMARY =====")
print(f"Answers evaluated:  {len(judge_results)}")
print(f"Correct:            {judge_passed}")
print(f"Incorrect:          {judge_failed}")

if judge_results:
    print(
        f"Judge correctness:  "
        f"{judge_passed / len(judge_results):.2%}"
    )
else:
    print("Judge correctness:  Not available")


# 12. Save detailed results
output_path = folder / "evaluation_results.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print(f"\nDetailed results saved to: {output_path.name}")
print("\nPilot evaluation completed.")
