
import os
import json

from openai import OpenAI

from eval_utils import call_with_retry


def evaluate_answer(question, expected_answer, actual_answer):
    """
    Ask an evaluator model to judge whether the actual answer
    correctly answers the student's question.
    """

    client = OpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
        max_retries=0
    )

    evaluator_prompt = f"""
You are a strict evaluator for an LAU academic rules assistant.

Evaluate whether the actual answer is factually consistent
with the expected answer.

Consider:
- Whether the main conclusion is correct.
- Whether all important facts are included.
- Whether the answer contradicts the expected answer.
- Whether it invents academic policies.

Do not require identical wording.
Accept reasonable paraphrases.

STUDENT QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

ACTUAL ANSWER:
{actual_answer}

Return ONLY valid JSON in this exact format:
{{
    "correct": true,
    "reason": "Brief explanation"
}}
"""

    response = call_with_retry(
        lambda: client.chat.completions.create(
            model=os.getenv("LLM_MODEL"),
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict factual answer evaluator."
                },
                {
                    "role": "user",
                    "content": evaluator_prompt
                }
            ],
            temperature=0
        )
    )

    content = response.choices[0].message.content or ""

    # Extract JSON from the response
    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Evaluator did not return valid JSON.")

    evaluation = json.loads(content[start:end + 1])

    if not isinstance(evaluation.get("correct"), bool):
        raise ValueError("Evaluator returned an invalid correctness value.")

    return evaluation
