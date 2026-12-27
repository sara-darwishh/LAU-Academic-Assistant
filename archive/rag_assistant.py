

import os
from openai import OpenAI

from eval_utils import call_with_retry
from retrieve import retrieve


# 1. Check API settings
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model_name:
    raise SystemExit(
        "Missing Gemini settings. Check your PowerShell environment variables."
    )


# 2. Create the Gemini client
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)


# 3. Receive the student's question
question = input("\nAsk an LAU academic question: ").strip()

if not question:
    raise SystemExit("Please enter a question.")


# 4. Retrieve relevant evidence using the shared function
retrieved_chunks = retrieve(question, k=2)


# 5. Prepare retrieved evidence for Gemini
evidence = ""

for score, chunk in retrieved_chunks:
    evidence += (
        f"\nEvidence ID: {chunk['chunk_id']}\n"
        f"Regulation: {chunk['text']}\n"
        f"Official source: {chunk['metadata']['source_url']}\n"
        f"Similarity score: {score:.4f}\n"
    )


# 6. Display retrieved evidence
print("\n===== RETRIEVED EVIDENCE =====")

for score, chunk in retrieved_chunks:
    print(f"\n{chunk['chunk_id']} (score: {score:.4f})")
    print(chunk["text"])


# 7. Create instructions for Gemini
system_prompt = """
You are an LAU Academic Assistant.

Your job is to answer student questions using ONLY the
regulations provided in the retrieved evidence.

Follow these rules:

1. Answer clearly and simply.
2. Do not invent or assume university policies.
3. If the evidence does not contain enough information
   to answer the question, say:

   "I cannot determine the answer from the available
   LAU regulations."

4. Do not use your general knowledge to fill gaps in
   the university regulations.
5. When answering, identify the Evidence ID that
   supports your answer.
6. Include the official source URL provided in the evidence.
7. Never claim that a regulation says something that
   is not explicitly supported by the evidence.
"""


# 8. Ask Gemini to generate an answer
def generate_answer():
    return client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    f"Student question:\n{question}\n\n"
                    f"Retrieved LAU evidence:\n{evidence}\n\n"
                    "Answer the student's question using the "
                    "instructions provided."
                )
            }
        ],
        temperature=0.2
    )


print("\n===== GENERATING ANSWER =====")

try:
    response = call_with_retry(generate_answer)

    answer = response.choices[0].message.content

    print("\n===== LAU ACADEMIC ASSISTANT =====")
    print(answer)

except Exception as error:
    print(f"\nAn error occurred while generating the answer: {error}")
