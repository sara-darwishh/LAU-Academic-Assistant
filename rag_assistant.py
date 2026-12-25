
import json
import os
from pathlib import Path

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from eval_utils import call_with_retry


# 1. Locate project files
folder = Path(__file__).parent
embeddings_path = folder / "embeddings.json"


# 2. Check API settings
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model_name:
    raise SystemExit(
        "Missing Gemini settings. Check your PowerShell environment variables."
    )

if not embeddings_path.exists():
    raise SystemExit("Error: embeddings.json was not found.")


# 3. Create the Gemini client
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)


# 4. Load saved chunks and embeddings
with embeddings_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# 5. Load the embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# 6. Receive the student's question
question = input("\nAsk an LAU academic question: ").strip()

if not question:
    raise SystemExit("Please enter a question.")


# 7. Convert the question into an embedding
query_embedding = embedding_model.encode(
    question,
    normalize_embeddings=True
)


# 8. Calculate similarity with every chunk
scores = []

for chunk in chunks:
    chunk_embedding = np.array(chunk["embedding"])

    similarity = float(
        np.dot(query_embedding, chunk_embedding)
    )

    scores.append((similarity, chunk))


# 9. Retrieve the two most relevant chunks
scores.sort(key=lambda item: item[0], reverse=True)
retrieved_chunks = scores[:2]


# 10. Prepare the retrieved evidence for Gemini
evidence = ""

for score, chunk in retrieved_chunks:
    evidence += (
        f"\nEvidence ID: {chunk['chunk_id']}\n"
        f"Regulation: {chunk['text']}\n"
        f"Official source: {chunk['metadata']['source_url']}\n"
        f"Similarity score: {score:.4f}\n"
    )


# 11. Display what was retrieved
print("\n===== RETRIEVED EVIDENCE =====")

for score, chunk in retrieved_chunks:
    print(f"\n{chunk['chunk_id']} (score: {score:.4f})")
    print(chunk["text"])


# 12. Create instructions for Gemini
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


# 13. Ask Gemini to generate an answer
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
