
import os
from pathlib import Path
from openai import OpenAI

# 1. Read our Gemini settings
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model:
    raise SystemExit(
        "Missing Gemini settings. Check your PowerShell environment variables."
    )

# 2. Read the LAU rule
rule_path = Path(__file__).with_name("rule.txt")

if not rule_path.exists():
    raise SystemExit("rule.txt was not found. Create it beside this script.")

rule = rule_path.read_text(encoding="utf-8").strip()

if not rule:
    raise SystemExit("rule.txt is empty.")

# 3. Connect to Gemini
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 4. Our test questions
questions = [
    "Can I repeat a course if I received a C+?",
    "Can I register for 21 credits next semester?"
]


def ask_gemini(question, use_rule):
    if use_rule:
        system_prompt = """
You are an LAU academic rules assistant.

Answer using ONLY the LAU rule provided by the user.
Do not invent or assume university regulations.

If the rule does not contain enough information, say:
"The supplied rule does not contain enough information to answer."

When answering:
- Explain the relevant rule.
- Quote the exact supporting sentence.
- Identify the source section.
"""
        user_prompt = f"""
LAU RULE:
{rule}

STUDENT QUESTION:
{question}
"""
    else:
        system_prompt = """
You are a helpful assistant.
Answer the student's question using your general knowledge.
If you are unsure, say so.
Do not claim that your answer is verified by LAU.
"""
        user_prompt = question

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# 5. Run the experiment
for number, question in enumerate(questions, start=1):
    print("\n" + "=" * 65)
    print(f"QUESTION {number}: {question}")

    print("\n--- WITHOUT THE LAU RULE ---")
    try:
        print(ask_gemini(question, use_rule=False))

        print("\n--- WITH THE LAU RULE ---")
        print(ask_gemini(question, use_rule=True))

    except Exception as error:
        print(f"\nAn error occurred: {error}")
        print("Check your API settings and try again.")
        break

print("\nExperiment completed.")
