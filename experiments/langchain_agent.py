"""The same planner, built with LangChain instead of our own loop.

Why both? To see what a framework gives and what it hides. LangChain runs the loop, passes
the tool results around and has integrations for many models. Our version is a short loop,
with one place for retries, the shared rate limit and token counts.

Both use the same ToolBox, so the safety rules are identical and the comparison is fair.

Setup (Python 3.10 or newer):  pip install -r requirements-langchain.txt
Compare:                       python -m evals.run_agent
                               python -m evals.run_agent --agent langchain
"""
import time
from typing import List, Optional

from langchain.agents import create_agent
from langchain_core.tools import tool

from lau_assistant import config
from lau_assistant.agent import MAX_STEPS, SYSTEM_PROMPT, Plan, ToolBox
from lau_assistant.pipeline import MESSAGES
from lau_assistant.privacy import hide_secrets, redact


def make_model():
    """Gemini sends an extra field with each tool call and may want it back on the next turn.
    LangChain's OpenAI connector drops it, so Gemini needs LangChain's own Google connector.
    Our plain agent returns the whole message, so it does not have this problem."""
    if "googleapis.com" in config.LLM_BASE_URL:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.LLM_MODEL, google_api_key=config.LLM_API_KEY,
                                      temperature=0, max_retries=3, timeout=60)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=config.LLM_MODEL, base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                      temperature=0, max_retries=3, timeout=60)


def make_tools(box):
    """LangChain builds each tool description from the type hints and the docstring."""

    @tool
    def look_up_rules(question: str) -> dict:
        """Answer one question from the official rules on repeating courses."""
        return box.run("look_up_rules", {"question": question})

    @tool
    def calculate_repeat(gpa: float, credits: float, course_credits: float, old_grade: str,
                         new_grade: Optional[str] = None, target_gpa: Optional[float] = None) -> dict:
        """Calculate the GPA after repeating one course. credits = total credits in the GPA now."""
        return box.run("calculate_repeat", {
            "gpa": gpa, "credits": credits, "course_credits": course_credits, "old_grade": old_grade,
            "new_grade": new_grade, "target_gpa": target_gpa})

    @tool
    def ask_student(missing: List[str]) -> dict:
        """Ask for missing values. Use only: gpa, credits, course_credits, old_grade."""
        return box.run("ask_student", {"missing": missing})

    return [look_up_rules, calculate_repeat, ask_student]


class LangChainPlanner:
    def __init__(self, assistant, model=None):
        self.assistant = assistant
        self.model_name = config.LLM_MODEL
        self.model = model or make_model()

    def plan(self, message):
        message, started = redact(message.strip()), time.perf_counter()
        box = ToolBox(self.assistant, message)
        agent = create_agent(self.model, make_tools(box), system_prompt=SYSTEM_PROMPT)
        replies = []
        try:
            # Each step is one model turn and one tool turn, hence the 2.
            state = agent.invoke({"messages": [{"role": "user", "content": message}]},
                                 {"recursion_limit": 2 * MAX_STEPS + 1})
            replies = [m for m in state["messages"] if m.type == "ai"]
            plan = box.plan()
        except Exception as error:  # the framework can raise many error types
            detail = hide_secrets(f"{type(error).__name__}: {error}", config.LLM_API_KEY)
            plan = Plan("error", MESSAGES["error"], steps=box.steps, error_type="api", error=detail[:300])
        plan.latency_s = round(time.perf_counter() - started, 3)
        used = [m.usage_metadata or {} for m in replies]
        inner = [r["result"] for r in box.rules]
        plan.calls = len(replies) + sum(r.calls for r in inner)
        plan.input_tokens = sum(u.get("input_tokens", 0) for u in used) + sum(r.input_tokens for r in inner)
        plan.output_tokens = sum(u.get("output_tokens", 0) for u in used) + sum(r.output_tokens for r in inner)
        return plan
