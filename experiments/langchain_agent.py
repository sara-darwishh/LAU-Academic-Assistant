"""The same planner, built with LangChain instead of our own loop.

Why both? To see what a framework gives and what it hides. LangChain runs the loop, passes
the tool results around and has integrations for many models. Our version is a short loop,
with one place for retries, the shared rate limit and token counts.

Both use the same ToolBox, so the safety rules are identical. Both also have the same limits on
steps, tool calls and requests per minute, so the comparison is fair. One difference stays: when
Google's connector repeats a failed request by itself, the agent does not see it. The evaluation
counts those requests too: evals/request_meter.py.

Setup (Python 3.10 or newer):  pip install -r requirements-langchain.txt
Compare:                       python -m evals.run_agent
                               python -m evals.run_agent --agent langchain
"""
import time
from typing import List, Optional

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, after_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.tools import tool

from lau_assistant import config
from lau_assistant.agent import MAX_CALLS_PER_STEP, MAX_STEPS, SYSTEM_PROMPT, Plan, ToolBox
from lau_assistant.pipeline import MESSAGES
from lau_assistant.privacy import hide_secrets, redact


class SharedLimiter(BaseRateLimiter):
    """Our own limiter in the form LangChain expects. The agent, the writer and the verifier
    use one API quota, so they must wait for each other."""

    def __init__(self, limiter):
        self.limiter = limiter

    def acquire(self, *, blocking=True):
        self.limiter.wait()
        return True

    async def aacquire(self, *, blocking=True):
        return self.acquire()


class Counter(BaseCallbackHandler):
    """Requests and tokens, also when the run ends with an error."""

    def __init__(self):
        self.calls = self.input_tokens = self.output_tokens = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1

    def on_llm_end(self, response, **kwargs):
        used = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        self.input_tokens += used.get("input_tokens", 0)
        self.output_tokens += used.get("output_tokens", 0)


MAX_TRIES = 3  # for one request, the first one included. The plain agent has the same limit


def make_model(limiter=None):
    """Gemini sends an extra field with each tool call and may want it back on the next turn.
    LangChain's OpenAI connector drops it, so Gemini needs LangChain's own Google connector.
    Our plain agent returns the whole message, so it does not have this problem."""
    # max_retries has two meanings. Google's connector counts every attempt, the first one
    # included. OpenAI's counts only the attempts after the first one.
    shared = SharedLimiter(limiter) if limiter else None
    if "googleapis.com" in config.LLM_BASE_URL:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.LLM_MODEL, google_api_key=config.LLM_API_KEY,
                                      temperature=0, max_retries=MAX_TRIES, timeout=60, rate_limiter=shared)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=config.LLM_MODEL, base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                      temperature=0, max_retries=MAX_TRIES - 1, timeout=60, rate_limiter=shared)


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


def same_limits(box):
    """Stop once the student must be asked, and ignore extra tool calls, like the plain agent."""

    @after_model(can_jump_to=["end"])
    def check_limits(state, runtime):
        reply = state["messages"][-1]
        if box.missing:
            return {"jump_to": "end"}
        if len(reply.tool_calls) > MAX_CALLS_PER_STEP:
            return {"messages": [reply.model_copy(update={"tool_calls": reply.tool_calls[:MAX_CALLS_PER_STEP]})]}
        return None

    return check_limits


class LangChainPlanner:
    def __init__(self, assistant, model=None):
        self.assistant = assistant
        self.model_name = config.LLM_MODEL
        self.model = model or make_model(assistant.writer.limiter)

    def plan(self, message):
        message, started = (message or "").strip(), time.perf_counter()
        if not message:
            raise ValueError("Please describe your situation.")
        if len(message) > config.MAX_QUESTION_CHARS:
            raise ValueError(f"Please keep it under {config.MAX_QUESTION_CHARS} characters.")
        message = redact(message)  # after the length check: on a very long text this is slow
        box, used = ToolBox(self.assistant, message), Counter()
        agent = create_agent(self.model, make_tools(box), system_prompt=SYSTEM_PROMPT, middleware=[
            ModelCallLimitMiddleware(run_limit=MAX_STEPS, exit_behavior="end"), same_limits(box)])
        try:
            # LangChain runs several tool calls at the same time. The assistant counts requests for
            # one question at a time, so here they run one after the other, in the model's order.
            agent.invoke({"messages": [{"role": "user", "content": message}]},
                         {"callbacks": [used], "max_concurrency": 1})
            plan = box.plan()  # built from the tool results, never from the model's own words
        except Exception as error:  # the framework can raise many error types
            detail = hide_secrets(f"{type(error).__name__}: {error}", config.LLM_API_KEY)
            plan = Plan("error", MESSAGES["error"], steps=box.steps, error_type="api", error=detail[:300])
        plan.latency_s = round(time.perf_counter() - started, 3)
        usages = [used] + [r["result"] for r in box.rules]
        for name in ("calls", "input_tokens", "output_tokens"):
            setattr(plan, name, sum(getattr(u, name) for u in usages))
        return plan
