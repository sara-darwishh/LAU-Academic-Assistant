"""The whole path: question -> retrieve -> generate -> check -> result.

The terminal app, the web page and the evaluation all call Assistant.answer(),
so what we measure is exactly what students use.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from openai import APIError

from . import config
from .generation import generate, leading_verdict
from .grounding import explain, find_problems
from .llm import LLM, ModelOutputError, RateLimiter, Usage
from .privacy import hide_secrets, redact
from .retrieval import RetrievalError, Retriever

MESSAGES = {
    "refused": "I cannot determine the answer from the available LAU regulations.",
    "blocked": "I found related rules, but I could not confirm an answer from them. "
               "Please read the rules below or ask your academic advisor.",
    "error": "The assistant is temporarily unavailable. Please try again in a minute.",
}


@dataclass
class Result:
    status: str                 # answered | refused | blocked | error
    answer: str
    verdict: str = "info"
    reason: str = ""            # why it was blocked, in words for the student
    error_type: str = ""        # api | retrieval | invalid_model_response
    error: str = ""             # technical detail, never shown to the student
    claims: list = field(default_factory=list)    # answered: verified. blocked: rejected draft
    sources: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    latency_s: float = 0.0      # total time
    waited_s: float = 0.0       # part of it spent on rate limits and retries
    calls: int = 0
    retries: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = None


def make_source(chunk, quotes=()):
    """Links and titles come from our own data, never from the model."""
    meta = chunk["metadata"]
    return {"chunk_id": chunk["chunk_id"], "rule_id": meta["rule_id"],
            "title": meta["rule_title"], "academic_year": meta["academic_year"],
            "url": meta["source_url"], "quotes": list(quotes)}


def compose(draft):
    """The answer is built only from checked claims, so nothing unchecked can slip in."""
    text = " ".join(c.text for c in draft.claims)
    if draft.verdict == "info" or leading_verdict(draft.claims[0].text):
        return text
    return f"{draft.verdict.capitalize()}. {text}"


class Assistant:
    def __init__(self, retriever=None, writer=None, verifier=None,
                 k=config.TOP_K, log_path=config.LOG_PATH):
        limiter = RateLimiter(config.LLM_RPM)
        self.retriever = retriever or Retriever()
        self.writer = writer or LLM(config.LLM_MODEL, limiter=limiter)
        self.verifier = verifier or LLM(config.VERIFIER_MODEL, limiter=limiter)
        self.k = k
        self.log_path = log_path

    def answer(self, question):
        question = redact((question or "").strip())
        if not question:
            raise ValueError("Please enter a question.")
        if len(question) > config.MAX_QUESTION_CHARS:
            raise ValueError(f"Please keep it under {config.MAX_QUESTION_CHARS} characters.")

        start = time.perf_counter()
        self.writer.usage, self.verifier.usage = Usage(), Usage()
        retrieved = []
        # A failure is never a refusal: it tells us nothing about the rules.
        try:
            retrieved = self.retriever.retrieve(question, self.k)
            result = self._decide(question, [chunk for _, chunk in retrieved])
        except RetrievalError as error:
            result = self._failed("retrieval", error)
        except APIError as error:
            result = self._failed("api", error)
        except ModelOutputError as error:
            result = self._failed("invalid_model_response", error)

        result.retrieved = [{"chunk_id": c["chunk_id"], "score": round(s, 4)}
                            for s, c in retrieved]
        self._add_usage(result, time.perf_counter() - start)
        self._log(question, result)
        return result

    def _decide(self, question, chunks):
        draft = generate(self.writer, question, chunks)
        if draft.status == "insufficient":
            return Result("refused", MESSAGES["refused"])
        claims = [asdict(c) for c in draft.claims]

        problems = find_problems(self.verifier, question, draft, chunks)
        if problems:
            return Result("blocked", MESSAGES["blocked"], draft.verdict,
                          reason=explain(problems), claims=claims,
                          sources=[make_source(c) for c in chunks],
                          problems=[asdict(p) for p in problems])

        quotes = {}
        for claim in draft.claims:
            seen = quotes.setdefault(claim.evidence_id, [])
            if claim.quote not in seen:
                seen.append(claim.quote)
        by_id = {c["chunk_id"]: c for c in chunks}
        return Result("answered", compose(draft), draft.verdict, claims=claims,
                      sources=[make_source(by_id[i], q) for i, q in quotes.items()])

    @staticmethod
    def _failed(error_type, error):
        detail = hide_secrets(f"{type(error).__name__}: {error}", config.LLM_API_KEY)
        return Result("error", MESSAGES["error"], error_type=error_type, error=detail[:300])

    def _add_usage(self, result, seconds):
        usages = [self.writer.usage, self.verifier.usage]
        for name in ("calls", "retries", "cached_calls", "input_tokens", "output_tokens"):
            setattr(result, name, sum(getattr(u, name) for u in usages))
        result.waited_s = round(sum(u.waited_s for u in usages), 3)
        result.latency_s = round(seconds, 3)
        costs = [u.cost() for u in usages]
        same_price = self.writer.model == self.verifier.model
        result.cost_usd = sum(costs) if same_price and None not in costs else None

    def _log(self, question, result):
        """One JSON line per request. This is our monitoring. Words that a student or
        the model wrote are left out unless LOG_QUESTIONS is turned on."""
        if not self.log_path:
            return
        row = {"id": uuid.uuid4().hex[:8],
               "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "status": result.status, "error_type": result.error_type, "error": result.error,
               "failed_checks": sorted({p["check"] for p in result.problems}),
               "shown_rules": [s["chunk_id"] for s in result.sources], "retrieved": result.retrieved}
        for name in ("latency_s", "waited_s", "calls", "retries", "cached_calls",
                     "input_tokens", "output_tokens", "cost_usd"):
            row[name] = getattr(result, name)
        if config.LOG_QUESTIONS:
            row.update(question=question, answer=result.answer, claims=result.claims,
                       problems=result.problems)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as error:  # a full disk must not cost the student the answer
            print(f"Could not write the log: {type(error).__name__}")
