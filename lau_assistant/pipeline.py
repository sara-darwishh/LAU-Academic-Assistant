"""The whole path: question -> retrieve -> generate -> check -> result.

The terminal app, the web page and the evaluation all call Assistant.answer(),
so what we measure is exactly what students use.
"""
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone

from openai import APIError

from . import config
from .generation import correct, generate, has_several_topics, leading_verdict
from .grounding import explain, find_problems
from .llm import LLM, ModelOutputError, RateLimiter, Usage
from .privacy import hide_secrets, redact
from .retrieval import RetrievalError, Retriever
from .trace import Trace

MESSAGES = {
    "refused": "I couldn't find sufficient information about this in the official LAU documents "
               "currently available to me. This does not mean that it is not allowed. "
               "Please consult the relevant LAU office for confirmation.",
    "blocked": "I found related rules, but I could not confirm an answer from them. "
               "Please read the rules below or ask your academic advisor.",
    "error": "The assistant is temporarily unavailable. Please try again in a minute.",
}
# The model only chooses which of these to ask. It never writes the question itself.
CLARIFY = {
    "who": "Are you transferring to LAU from another university, or are you already an LAU student "
           "who wants to take a course elsewhere? The rules are different.",
    "where": "Is the other university in Lebanon or outside Lebanon? The rules are different.",
    "which_aid": "Which scholarship, financial aid or application do you mean? Each one has its own "
                 "conditions and dates.",
    "which_major": "Which major do you want to move to, and what is your major now? The requirements "
                   "depend on this.",
}


@dataclass
class Result:
    status: str                 # answered | refused | clarify | blocked | error
    answer: str
    verdict: str = "info"
    reason: str = ""            # why it was blocked, in words for the student
    note: str = ""              # a reminder that dates and amounts change
    about: str = ""             # for clarify: what is missing
    error_type: str = ""        # api | retrieval | invalid_model_response
    error: str = ""             # technical detail, never shown to the student
    claims: list = field(default_factory=list)    # answered: verified. blocked: rejected draft
    sources: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    correction: dict = None     # the one second chance: both answers, the reasons, and what it cost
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
            "document": meta.get("document", ""), "section": meta.get("section", ""),
            "subsection": meta.get("subsection", ""), "topic": meta.get("topic", ""),
            "wording": meta.get("wording", "official"), "last_verified": meta.get("last_verified", ""),
            "url": meta["source_url"], "quotes": list(quotes)}


def freshness_note(sources):
    """Scholarships and deadlines change. Say how old our copy is, from our own data."""
    dates = [s["last_verified"] for s in sources if s["topic"] in config.TIME_SENSITIVE and s["last_verified"]]
    if not dates:
        return ""
    return (f"Dates, amounts and conditions can change. Our text was last compared with the LAU "
            f"website on {min(dates)}. Check the official page before you decide.")


# "The rules do not mention an amount" is not an answer. It is a refusal in disguise.
NOTHING_FOUND = re.compile(
    r"\b(?:rules?|evidence|documents?)\b[^.]{0,30}?\b(?:do not|does not|don't|doesn't)\s+"
    r"(?:mention|provide|state|say|specify|contain|give|cover|address)\b", re.IGNORECASE)


def says_nothing(draft):
    """True if every claim only tells the student that the rules are silent."""
    return all(NOTHING_FOUND.search(c.text) and not NOTHING_FOUND.search(c.quote) for c in draft.claims)


def compose(draft):
    """The answer is built only from checked claims, so nothing unchecked can slip in."""
    text = " ".join(c.text for c in draft.claims)
    if draft.verdict == "info" or leading_verdict(draft.claims[0].text):
        return text
    return f"{draft.verdict.capitalize()}. {text}"


class Assistant:
    def __init__(self, retriever=None, writer=None, verifier=None,
                 k=None, log_path=config.LOG_PATH, topics=None, second_chance=True):
        """topics limits every search, for example to the repetition rules. None means all rules."""
        limiter = RateLimiter(config.LLM_RPM)
        self.retriever = retriever or Retriever()
        self.writer = writer or LLM(config.LLM_MODEL, limiter=limiter)
        self.verifier = verifier or LLM(config.VERIFIER_MODEL, limiter=limiter)
        self.k = k
        self.topics = topics
        self.second_chance = second_chance
        self.log_path = log_path

    def rules_shown(self, topics=None):
        """How many rules the model gets to read."""
        only_repeats = (topics or self.topics) == {config.REPEATS}
        return self.k or (config.TOP_K_REPEATS if only_repeats else config.TOP_K)

    def answer(self, question, topics=None):
        topics = topics or self.topics
        question = (question or "").strip()
        if not question:
            raise ValueError("Please enter a question.")
        if len(question) > config.MAX_QUESTION_CHARS:
            raise ValueError(f"Please keep it under {config.MAX_QUESTION_CHARS} characters.")
        question = redact(question)  # after the length check: on a very long text this is slow

        start = time.perf_counter()
        self.writer.usage, self.verifier.usage = Usage(), Usage()
        retrieved, trace = [], Trace()
        # A failure is never a refusal: it tells us nothing about the rules.
        try:
            search = self.retriever.only(topics) if topics else self.retriever
            with trace.step("search"):
                retrieved = search.retrieve(question, self.rules_shown(topics))
            result = self._decide(question, [chunk for _, chunk in retrieved], trace)
        except RetrievalError as error:
            result = self._failed("retrieval", error)
        except APIError as error:
            result = self._failed("api", error)
        except ModelOutputError as error:
            result = self._failed("invalid_model_response", error)

        result.retrieved = [{"chunk_id": c["chunk_id"], "score": round(s, 4)}
                            for s, c in retrieved]
        self._add_usage(result, time.perf_counter() - start)
        self._log(question, result, trace)
        return result

    def _decide(self, question, chunks, trace):
        with trace.step("write", self.writer):
            draft = generate(self.writer, question, chunks)
        if draft.status == "insufficient":
            return Result("refused", MESSAGES["refused"])
        if draft.status == "unclear":
            return Result("clarify", f"{CLARIFY[draft.about]} Please ask again with this detail.",
                          about=draft.about)
        if says_nothing(draft):
            return Result("refused", MESSAGES["refused"])
        claims = [asdict(c) for c in draft.claims]

        correction = None
        with trace.step("check", self.verifier):
            problems = find_problems(self.verifier, question, draft, chunks)
        # The five repetition rules on their own keep their original, measured behaviour.
        if problems and self.second_chance and has_several_topics(chunks):
            corrected, remaining, correction = self._correct_once(question, chunks, draft, problems, trace)
            if correction["outcome"] == "api_error":
                failed = self._failed("api", correction.pop("exception"))
                failed.correction = correction
                return failed
            if corrected:
                draft, problems = corrected, remaining
                claims = [asdict(c) for c in draft.claims]
        if problems:
            return Result("blocked", MESSAGES["blocked"], draft.verdict,
                          reason=explain(problems), claims=claims,
                          sources=[make_source(c) for c in chunks],
                          problems=[asdict(p) for p in problems], correction=correction)

        quotes = {}
        for claim in draft.claims:
            seen = quotes.setdefault(claim.evidence_id, [])
            if claim.quote not in seen:
                seen.append(claim.quote)
        by_id = {c["chunk_id"]: c for c in chunks}
        sources = [make_source(by_id[i], q) for i, q in quotes.items()]
        return Result("answered", compose(draft), draft.verdict, note=freshness_note(sources),
                      claims=claims, sources=sources, correction=correction)

    def _correct_once(self, question, chunks, draft, problems, trace):
        """One attempt, then the same complete check as for any other answer.

        Returns (corrected draft or None, its problems, a record of what happened). There is
        no loop here, and the caller never calls this twice."""
        def answer(of, found):
            return {"verdict": of.verdict, "claims": [asdict(c) for c in of.claims],
                    "problems": [asdict(p) for p in found]}

        before, start = [replace(u) for u in (self.writer.usage, self.verifier.usage)], time.perf_counter()
        record = {"outcome": "", "original": answer(draft, problems), "corrected": None}
        corrected, remaining, trace.attempt = None, problems, 2
        try:
            with trace.step("write", self.writer):
                second = correct(self.writer, question, chunks, draft, problems)
            if second.status != "answered" or says_nothing(second):
                record["outcome"] = "gave_up"     # it stays blocked
            else:
                with trace.step("check", self.verifier):
                    remaining = find_problems(self.verifier, question, second, chunks)
                corrected = second
                record["corrected"] = answer(second, remaining)
                record["outcome"] = "still_blocked" if remaining else "passed"
        except ModelOutputError as error:         # badly formed twice: it stays blocked
            record["outcome"], record["error"] = "invalid_reply", str(error)[:300]
        except APIError as error:                 # we learned nothing, so this is not a refusal
            record["outcome"], record["exception"] = "api_error", error
        spent = [after.minus(b) for after, b in zip((self.writer.usage, self.verifier.usage), before)]
        for name in ("calls", "retries", "cached_calls", "input_tokens", "output_tokens"):
            record[name] = sum(getattr(u, name) for u in spent)
        record["latency_s"] = round(time.perf_counter() - start, 3)
        record["waited_s"] = round(sum(u.waited_s for u in spent), 3)
        record["cost_usd"] = self._cost(spent)
        return corrected, remaining, record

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
        result.cost_usd = self._cost(usages)

    def _cost(self, usages):
        costs = [u.cost() for u in usages]
        same_price = self.writer.model == self.verifier.model
        return sum(costs) if same_price and None not in costs else None

    def _log(self, question, result, trace):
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
        if result.correction:  # numbers and check names only, never the text of an answer
            row["correction"] = {k: result.correction[k] for k in (
                "outcome", "calls", "retries", "input_tokens", "output_tokens", "latency_s", "waited_s", "cost_usd")}
            row["correction"]["reasons"] = sorted(
                {p["check"] for p in result.correction["original"]["problems"]})
        row["steps"] = trace.steps  # step names and numbers only, see trace.py
        if config.LOG_QUESTIONS:
            row.update(question=question, answer=result.answer, claims=result.claims,
                       problems=result.problems, correction_texts=result.correction)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as error:  # a full disk must not cost the student the answer
            print(f"Could not write the log: {type(error).__name__}")
