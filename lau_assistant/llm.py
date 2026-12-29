"""One place that talks to the LLM: retries, rate limit, token counts, optional cache."""
import hashlib
import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, APIStatusError, OpenAI

from . import config

# Temporary errors that may succeed if we try again.
RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
LONGEST_WAIT = 90


class ModelOutputError(ValueError):
    """The model replied, but not in the format we asked for."""


def is_retryable(error):
    if isinstance(error, APIConnectionError):  # no internet, or a timeout
        return True
    if not isinstance(error, APIStatusError) or error.status_code not in RETRYABLE_CODES:
        return False  # wrong key, wrong model name...: it will fail the same way again
    # A used-up DAILY quota also arrives as 429, but waiting a minute will not fix it.
    return "perday" not in str(error).lower().replace(" ", "").replace("_", "")


def wait_seconds(attempt, base=5, cap=60):
    """Exponential backoff: about 5, 10, 20, 40 seconds."""
    return min(cap, base * 2 ** (attempt - 1)) + random.uniform(0, 1)


def pause_before_retry(attempt, error):
    """A busy server or a lost connection is often fine again at once, so the first retry is quick
    and a student waits less. Too many requests (429) needs real time. The server may ask for more."""
    too_many = getattr(error, "status_code", None) == 429
    ours = 1 + random.uniform(0, 1) if attempt == 1 and not too_many else wait_seconds(attempt)
    return max(ours, server_wait(error))


def server_wait(error):
    """Seconds the server asked us to wait (Retry-After header), or 0."""
    response = getattr(error, "response", None)
    try:
        return float(response.headers.get("retry-after", 0)) if response is not None else 0
    except ValueError:
        return 0


def call_with_retry(make_request, max_attempts=5, sleep=time.sleep, on_retry=None):
    for attempt in range(1, max_attempts + 1):
        try:
            return make_request()
        except (APIConnectionError, APIStatusError) as error:
            delay = pause_before_retry(attempt, error)
            if not is_retryable(error) or attempt == max_attempts or delay > LONGEST_WAIT:
                raise
            code = getattr(error, "status_code", "connection")
            print(f"  Temporary error ({code}). Attempt {attempt}/{max_attempts}, "
                  f"waiting {delay:.0f}s...")
            if on_retry:
                on_retry(delay)
            sleep(delay)


class RateLimiter:
    """At most `per_minute` requests in any 60 seconds. The writer and the verifier
    share one limiter, because they share one API quota."""

    def __init__(self, per_minute, clock=time.monotonic, sleep=time.sleep):
        self.per_minute = int(per_minute or 0)
        self.sent = deque()
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()

    def wait(self):
        """Wait if needed, and return how long that took."""
        if self.per_minute <= 0:
            return 0.0
        waited = 0.0
        with self.lock:
            while True:
                now = self.clock()
                while self.sent and now - self.sent[0] >= 60:
                    self.sent.popleft()
                if len(self.sent) < self.per_minute:
                    self.sent.append(now)
                    return waited
                pause = 60 - (now - self.sent[0]) + 0.05
                self.sleep(pause)
                waited += pause


@dataclass
class Usage:
    """Totals for one question."""
    calls: int = 0           # requests really sent, including failed ones
    retries: int = 0         # how many of those repeated a failed request
    cached_calls: int = 0    # replies read from disk: not requests, no tokens
    input_tokens: int = 0
    output_tokens: int = 0
    waited_s: float = 0.0    # time spent pausing, not working

    def minus(self, earlier):
        """What was used since an earlier copy of this object."""
        return Usage(**{name: value - getattr(earlier, name) for name, value in vars(self).items()})

    def cost(self):
        if config.PRICE_INPUT_PER_M is None or config.PRICE_OUTPUT_PER_M is None:
            return None
        return (self.input_tokens * config.PRICE_INPUT_PER_M
                + self.output_tokens * config.PRICE_OUTPUT_PER_M) / 1_000_000


class LLM:
    """ask_json(...) sends a system + user message and returns checked data."""

    def __init__(self, model=None, client=None, limiter=None, cache_dir=None,
                 max_attempts=3, sleep=time.sleep):
        self.model = model or config.LLM_MODEL
        self.usage = Usage()
        self.limiter = limiter or RateLimiter(0)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_attempts = max_attempts
        self.sleep = sleep
        if client is None:
            if not config.has_llm_settings():
                raise RuntimeError(
                    "Missing LLM settings. Copy .env.example to .env and fill it in.")
            # max_retries=0: otherwise the SDK retries inside our own retries.
            client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                            max_retries=0, timeout=60)
        self.client = client

    def ask_json(self, system, user, parse=lambda data: data):
        """Return parse(reply). A badly formed reply gets ONE second chance, then
        ModelOutputError, so bad output can never cause endless requests."""
        message, error = user, None
        for _ in range(2):
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": message}]
            text, cached = self._cached(messages), True
            if text is None:
                text, cached = self._request(messages), False
            try:
                result = parse(parse_json_object(text))
            except ModelOutputError as problem:
                error = problem
                message = (f"{user}\n\nYour previous reply was rejected: {problem}. "
                           f"Return one valid JSON object only.")
                continue
            if cached:
                self.usage.cached_calls += 1
            else:
                self._save(messages, text)  # only good replies are worth keeping
            return result
        raise error

    def choose_tools(self, messages, tools):
        """Send a conversation with tools. Returns the reply message as a dictionary."""
        response = self._send(messages, tools=tools)
        if not response.choices:
            raise ModelOutputError("the model returned no choices")
        # Keep every field: some providers need their own extra fields sent back.
        return response.choices[0].message.model_dump(exclude_none=True)

    def _request(self, messages):
        response = self._send(messages, response_format={"type": "json_object"})
        return (response.choices[0].message.content or "") if response.choices else ""

    def _send(self, messages, **options):
        def send():
            self.usage.waited_s += self.limiter.wait()
            self.usage.calls += 1
            return self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0, **options)

        def count_retry(delay):
            self.usage.retries += 1
            self.usage.waited_s += delay

        response = call_with_retry(send, self.max_attempts, self.sleep, count_retry)
        if response.usage:
            self.usage.input_tokens += response.usage.prompt_tokens or 0
            self.usage.output_tokens += response.usage.completion_tokens or 0
        return response

    def _cache_file(self, messages):
        key = json.dumps([config.LLM_BASE_URL, self.model, messages], ensure_ascii=False)
        return self.cache_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")

    def _cached(self, messages):
        if not self.cache_dir:
            return None
        try:
            return json.loads(self._cache_file(messages).read_text(encoding="utf-8"))["reply"]
        except (OSError, ValueError, KeyError, TypeError):
            return None  # not saved yet, or the file was damaged

    def _save(self, messages, text):
        if not self.cache_dir:
            return
        path = self._cache_file(messages)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first, so stopping halfway leaves no broken file.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model": self.model, "reply": text},
                                        ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)


def parse_json_object(text):
    """Accept a JSON object, even wrapped in ```json fences or extra words."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ModelOutputError("the reply contained no JSON object")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        raise ModelOutputError(f"the JSON was invalid ({error.msg})") from error
