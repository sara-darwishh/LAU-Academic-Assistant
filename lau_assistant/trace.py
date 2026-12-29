"""Where did the time go? A trace is the list of steps behind one answer: search, write, check.
A correction repeats write and check with attempt 2.

It holds step names and numbers only: never a question, an answer, a rule text or an error message.
It only watches. It never changes what a step receives, returns or raises.
"""
import time
from contextlib import contextmanager
from dataclasses import replace

COUNTED = ("calls", "retries", "cached_calls", "input_tokens", "output_tokens")


class Trace:
    def __init__(self, clock=time.perf_counter):
        self.steps, self.attempt, self._clock = [], 1, clock

    @contextmanager
    def step(self, name, llm=None):
        """Measure what happens inside `with`. If llm is given, its requests and tokens count too."""
        before, start, ok = replace(llm.usage) if llm else None, self._clock(), False
        try:
            yield
            ok = True
        finally:  # a failed step is kept too, and its error goes on unchanged
            record = {"step": name, "attempt": self.attempt, "ok": ok, "seconds": round(self._clock() - start, 3)}
            if llm:
                used = llm.usage.minus(before)
                record.update({k: getattr(used, k) for k in COUNTED}, waited_s=round(used.waited_s, 3))
            self.steps.append(record)
