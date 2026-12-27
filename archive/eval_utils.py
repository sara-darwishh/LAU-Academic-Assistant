
"""Helpers for step2_evaluate.py:
Retry temporary API errors and summarize evaluation results.
"""

import random
import time

from openai import APIConnectionError, APIStatusError

PASSED = "passed"
FAILED = "failed"
NOT_EVALUATED = "not_evaluated"

# Temporary errors that may succeed if we try again.
RETRYABLE_CODES = {429, 500, 502, 503, 504}


def is_retryable(error):
    if isinstance(error, APIConnectionError):
        return True

    return (
        isinstance(error, APIStatusError)
        and error.status_code in RETRYABLE_CODES
    )


def wait_seconds(attempt, base=5, cap=60):
    """Exponential backoff: approximately 5, 10, 20, 40 seconds."""
    return min(cap, base * 2 ** (attempt - 1)) + random.uniform(0, 1)


def call_with_retry(make_request, max_attempts=5, sleep=time.sleep):
    """Retry temporary API errors up to five attempts."""

    for attempt in range(1, max_attempts + 1):
        try:
            return make_request()

        except (APIConnectionError, APIStatusError) as error:
            if not is_retryable(error) or attempt == max_attempts:
                raise

            delay = wait_seconds(attempt)
            code = getattr(error, "status_code", "connection")

            print(
                f"  Temporary error ({code}). "
                f"Attempt {attempt}/{max_attempts}, "
                f"waiting {delay:.0f}s..."
            )

            sleep(delay)


def print_summary(results):
    """Print evaluation results, excluding API errors from the pass rate."""

    def count(rows, status):
        return sum(1 for row in rows if row["status"] == status)

    passed = count(results, PASSED)
    failed = count(results, FAILED)
    skipped = count(results, NOT_EVALUATED)

    evaluated = passed + failed

    print("\n===== SUMMARY =====")
    print(f"Total questions:           {len(results)}")
    print(f"Passed:                    {passed}")
    print(f"Failed:                    {failed}")
    print(f"Not evaluated (API error): {skipped}")

    if evaluated:
        print(
            f"Pass rate:                 "
            f"{passed / evaluated:.2%} "
            f"({passed} of {evaluated} evaluated)"
        )
    else:
        print("Pass rate:                 Not available")

    print()

    for category in dict.fromkeys(row["category"] for row in results):
        rows = [row for row in results if row["category"] == category]

        ok = count(rows, PASSED)
        bad = count(rows, FAILED)
        not_evaluated = count(rows, NOT_EVALUATED)

        print(
            f"{category}: {ok}/{ok + bad} passed, "
            f"{not_evaluated} not evaluated"
        )

    if skipped:
        ids = [
            row["id"]
            for row in results
            if row["status"] == NOT_EVALUATED
        ]
        print(f"\nRun again later: question(s) {ids}")
