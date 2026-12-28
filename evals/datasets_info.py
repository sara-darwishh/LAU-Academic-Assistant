"""Load datasets, and notice if one has changed.

fingerprints.json stores a hash of every dataset. A changed label changes the hash, the
tests fail, and nobody can edit the answers silently. If you change a dataset on purpose:
1. write the reason in docs/DATASETS.md   2. run: python -m evals.datasets_info --accept
The sealed test sets are never accepted this way.
"""
import argparse
import hashlib
import json
from pathlib import Path

from lau_assistant.config import REPEATS

FOLDER = Path(__file__).parent / "datasets"
FINGERPRINTS = FOLDER / "fingerprints.json"
SEALED = {"test.json", "test_v2.json"}
# The first datasets were written when the assistant knew only the five repetition rules.
# Some of their "not covered" questions are covered now, so they keep their original scope.
TOPICS = {"dev.json": {REPEATS}, "test.json": {REPEATS}}


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read(name):
    """read_text turns Windows line endings into \\n, so Git cannot change the hash."""
    return (FOLDER / name).read_text(encoding="utf-8")


def load(name):
    """Return (items, fingerprint), or stop if the file was changed."""
    text = read(name)
    actual, expected = fingerprint(text), json.loads(read("fingerprints.json")).get(name)
    if actual != expected:
        raise SystemExit(f"{name} has changed since it was recorded. See evals/datasets_info.py.")
    return json.loads(text), actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accept", action="store_true")
    args = parser.parse_args()
    recorded = json.loads(read("fingerprints.json"))
    for path in sorted(FOLDER.glob("*.json")):
        if path == FINGERPRINTS:
            continue
        actual = fingerprint(read(path.name))
        same = recorded.get(path.name) == actual
        if not same and args.accept and path.name not in SEALED:
            recorded[path.name] = actual
            print(f"{path.name}: new fingerprint accepted")
        else:
            print(f"{path.name}: {'unchanged' if same else 'CHANGED'}")
    if args.accept:
        FINGERPRINTS.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
