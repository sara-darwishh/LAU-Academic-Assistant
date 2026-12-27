"""Does the checker catch bad answers? Tests the checker itself, on hand-labelled cases.

POSITIVE = a bad answer that should be rejected.  NEGATIVE = a good one to accept.

Three reports, from one set of LLM calls:
  code      layer 1 alone
  llm       layer 2 alone
  combined  rejected if either layer rejects, as in the real assistant

Two datasets, always reported separately:
  grounding_cases.json  the original 28 single claims
  answer_cases.json     18 whole answers: relevance, completeness, yes/no verdicts

Run:  python -m evals.run_grounding              everything (needs an API key)
      python -m evals.run_grounding --code-only  free, no key
LLM replies are cached, so an interrupted run continues where it stopped.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from openai import APIError

from evals import datasets_info
from evals.metrics import confusion
from lau_assistant import config
from lau_assistant.generation import Claim
from lau_assistant.grounding import VERIFIER_PROMPT, check_with_code, check_with_llm
from lau_assistant.llm import LLM, ModelOutputError, RateLimiter
from lau_assistant.privacy import hide_secrets

FOLDER = Path(__file__).parent
LAYERS = ("code", "llm", "combined")
CATEGORIES = {  # the original type names -> the groups in the report
    "invented number": "invented facts", "wrong number": "invented facts",
    "wrong grade": "invented facts", "wrong code": "invented facts",
    "invented quote": "invented facts", "false claim from question": "invented facts",
    "flipped meaning": "flipped meanings", "wrong logic": "flipped meanings",
    "missing condition": "missing conditions",
    "invented consequence": "unsupported consequences",
    "invented condition": "unsupported consequences",
    "rule not retrieved": "incorrect evidence", "incorrect evidence": "incorrect evidence",
    "irrelevant answer": "irrelevant answers", "incomplete answer": "incomplete answers",
    "wrong verdict": "wrong yes/no verdicts",
}


def load_cases(name):
    """Give both files the same shape. The files themselves are never changed."""
    items, mark = datasets_info.load(name)
    if name == "grounding_cases.json":
        items = [{"id": i["id"], "question": i["question"], "verdict": i["verdict"],
                  "claims": [{"text": i["claim"], "evidence_id": i["evidence_id"], "quote": i["quote"]}],
                  "should_reject": not i["supported"], "category": i["type"]} for i in items]
    return items, mark


def run(cases, chunks, llm=None):
    """For each layer, "rejected" is True, False, or None when we have no result."""
    rows = []
    for case in cases:
        claims = [Claim(**c) for c in case["claims"]]
        code = check_with_code(case["question"], claims, chunks)
        found, error = None, "" if llm else "not run"
        if llm:
            try:
                found = check_with_llm(llm, case["question"], case["verdict"], claims, chunks)
            except (APIError, ModelOutputError) as problem:
                error = hide_secrets(f"{type(problem).__name__}: {problem}", config.LLM_API_KEY)[:300]
        by_llm = None if found is None else bool(found)
        rows.append({
            **case,
            "rejected": {"code": bool(code), "llm": by_llm,
                         "combined": True if code else by_llm},
            "code_problems": [vars(p) for p in code],
            "llm_problems": [vars(p) for p in found or []],
            "llm_error": error})
        if llm:
            print(f"  {case['id']}: " + (error or ("rejected" if by_llm else "accepted")))
    return rows


def report(rows, layer):
    done = [r for r in rows if r["rejected"][layer] is not None]
    if layer == "combined" and not any(r["rejected"]["llm"] is not None for r in rows):
        done = []  # without any LLM result this would only repeat the code report
    if not done:
        return {"status": "PENDING: the LLM layer has not been run"}
    groups = {}
    for r in done:
        if r["should_reject"]:
            group = groups.setdefault(CATEGORIES[r["category"]], [0, 0])
            group[0] += r["rejected"][layer]
            group[1] += 1
    return {
        "status": "complete" if len(done) == len(rows) else "PARTIAL",
        "evaluated": len(done), "not_evaluated": len(rows) - len(done),
        **confusion([(r["should_reject"], r["rejected"][layer]) for r in done]),
        "caught_by_category": {g: f"{hit}/{n}" for g, (hit, n) in groups.items()},
        "missed": [r["id"] for r in done if r["should_reject"] and not r["rejected"][layer]],
        "wrongly_blocked": [r["id"] for r in done if not r["should_reject"] and r["rejected"][layer]]}


def show(name, layer, data):
    print(f"\n--- {name} | {layer} ---")
    if "tp" not in data:
        print(data["status"])
        return
    print(f"{data['status']}: {data['evaluated']} evaluated, {data['not_evaluated']} not evaluated")
    print(f"TP {data['tp']}  TN {data['tn']}  FP {data['fp']}  FN {data['fn']}")
    print("  ".join(f"{m} " + ("n/a" if data[m] is None else f"{data[m]:.1%}")
                    for m in ("accuracy", "precision", "recall", "f1")))
    for group, caught in data["caught_by_category"].items():
        print(f"  {group:<26} caught {caught}")
    print(f"  missed: {data['missed'] or 'none'}   wrongly blocked: {data['wrongly_blocked'] or 'none'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    llm = None
    if args.code_only:
        print("Code layer only. The LLM and combined reports stay pending.")
    elif not config.has_llm_settings():
        print("No API key found, so only the code layer can run.")
    else:
        llm = LLM(config.VERIFIER_MODEL, limiter=RateLimiter(config.LLM_RPM),
                  cache_dir=FOLDER / ".cache", max_attempts=5)

    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = {layer: {} for layer in LAYERS}
    for name in ("grounding_cases.json", "answer_cases.json"):
        cases, mark = load_cases(name)
        rows = run(cases, chunks, llm)
        for layer in LAYERS:
            data = report(rows, layer)
            show(name, layer, data)
            output[layer][name] = {"dataset_fingerprint": mark, "report": data, "cases": rows}

    results = FOLDER / "results"
    results.mkdir(exist_ok=True)
    print()
    for layer in LAYERS:
        path = results / f"grounding_{layer}_{stamp}.json"
        path.write_text(json.dumps({
            "layer": layer, "time": stamp,
            "positive_means": "a bad answer that should be rejected",
            "verifier_model": llm.model if llm and layer != "code" else None,
            "verifier_prompt": datasets_info.fingerprint(VERIFIER_PROMPT),
            "datasets": output[layer]}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
