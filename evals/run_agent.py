"""Does the agent choose the right tools, with the right values?

Run:  python -m evals.run_agent                      needs an API key
      python -m evals.run_agent --agent langchain    the same test for the LangChain version

A case passes when the set of tools, and every calculator value, match exactly.
Rule answers are not judged here: evals/run_rag.py does that.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from evals import datasets_info
from evals.metrics import show

RESULTS = Path(__file__).parent / "results"


def check(case, steps):
    """Compare the calls that were made with the expected ones."""
    done = [s for s in steps if s["ok"]]
    tools = {s["tool"] for s in done}
    calculations = [s["arguments"] for s in done if s["tool"] == "calculate_repeat"]
    asked = {m for s in done if s["tool"] == "ask_student" for m in s["arguments"]["missing"]}
    return {"tools": tools == set(case["expected_tools"]),
            "values": calculations == ([case["expected_arguments"]] if case["expected_arguments"] else []),
            "asked": asked == set(case["expected_missing"])}


def evaluate(planner, cases):
    rows = []
    for case in cases:
        plan = planner.plan(case["message"])
        checks = None if plan.status == "error" else check(case, plan.steps)
        rows.append({"case": case, "status": plan.status, "error": plan.error, "checks": checks,
                     "steps": plan.steps, "latency_s": plan.latency_s, "calls": plan.calls,
                     "tokens": plan.input_tokens + plan.output_tokens})
        verdict = "error " if checks is None else "passed" if all(checks.values()) else "FAILED"
        print(f"{verdict} {case['id']:<4} {[s['tool'] for s in plan.steps]}  {case['message'][:60]}")
    return rows


def summarize(rows):
    done = [r for r in rows if r["checks"] is not None]
    rejected = sum(not s["ok"] for r in rows for s in r["steps"])
    lines = [f"Evaluated {len(done)} of {len(rows)} (errors are not counted as failures)",
             show("Fully correct", sum(all(r["checks"].values()) for r in done), len(done)),
             show("Right tools", sum(r["checks"]["tools"] for r in done), len(done)),
             show("Right calculator values", sum(r["checks"]["values"] for r in done), len(done)),
             f"Tool calls stopped by our own checks: {rejected}"]
    if done:
        lines.append(f"Average per message: {sum(r['calls'] for r in done) / len(done):.1f} requests, "
                     f"{sum(r['tokens'] for r in done) / len(done):.0f} tokens")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["plain", "langchain"], default="plain")
    args = parser.parse_args()
    from lau_assistant.agent import Planner
    from lau_assistant.pipeline import Assistant
    try:
        assistant = Assistant(log_path=None)
    except RuntimeError as error:
        raise SystemExit(str(error))
    if args.agent == "langchain":
        from experiments.langchain_agent import LangChainPlanner
        planner = LangChainPlanner(assistant)
    else:
        planner = Planner(assistant)

    cases, mark = datasets_info.load("agent_cases.json")
    rows = evaluate(planner, cases)
    summary = summarize(rows)
    print(f"\n===== {args.agent.upper()} AGENT =====\n{summary}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"agent_{args.agent}_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"agent": args.agent, "model": planner.model_name, "dataset_fingerprint": mark,
                                "summary": summary.splitlines(), "rows": rows},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
