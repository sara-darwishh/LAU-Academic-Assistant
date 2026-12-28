"""Does the agent choose the right tools, with the right values?

Run:  python -m evals.run_agent                      needs an API key
      python -m evals.run_agent --agent langchain    the same test for the LangChain version

It stops after --max-requests real requests (60 unless you change it), retries included, and
still saves what it has. It opens agent_cases.json and no other dataset.

A case passes when the set of tools, and every calculator value, match exactly.
Rule answers are not judged here: evals/run_rag.py does that.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from evals import datasets_info
from evals.metrics import show
from evals.request_meter import RequestMeter, RunStopped

RESULTS = Path(__file__).parent / "results"
MAX_REQUESTS = 60  # the plain agent needed 33 for the 12 messages


def check(case, steps):
    """Compare the calls that were made with the expected ones."""
    done = [s for s in steps if s["ok"]]
    tools = {s["tool"] for s in done}
    calculations = [s["arguments"] for s in done if s["tool"] == "calculate_repeat"]
    asked = {m for s in done if s["tool"] == "ask_student" for m in s["arguments"]["missing"]}
    return {"tools": tools == set(case["expected_tools"]),
            "values": calculations == ([case["expected_arguments"]] if case["expected_arguments"] else []),
            "asked": asked == set(case["expected_missing"])}


def not_run(case, why):
    print(f"error  {case['id']:<4} not finished: {why}")
    return {"case": case, "status": "error", "error": f"not finished: {why}", "checks": None,
            "steps": [], "latency_s": 0.0, "calls": 0, "tokens": 0}


def evaluate(planner, cases, meter=None):
    rows = []
    for number, case in enumerate(cases):
        before = len(meter.log) if meter else 0
        try:
            plan = planner.plan(case["message"])
            if meter and plan.calls > len(meter.log) - before:
                raise RunStopped("some requests were sent without being counted")
        except (RunStopped, KeyboardInterrupt) as stop:
            return rows + [not_run(c, str(stop) or "stopped by hand") for c in cases[number:]]
        checks = None if plan.status == "error" else check(case, plan.steps)
        rows.append({"case": case, "status": plan.status, "error": plan.error, "checks": checks,
                     "steps": plan.steps, "latency_s": plan.latency_s, "calls": plan.calls,
                     "tokens": plan.input_tokens + plan.output_tokens})
        verdict = "error " if checks is None else "passed" if all(checks.values()) else "FAILED"
        print(f"{verdict} {case['id']:<4} {[s['tool'] for s in plan.steps]}  {case['message'][:60]}")
        if plan.error:
            print(f"            {plan.error}")
        elif not all(checks.values()):
            print(f"            wrong: {', '.join(k for k, ok in checks.items() if not ok)}. "
                  f"Values used: {[s['arguments'] for s in plan.steps if s['ok']]}")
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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["plain", "langchain"], default="plain")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS)
    args = parser.parse_args(argv)
    from lau_assistant import config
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
    with RequestMeter(config.LLM_BASE_URL, args.max_requests) as meter:
        rows = evaluate(planner, cases, meter)
    used = meter.report()
    summary = summarize(rows) + (
        f"\nReally sent: {used['requests']} requests (limit {used['limit']}), {used['failed_requests']} failed"
        f"\nTokens reported by the provider: {used['input_tokens']} in, {used['output_tokens']} out, "
        f"{used['total_tokens']} in total")
    print(f"\n===== {args.agent.upper()} AGENT =====\n{summary}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"agent_{args.agent}_{datetime.now():%Y%m%d-%H%M%S}.json"
    with path.open("x", encoding="utf-8") as file:  # x: stop instead of replacing a file
        json.dump({"agent": args.agent, "model": planner.model_name, "dataset_fingerprint": mark,
                   "summary": summary.splitlines(), "usage": used, "rows": rows},
                  file, indent=2, ensure_ascii=False)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
