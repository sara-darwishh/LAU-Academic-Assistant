"""The main numbers in the README and docs, counted again from the saved reports.

If a page and a report disagree, one of them is wrong. Correct the page, never the report."""
import json
from collections import Counter

import pytest

from evals.metrics import score
from lau_assistant import config

RESULTS = config.ROOT / "evals" / "results"


def page(name):
    return (config.ROOT / name).read_text(encoding="utf-8")


def report(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,dataset,written", [
    ("rag_dev_20261228-013719", "dev", "68 of 69 correct, 0 wrong answers, 1 false refusal"),
    ("rag_dev_v2_20261228-170412", "dev_v2", "60 of 69 correct, 0 wrong, 3 false refusals"),
    ("rag_dev_v2_20261228-173540", "dev_v2", "59 of 69 correct, 2 wrong, 6 false refusals"),
    ("rag_dev_v2_20261228-175506", "dev_v2", "65 of 69 correct, 0 wrong"),
])
def test_the_scores_of_the_whole_assistant(name, dataset, written):
    items = {i["id"]: i for i in json.loads(page(f"evals/datasets/{dataset}.json"))}
    rows = report(name)["rows"]
    found = Counter(score(items[r["item"]["id"]], r["result"]) for r in rows)
    line = next(x for x in page("docs/EVALUATION.md").splitlines() if name.split("rag_")[1] in x and written.split(",")[0] in x)
    assert written in line.replace("**", "")
    assert f"{found['correct']} of {len(rows)} correct, {found['wrong_answer']} wrong" in line.replace("**", "")
    if "false refusal" in written:
        assert f"{found['false_refusal']} false refusal" in line


def test_the_readme_uses_the_newest_score():
    found = Counter(r["outcome"] for r in report("rag_dev_v2_20261228-175506")["rows"])
    assert (f"**{found['correct']} correct, {found['wrong_answer']} wrong**, {found['incomplete']} incomplete, "
            f"{found['false_refusal']} wrongly refused") in page("README.md")


def test_the_checker(chunks):
    counts = {layer: {name: d["report"] for name, d in report(f"grounding_{layer}_20261227-233504")["datasets"].items()}
              for layer in ("code", "combined")}
    for name in ("grounding_cases.json", "answer_cases.json"):
        code, both = counts["code"][name], counts["combined"][name]
        bad = code["tp"] + code["fn"]
        assert f"Code alone stops {code['tp']} of {bad} bad ones, both checks stop {both['tp']} of {bad}" in page("README.md")
        assert code["fp"] == both["fp"] == 0


def test_the_earlier_and_lower_score_of_the_checker_is_told_too():
    old = [d["report"] for d in report("grounding_combined_20261227-220200")["datasets"].values()]
    claims, answers = (f"{d['tp']} of {d['tp'] + d['fn']} bad" for d in old)
    text = page("docs/EVALUATION.md")
    assert f"{claims} claims ({old[0]['missed'][0]} was missed)" in text
    assert f"{answers} answers ({' and '.join(old[1]['missed'])} were missed)" in text


def test_the_two_agents():
    plain, chain = report("agent_plain_20261228-171826"), report("agent_langchain_20261228-202303")
    passed = [sum(all(r["checks"].values()) for r in x["rows"]) for x in (plain, chain)]
    assert f"| {passed[0]} fully correct | {passed[1]} fully correct" in page("README.md")
    text, used = page("docs/EVALUATION.md"), chain["usage"]
    assert f"{sum(r['tokens'] for r in plain['rows']):,}" in text and f"{used['total_tokens']:,}" in text
    assert f"{used['requests']} really sent" in text and f"{sum(r['calls'] for r in plain['rows'])}, by the agent" in text


def test_the_pipeline_numbers_in_the_readme_come_from_the_laptop():
    laptop = report("pipeline_benchmark_20261229-171605")
    first = laptop["runs"]["first run"]
    assert laptop["computer"]["system"].startswith("Windows") and all(laptop["checks"].values())
    assert (f"{laptop['documents']:,} **generated** documents in {first['seconds']:.1f} seconds with "
            f"{first['peak_memory_mb']} MB") in page("README.md")
    assert "100,000" not in page("README.md")


def test_the_number_of_rules(chunks):
    condensed = sum(c["metadata"]["wording"] == "condensed" for c in chunks)
    pages = len({c["metadata"]["source_url"] for c in chunks})
    assert f"{len(chunks)} short rules from {pages} LAU pages" in page("README.md")
    assert f"{condensed} of the {len(chunks)} are shortened" in page("README.md")
