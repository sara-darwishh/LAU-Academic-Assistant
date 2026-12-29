"""No answer must still help: the right official page, and only rules that we really have."""
import json
from urllib.parse import urlparse

import pytest

from lau_assistant import config
from lau_assistant.official_links import PAGES, SCHOOLS, SUBJECTS, help_for
from test_api import ANSWER, REFUSAL, client

SARA = "i am computer eng student in my  2nd year and i want to transfer to business major.what is required for me"


def titles(question):
    return [link["url"] for link in help_for(question)["links"]]


def test_every_link_is_an_official_https_page():
    for _, url, _ in PAGES.values():
        parts = urlparse(url)
        assert parts.scheme == "https" and parts.netloc.endswith(".lau.edu.lb")
    used = {p for _, _, pages in SUBJECTS for p in pages} | set(SCHOOLS)
    assert used <= set(PAGES)


@pytest.mark.parametrize("question,page", [
    ("how much is the tuition for computer engineering?", "tuition"),
    ("What is the price per credit?", "tuition"),
    ("Is there a dorm in Byblos and what are its fees?", "housing"),
    ("When do final exams start?", "calendar"),
    ("When can I register for spring?", "registration"),
    ("How do I get my transcript?", "forms"),
    ("Can I transfer credits from another university?", "transfer"),
    ("Is there parking on campus?", "catalog"),
    ("", "catalog"),
])
def test_the_page_fits_the_question(question, page):
    assert titles(question)[0] == PAGES[page][1]


@pytest.mark.parametrize("question,page,rules", [
    (SARA, "business", ["B.1", "M.1"]),
    ("Can I switch from engineering to marketing?" " It is a new major", "business", ["B.1", "M.1"]),
    ("I study business. What do I need to move into an engineering major?", "engineering", ["M.2", "M.3", "M.4"]),
    ("I want to change my major to psychology", "programs", ["B.1", "M.1"]),
    ("i want to transfer major what is required for me", "programs", ["B.1", "M.1"]),
])
def test_a_change_of_major_gets_the_general_rules_and_the_right_school(question, page, rules):
    found = help_for(question)
    assert found["links"][0]["url"] == PAGES[page][1] and found["rules"] == rules
    known = {c["metadata"]["rule_id"]: c["metadata"]["topic"] for c in json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))}
    assert all(known[r] == "change_of_major" for r in rules)


def test_the_page_gets_help_only_when_there_is_no_answer(retriever):
    from conftest import GOOD, verified
    web = client(retriever, REFUSAL, ANSWER, verifier=[verified(GOOD, verdict="correct")])
    reply = web.post("/ask", json={"question": SARA}).json()
    assert reply["status"] == "refused" and [r["rule_id"] for r in reply["help"]["rules"]] == ["B.1", "M.1"]
    assert "any time" in reply["help"]["rules"][0]["text"] and "business" in reply["help"]["links"][0]["url"]
    assert web.post("/ask", json={"question": "Does a WF count?"}).json()["help"] is None


def test_the_words_of_the_student_are_never_repeated(retriever):
    reply = client(retriever, REFUSAL).post("/ask", json={"question": "<script>x</script> tuition 202401234"}).text
    assert "script" not in reply and "202401234" not in reply
