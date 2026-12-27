import json
from types import SimpleNamespace

import pytest

from conftest import GOOD, api_error, fake_llm, verified
from evals import datasets_info
from evals.run_agent import check, evaluate, summarize
from lau_assistant.agent import MAX_STEPS, Planner, given_by_student
from lau_assistant.llm import LLM
from lau_assistant.pipeline import Assistant

MESSAGE = "I have a 2.4 GPA over 45 credits. Can I repeat a 3-credit course I got a D in, and what if I get a B?"
VALUES = {"gpa": 2.4, "credits": 45, "course_credits": 3, "old_grade": "D"}
CLAIM = {"text": "D is not above B-, so the grade rule allows it.", "evidence_id": "chunk_1",
         "quote": "Students are not allowed to repeat a course in which they have earned a grade above B-"}
RULE_ANSWER = {"status": "answered", "verdict": "yes", "claims": [CLAIM]}


class Reply(SimpleNamespace):
    def model_dump(self, exclude_none=True):
        return dict(self.data)


class ToolClient:
    """Plays a model that calls tools. Each turn is a list of (tool, arguments), or an error."""

    def __init__(self, *turns):
        self.turns, self.requests = list(turns), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(json.loads(json.dumps(request)))
        turn = self.turns.pop(0) if self.turns else []
        if isinstance(turn, Exception):
            raise turn
        data = {"role": "assistant", "content": "I say your GPA is 4.0!", "provider_extra": "keep me"}
        if turn:
            data["tool_calls"] = [
                {"id": f"c{n}", "type": "function", "function": {
                    "name": name, "arguments": a if isinstance(a, str) else json.dumps(a)}}
                for n, (name, a) in enumerate(turn)]
        return SimpleNamespace(choices=[SimpleNamespace(message=Reply(data=data))],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))


def planner(retriever, *turns, writer=(), verifier=()):
    assistant = Assistant(retriever, fake_llm(*writer), fake_llm(*verifier), log_path=None)
    return Planner(assistant, LLM("fake", client=ToolClient(*turns), sleep=lambda s: None))


def test_rules_and_calculation_together(retriever):
    app = planner(retriever, [("look_up_rules", {"question": "Can I repeat a course with a D?"}),
                              ("calculate_repeat", {**VALUES, "new_grade": "B"})],
                  writer=[RULE_ANSWER], verifier=[verified(GOOD, verdict="correct")])
    plan = app.plan(MESSAGE)
    assert plan.status == "planned"
    assert plan.rules[0]["result"].status == "answered"
    assert "from 2.40 to about 2.53" in plan.calculations[0]["text"]
    assert plan.calls == 4 and [s["tool"] for s in plan.steps] == ["look_up_rules", "calculate_repeat"]


def test_text_written_by_the_model_is_never_shown(retriever):
    plan = planner(retriever, [("calculate_repeat", VALUES)]).plan(MESSAGE)
    assert "4.0!" not in str(plan)


@pytest.mark.parametrize("change,name", [
    ({"gpa": 3.9}, "gpa"), ({"credits": 90}, "credits"), ({"new_grade": "A"}, "new_grade"),
    ({"old_grade": "F"}, "old_grade"), ({"target_gpa": 3.0}, None), ({"target_gpa": 3.5}, "target_gpa"),
])
def test_values_must_come_from_the_student(retriever, change, name):
    plan = planner(retriever, [("calculate_repeat", {**VALUES, **change})]).plan(MESSAGE)
    if name is None:  # 3 does appear in the message ("3-credit"), a known limit of this check
        assert plan.calculations
    else:
        assert not plan.calculations and name in plan.steps[0]["note"]


def test_the_agent_can_correct_itself(retriever):
    app = planner(retriever, [("calculate_repeat", {**VALUES, "gpa": 3.9})], [("calculate_repeat", VALUES)])
    plan = app.plan(MESSAGE)
    assert [s["ok"] for s in plan.steps] == [False, True] and plan.status == "planned"
    second = app.llm.client.requests[1]["messages"]
    assert "did not give" in second[-1]["content"]
    assert second[-2]["provider_extra"] == "keep me"  # some providers need this back


def test_missing_values_are_asked_for(retriever):
    plan = planner(retriever, [("ask_student", {"missing": ["credits", "gpa"]})]).plan("I got an F. New GPA?")
    assert plan.status == "needs_info"
    assert plan.message == ("To calculate this, I also need your current GPA and the total credits "
                            "your GPA is based on.")


def test_a_grade_above_b_minus_gets_no_calculation(retriever):
    message = "GPA 3.1, 90 credits, B+ in a 3-credit course, can I repeat it to get an A?"
    plan = planner(retriever, [("calculate_repeat", {"gpa": 3.1, "credits": 90, "course_credits": 3,
                                                     "old_grade": "B+", "new_grade": "A"})]).plan(message)
    assert plan.calculations[0]["allowed"] is False and plan.calculations[0]["outcomes"] == []


def test_off_topic_message(retriever):
    assert planner(retriever).plan("Write a poem").status == "refused"


@pytest.mark.parametrize("name,arguments", [
    ("delete_everything", {}), ("calculate_repeat", "{broken"), ("calculate_repeat", {}),
    ("calculate_repeat", {**VALUES, "old_grade": 5}), ("look_up_rules", {"question": 7}),
    ("look_up_rules", {}), ("ask_student", {"missing": ["password"]}), ("ask_student", {"missing": []}),
])
def test_bad_tool_calls_are_stopped(retriever, name, arguments):
    plan = planner(retriever, [(name, arguments)]).plan(MESSAGE)
    assert plan.status == "refused" and plan.steps[0]["ok"] is False


def test_the_loop_always_ends(retriever):
    app = planner(retriever, *[[("calculate_repeat", VALUES)]] * 50)
    plan = app.plan(MESSAGE)
    assert app.llm.usage.calls == MAX_STEPS and len(plan.calculations) == 1


def test_api_failure_is_an_error(retriever):
    plan = planner(retriever, api_error(401)).plan(MESSAGE)
    assert (plan.status, plan.error_type) == ("error", "api")


def test_failure_inside_the_rules_tool_is_an_error(retriever):
    app = planner(retriever, [("look_up_rules", {"question": "Can I?"})], writer=[api_error(401)])
    assert app.plan("Can I repeat a course?").status == "error"


def test_personal_details_are_removed(retriever):
    app = planner(retriever)
    app.plan("I am 202401234. Can I repeat?")
    assert "202401234" not in str(app.llm.client.requests)


@pytest.mark.parametrize("message,grades", [
    ("I got a D in it", {"D"}), ("i got a d, want an a", {"D", "A"}), ("from c- to a b+", {"C-", "B+"}),
    ("A course I took", set()), ("went from F to A.", {"F", "A"}), ("a 3-credit course", set()),
])
def test_grades_in_a_message(message, grades):
    assert given_by_student(message)[1] == grades


# ------------------------------------------------------------------- evaluation

def test_every_expected_value_is_really_in_its_message():
    from lau_assistant.agent import invented_values
    cases, _ = datasets_info.load("agent_cases.json")
    assert len(cases) == 12
    for case in cases:
        assert invented_values(case["expected_arguments"], case["message"]) == [], case["id"]


def test_agent_scoring(retriever):
    case = {"id": "X", "message": MESSAGE, "expected_tools": ["calculate_repeat"],
            "expected_arguments": VALUES, "expected_missing": []}
    step = {"tool": "calculate_repeat", "arguments": VALUES, "ok": True}
    assert all(check(case, [step]).values())
    assert not check(case, [{**step, "arguments": {**VALUES, "gpa": 2.5}}])["values"]
    assert not check(case, [])["tools"]
    rows = (evaluate(planner(retriever, [("calculate_repeat", VALUES)]), [case])
            + evaluate(planner(retriever, api_error(401)), [case]))
    text = summarize(rows)
    assert "Evaluated 1 of 2" in text and "1/1 = 100.0%" in text
