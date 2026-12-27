import pytest

from lau_assistant.gpa import GRADE_POINTS, Repeat


def test_hand_calculation():
    """2.4 x 45 = 108 points. A D (1) in 3 credits becomes a B (3): +6 points. 114 / 45 = 2.533."""
    assert Repeat(2.4, 45, 3, "D").new_gpa("B") == pytest.approx(114 / 45)


def test_a_repeat_can_lower_the_gpa():
    assert Repeat(2.6, 75, 3, "C").new_gpa("D") < 2.6


def test_same_grade_changes_nothing():
    assert Repeat(2.4, 45, 3, "D").new_gpa("d") == pytest.approx(2.4)


def test_outcomes_cover_every_grade_from_best_to_worst():
    outcomes = Repeat(2.4, 45, 3, "D").outcomes()
    assert [o["grade"] for o in outcomes] == list(GRADE_POINTS)
    assert [o["gpa"] for o in outcomes] == sorted((o["gpa"] for o in outcomes), reverse=True)


def test_grade_needed():
    repeat = Repeat(2.4, 45, 3, "D")
    assert repeat.grade_needed(2.5) == "B-"
    assert repeat.grade_needed(2.7) is None
    assert repeat.grade_needed(0) == "F"


@pytest.mark.parametrize("grade,allowed", [("B-", True), ("C+", True), ("F", True), ("B", False), ("A", False)])
def test_rule_on_grades_above_b_minus(grade, allowed):
    assert Repeat(3.0, 60, 3, grade).allowed is allowed


@pytest.mark.parametrize("values", [
    (4.5, 45, 3, "D"), (-1, 45, 3, "D"), (2.4, 2, 3, "D"), (2.4, 45, 0, "D"), (2.4, 45, 3, "WF"),
    (2.4, 45, 3, "E"), ("2.4", 45, 3, "D"), (True, 45, 3, "D"), (2.4, 45, 3, None), (float("nan"), 45, 3, "D"),
    (4.0, 6, 3, "F"),   # impossible: an F and a 4.0 cannot both be true
    (0.1, 6, 3, "B-"),  # impossible in the other direction
])
def test_impossible_input_is_refused(values):
    with pytest.raises(ValueError):
        Repeat(*values)
