"""GPA arithmetic for repeated courses. No LLM: the same numbers always give the same result.

Grade points: LAU catalog 2026-2027, Scholastic Standing.
Rule I.1: only the latest grade counts, and a course with a grade above B- cannot be repeated.
WF, WI, WP, I, P and NP have no grade points here, so they are not accepted.
"""
from dataclasses import dataclass

GRADE_POINTS = {"A": 4.0, "A-": 3.67, "B+": 3.33, "B": 3.0, "B-": 2.67, "C+": 2.33,
                "C": 2.0, "C-": 1.67, "D+": 1.33, "D": 1.0, "F": 0.0}
HIGHEST_REPEATABLE = "B-"


@dataclass
class Repeat:
    """gpa and credits describe the record NOW, with old_grade already counted in it."""
    gpa: float
    credits: float
    course_credits: float
    old_grade: str

    def __post_init__(self):
        for name in ("gpa", "credits", "course_credits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number.")
        self.old_grade = check_grade(self.old_grade)
        if not 0 <= self.gpa <= 4:
            raise ValueError("The GPA must be between 0 and 4.")
        if not 0 < self.course_credits <= 12:
            raise ValueError("The course must have between 1 and 12 credits.")
        if not self.course_credits <= self.credits <= 250:
            raise ValueError("Total credits must include this course, and be 250 or less.")
        # A GPA is rounded to two decimals, so allow a small difference.
        others = self.credits - self.course_credits
        rest = self.gpa * self.credits - GRADE_POINTS[self.old_grade] * self.course_credits
        slack = 0.005 * self.credits + 1e-9
        if rest < -slack or rest > 4 * others + slack:
            raise ValueError("These numbers do not fit together. Check the GPA, credits and old grade.")

    @property
    def allowed(self):
        return GRADE_POINTS[self.old_grade] <= GRADE_POINTS[HIGHEST_REPEATABLE]

    def new_gpa(self, new_grade):
        change = GRADE_POINTS[check_grade(new_grade)] - GRADE_POINTS[self.old_grade]
        return min(4.0, max(0.0, self.gpa + change * self.course_credits / self.credits))

    def outcomes(self):
        """The new GPA for every possible grade, best first. A repeat can also lower it."""
        return [{"grade": g, "gpa": round(self.new_gpa(g), 2),
                 "change": round(self.new_gpa(g) - self.gpa, 2)} for g in GRADE_POINTS]

    def grade_needed(self, target):
        """The lowest grade that reaches the target, or None if even an A does not."""
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not 0 <= target <= 4:
            raise ValueError("The target GPA must be between 0 and 4.")
        reaching = [g for g in GRADE_POINTS if round(self.new_gpa(g), 2) >= target]
        return reaching[-1] if reaching else None


def check_grade(grade):
    clean = grade.strip().upper().replace("−", "-").replace("–", "-") if isinstance(grade, str) else ""
    if clean not in GRADE_POINTS:
        raise ValueError(f"The grade must be one of {', '.join(GRADE_POINTS)}.")
    return clean
