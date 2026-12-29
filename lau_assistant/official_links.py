"""When the assistant has no answer, show the student where LAU answers it.

This is plain code. No model chooses a link or writes a word here, so it cannot invent one.
A link is not an answer: nothing on these pages was read or checked for the student's question.
"""
import re

CHECKED = "2026-12-29"  # the pages were opened, or found as links on LAU's own live pages
SITE = "https://www.lau.edu.lb"
CATALOG = "https://catalog.lau.edu.lb/2026-2027/"
FORMS = "https://registrar.lau.edu.lb/services-procedures/registration/forms-petitions/"

PAGES = {
    "tuition": ("Tuition and fees", f"{SITE}/fees/", "Tuition for every program, plus other fees."),
    "housing": ("Housing fees", f"{SITE}/fees/2026-2027/housing.php", "Prices of the residence halls, 2026-2027."),
    "calendar": ("Academic calendar", f"{SITE}/calendar/", "Start and end of classes, exams, holidays and deadlines."),
    "registration": ("Registration and advising", f"{SITE}/calendar/registration-advising.php", "When each class can register."),
    "admissions": ("Admissions", f"{SITE}/apply/", "How to apply to LAU."),
    "aid": ("Financial aid and scholarships", f"{SITE}/apply/financial-aid/", "Aid, scholarships and how to apply."),
    "forms": ("Registrar: forms and petitions", FORMS, "The Change of Major form and other requests."),
    "transfer": ("Registrar: transfer of credits", "https://registrar.lau.edu.lb/services-procedures/transfer-credits/",
                 "How to transfer courses from another university."),
    "engineering": ("School of Engineering: changing your major",
                    "https://soe.lau.edu.lb/students/undergraduate/changing-major.php", "The requirements for engineering majors."),
    "business": ("School of Business: BS in Business", "https://sb.lau.edu.lb/academics/programs/bs-business/",
                 "The program, its admissions section and a contact link."),
    "programs": ("Schools and programs", f"{SITE}/academics/", "Find the school of the major you want, and contact it."),
    "catalog": ("LAU Academic Catalog 2026-2027", CATALOG, "Programs, rules and procedures in full."),
    "index": ("LAU A-Z index", f"{SITE}/a-z/", "Every office and service at LAU."),
}

# The first match wins, so the more exact subjects come first.
SUBJECTS = [
    ("housing", r"\b(?:dorms?|dormitor\w+|housing|residence halls?|accommodation)\b", ["housing"]),
    ("tuition and fees", r"\b(?:tuition|fees?|installments?|cost|costs|price|prices|per credit|refunds?)\b", ["tuition"]),
    ("scholarships and financial aid", r"\b(?:scholarships?|financial aid|grants?|loans?)\b", ["aid"]),
    ("credits from another university", r"\b(?:transfer(?:ring)? (?:my |a |the )?(?:credits?|courses?)|another university|other university)\b", ["transfer"]),
    ("dates", r"\b(?:calendar|holidays?|final exams?|exam dates?|semester (?:start|end)s?|classes (?:start|begin|end))\b", ["calendar"]),
    ("registration", r"\b(?:regist(?:er|ration)|add or drop|drop and add|advising|waitlist)\b", ["registration", "calendar"]),
    ("records and forms", r"\b(?:transcripts?|diplomas?|graduat\w+|petitions?|withdraw\w*)\b", ["forms", "catalog"]),
    ("admission", r"\b(?:admissions?|apply(?:ing)? to lau|get into lau|entrance)\b", ["admissions"]),
]

SCHOOLS = {
    "business": ("the School of Business", r"business|accounting|finance|banking|marketing|economics|management|hospitality"),
    "engineering": ("the School of Engineering", r"engineer\w*|mechatronics"),
}
MAJOR = re.compile(r"\b(?:majors?|departments?|programs?)\b|\b(?:to|into) (?:the )?(?:school of )?"
                   r"(?:business|engineering|accounting|marketing|architecture|nursing|pharmacy|biology|psychology|computer science)\b")
MOVE = re.compile(r"\b(?:chang\w+|switch\w*|transfer\w*|mov(?:e|ing)|shift\w*)\b")
CREDITS = re.compile(r"\b(?:credits?|courses?|universit(?:y|ies))\b")


def destination(question):
    """The school that the student wants to move TO. "I am in engineering, to business" is business."""
    for start in re.finditer(r"\b(?:to|into)\b", question):
        after = re.split(r"[.?!,;]|\bfrom\b", question[start.end():])[0][:60]
        for school, (_, words) in SCHOOLS.items():
            if re.search(rf"\b(?:{words})\b", after):
                return school
    return None


def changes_major(question):
    return bool(MOVE.search(question) and MAJOR.search(question) and not CREDITS.search(question))


def help_for(question):
    """What to show with "I don't have this": a sentence, general rules that we do have, and official pages."""
    text = " ".join((question or "").lower().split())
    if changes_major(text):
        school = destination(text)
        name = SCHOOLS[school][0] if school else "each school"
        if school == "engineering":
            return result("The School of Engineering's rules are below. Its official page has the details.",
                          ["engineering", "forms"], ["M.2", "M.3", "M.4"])
        return result(f"I don't have {name}'s own requirements, so I can't tell you exactly what you need. "
                      "These general LAU rules apply to a change of major. The school decides the rest.",
                      [school or "programs", "forms"], ["B.1", "M.1"])
    for subject, words, pages in SUBJECTS:
        if re.search(words, text):
            return result(f"I can't answer this one, but LAU has an official page about {subject}.", pages)
    return result("I can't answer this one. These official pages are a good place to look.", ["catalog", "index"])


def result(message, pages, rules=()):
    return {"message": message, "rules": list(rules),
            "links": [dict(zip(("title", "url", "about"), PAGES[p])) for p in pages]}
