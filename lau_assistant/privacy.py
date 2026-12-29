"""Hide some personal details before a question is sent or saved.

This is a safety net, not anonymity. It catches emails and long numbers (student IDs,
phone numbers). It does NOT recognise names, addresses or a personal story, so the
apps also ask students not to type them.
"""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LONG_NUMBER = re.compile(r"(?<![\w])\+?\d(?:[\s().-]?\d){6,}(?!\w)")
YEAR_RANGE = re.compile(r"(?:19|20)\d\d\s?-\s?(?:19|20)\d\d")  # "2026-2027" is not personal
SECRET = re.compile(r"\b(?:AIza|sk-|AQ\.)[\w.-]{10,}|(?i:bearer)\s+[\w.-]{8,}")


def hide_number(match):
    return match.group() if YEAR_RANGE.fullmatch(match.group()) else "[number removed]"


def hide_secrets(text, *known_secrets):
    """Remove API keys: the ones we know, and anything that looks like one."""
    for secret in known_secrets:
        if secret:
            text = text.replace(secret, "[secret removed]")
    return SECRET.sub("[secret removed]", text)


def redact(text):
    """Check the length of the text first: the time grows with its square."""
    return LONG_NUMBER.sub(hide_number, EMAIL.sub("[email removed]", hide_secrets(text)))
