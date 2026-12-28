"""All settings in one place. Secrets come from .env or the terminal, never from code."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # values already set in the terminal win

SOURCES_DIR = ROOT / "data" / "sources"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.json"
INDEX_INFO_PATH = ROOT / "data" / "index_info.json"
LOG_PATH = ROOT / "logs" / "requests.jsonl"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5          # rules shown to the model. Chosen on the development sets, see README section 5
TOP_K_REPEATS = 2  # the original setting, when only the five repetition rules are searched
# The topics a source file can have. REPEATS is the original version of the project: the
# old datasets are always tested against that topic alone, so old and new scores compare.
REPEATS = "course_repetition"
TOPICS = {REPEATS, "change_of_major", "transfer_credits", "courses_elsewhere", "scholarships",
          "financial_aid", "external_scholarships", "deadlines"}
TIME_SENSITIVE = {"scholarships", "financial_aid", "external_scholarships", "deadlines"}
VERIFY_AGAIN_AFTER_DAYS = 180
MAX_QUESTION_CHARS = 500


def _number(name, default=None):
    value = os.getenv(name, "").strip()
    try:
        return float(value) if value else default
    except ValueError:
        raise SystemExit(f"{name} in .env must be a number, not '{value}'.")


LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
VERIFIER_MODEL = os.getenv("VERIFIER_MODEL", "").strip() or LLM_MODEL
LLM_RPM = _number("LLM_RPM", 12)
PRICE_INPUT_PER_M = _number("PRICE_INPUT_PER_M")
PRICE_OUTPUT_PER_M = _number("PRICE_OUTPUT_PER_M")
# Off by default: the filter in privacy.py cannot recognise names.
LOG_QUESTIONS = os.getenv("LOG_QUESTIONS", "").strip().lower() in {"1", "true", "yes"}


def has_llm_settings():
    return bool(LLM_BASE_URL and LLM_MODEL and LLM_API_KEY
                and LLM_API_KEY != "paste-your-key-here")
