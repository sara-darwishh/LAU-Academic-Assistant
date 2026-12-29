"""Web server.   Run: uvicorn api:app   then open http://127.0.0.1:8000

/ask       a question about the rules          uses the LLM
/plan      the repeat planner agent            uses the LLM
/simulate  GPA after a repeat, for each grade  plain arithmetic, needs no API key
/rules     every rule with its source          reads our own data, needs no API key
"""
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lau_assistant import config
from lau_assistant.agent import Planner, calculate
from lau_assistant.official_links import help_for
from lau_assistant.pipeline import Assistant, make_source
from lau_assistant.retrieval import RetrievalError, load_index


def warm_up():
    """Load the search model now, so that the first student does not wait for it. Nothing is sent to
    the LLM. If it fails, the page and the GPA simulator still work, and a question tries again."""
    start = time.perf_counter()
    print("Loading the search model. This can take a minute...", flush=True)
    try:
        load_assistant().retriever.encode("warm up")
    except Exception as error:  # no API key, no internet for the first download, a missing library...
        print(f"The assistant is not ready ({type(error).__name__}). The GPA simulator still works.", flush=True)
    else:
        print(f"Ready after {time.perf_counter() - start:.0f}s.", flush=True)


@asynccontextmanager
async def lifespan(app):
    warm_up()
    yield


app = FastAPI(title="LAU Academic Assistant (unofficial)", lifespan=lifespan)
one_at_a_time = Lock()  # the assistant counts tokens per question, so take turns


class Question(BaseModel):
    question: str


class Simulation(BaseModel):
    gpa: float
    credits: float
    course_credits: float
    old_grade: str


@lru_cache(maxsize=1)
def load_assistant():
    return Assistant()


def get_assistant():
    try:
        return load_assistant()
    except RuntimeError as error:  # no API key, or embeddings out of date
        print(f"Setup problem: {error}")
        raise HTTPException(status_code=503, detail="The assistant is not set up yet. The GPA "
                                                    "simulator below still works.")


@lru_cache(maxsize=1)
def all_rules():
    return [{**make_source(c), "text": c["text"]} for c in load_index()]


def get_planner(assistant=Depends(get_assistant)):
    return Planner(assistant)


def where_to_look(result, question, chunks):
    """No answer? Then give the official page, and the general rules that we do have."""
    if result.status not in {"refused", "blocked"}:
        return None
    found = help_for(question)
    by_rule = {c["metadata"]["rule_id"]: c for c in chunks}
    found["rules"] = [{**make_source(by_rule[r]), "text": by_rule[r]["text"]} for r in found["rules"] if r in by_rule]
    return found


def public_answer(result, chunks, question=""):
    """Only what a student may see. A rejected draft and technical errors stay out."""
    rules = {c["chunk_id"]: c["text"] for c in chunks}
    return {"help": where_to_look(result, question, chunks), "status": result.status, "answer": result.answer, "reason": result.reason,
            "corrected": result.status == "answered" and bool(result.correction),
            "note": result.note, "about": result.about,
            "verdict": result.verdict if result.status == "answered" else "",
            "failed_checks": sorted({p["check"] for p in result.problems}),
            "claims": result.claims if result.status == "answered" else [],
            "sources": [{**s, "text": rules[s["chunk_id"]]} for s in result.sources]}


def run(action, text):
    try:
        with one_at_a_time:
            return action(text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/rules")
def rules():
    try:
        return all_rules()
    except RetrievalError as error:
        print(f"Setup problem: {error}")
        raise HTTPException(status_code=503, detail="The rules could not be loaded.")


@app.post("/ask")
def ask(body: Question, assistant=Depends(get_assistant)):
    result = run(assistant.answer, body.question)
    return JSONResponse(public_answer(result, assistant.retriever.chunks, body.question),
                        status_code=503 if result.status == "error" else 200)


@app.post("/plan")
def plan(body: Question, planner=Depends(get_planner)):
    result = run(planner.plan, body.question)
    chunks = planner.assistant.retriever.chunks
    return JSONResponse({
        "status": result.status, "message": result.message, "calculations": result.calculations,
        "rules": [{"question": r["question"], **public_answer(r["result"], chunks, r["question"])} for r in result.rules],
        "steps": [{"tool": s["tool"], "ok": s["ok"], "seconds": s["seconds"]} for s in result.steps],
    }, status_code=503 if result.status == "error" else 200)


@app.post("/simulate")
def simulate(body: Simulation):
    try:
        return calculate({k: getattr(body, k) for k in ("gpa", "credits", "course_credits", "old_grade")})
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


# Last, so it does not hide the routes above. The page is built from web/src (see README).
app.mount("/", StaticFiles(directory=config.ROOT / "web" / "dist", html=True, check_dir=False))
