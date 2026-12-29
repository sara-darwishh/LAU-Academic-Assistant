"""Read -> clean -> check -> split -> save, for a folder or a .jsonl file.

Run:  python -m pipeline.run data/sources
      python -m pipeline.run documents.jsonl --db logs/documents.db --workers 4

A .jsonl file has one document per line: {"id": "...", "text": "..."}. A folder can hold .txt,
.md, .html and .jsonl files. The input is only read, never changed.

Only new and changed documents are processed. If a run is stopped, start it again: finished
batches are kept. A document with a problem is saved with the reason, not dropped silently.
"""
import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from html.parser import HTMLParser
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

from .store import Store

VERSION = 2          # change this when cleaning or splitting changes: everything is processed again
BATCH = 500          # documents in memory at the same time
CHUNK_CHARS = 1000
MIN_CHARS, MAX_CHARS = 50, 2_000_000
KINDS = {".txt", ".md", ".html", ".htm", ".jsonl"}


# ------------------------------------------------------------------------------ read

def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def read_jsonl(path, name):
    with path.open("rb") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            place = f"{name}:{number}"
            try:
                item = json.loads(line.decode("utf-8"))
                if isinstance(item["id"], str) and item["id"] and isinstance(item["text"], str):
                    yield item["id"], item["text"], None
                    continue
            except (ValueError, KeyError, TypeError):  # UnicodeDecodeError is a ValueError
                pass
            yield place, line.decode("utf-8", "replace"), "not a valid line: id and text are needed"


def read(input_path):
    """Yield (source, raw text, problem) one by one, so the size of the input does not matter."""
    root = Path(input_path)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in KINDS)
    for path in files:
        name = path.name if root.is_file() else path.relative_to(root).as_posix()
        if path.suffix.lower() == ".jsonl":
            yield from read_jsonl(path, name)
            continue
        data = path.read_bytes()
        try:
            yield name, data.decode("utf-8-sig"), None
        except UnicodeDecodeError:
            yield name, data.decode("utf-8", "replace"), "not UTF-8 text"


# --------------------------------------------------------------- clean, check, split

class Text(HTMLParser):
    """The words a reader sees. Menus, scripts and styles are left out."""
    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "template"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "ul", "ol"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skipping = [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping.append(tag)
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.skipping:
            del self.skipping[self.skipping.index(tag):]
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def clean(raw):
    # [^<>]: stop at the next "<". Otherwise a broken page with many open tags takes very long.
    if re.search(r"<(?:html|body|p|div|h[1-6]|br|li|table)\b[^<>]*>", raw, re.IGNORECASE):
        parser = Text()
        parser.feed(raw)
        parser.close()
        raw = "".join(parser.parts)
    text = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c == "\n" or c == "\t" or unicodedata.category(c)[0] != "C")
    paragraphs = (" ".join(p.split()) for p in re.split(r"\n\s*\n", text))
    return "\n\n".join(p for p in paragraphs if p)


def find_problem(text):
    if len(text) < MIN_CHARS:
        return f"too short: under {MIN_CHARS} characters"
    if len(text) > MAX_CHARS:
        return f"too long: over {MAX_CHARS} characters"
    if sum(c.isalpha() or c.isspace() for c in text) < 0.6 * len(text):
        return "not normal text: too few letters"
    return None


def split(text, size=CHUNK_CHARS):
    """Whole paragraphs together while they fit. Only a very long one is cut, at a space if possible."""
    chunks, current = [], ""
    for paragraph in text.split("\n\n"):
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 1, size + 1)
            cut = cut if cut > 0 else size
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:cut])
            paragraph = paragraph[cut:].lstrip(" ")
        if current and len(current) + 2 + len(paragraph) > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    return chunks + [current] if current else chunks


def process(document):
    """All the work for one document. It touches nothing else, so it can run in another process."""
    source, raw_hash, raw, problem = document
    text = "" if problem else clean(raw)
    problem = problem or find_problem(text)
    return (source, raw_hash, None, problem, []) if problem else (
        source, raw_hash, fingerprint(text), None, split(text))


# ------------------------------------------------------------------------------- run

def batches(items, size):
    items = iter(items)
    while True:
        batch = list(islice(items, size))
        if not batch:
            return
        yield batch


def run(input_path, db, workers=1, batch_size=BATCH):
    if not Path(input_path).exists():
        raise SystemExit(f"{input_path} does not exist.")
    started, counts = time.perf_counter(), Counter()
    store = Store(db, input_path)
    pool = Pool(workers) if workers > 1 else None
    try:
        for batch in batches(read(input_path), batch_size):
            known = store.known([source for source, _, _ in batch])
            unchanged, todo, seen = [], [], set()
            for source, raw, problem in batch:
                counts["read"] += 1
                raw_hash = fingerprint(f"{VERSION}\n{raw}")
                old_hash, old_run = known.get(source, (None, None))
                if source in seen or old_run == store.run:
                    counts["repeated_ids"] += 1
                    source, problem = f"{source} (read as number {counts['read']})", "the same id was used twice"
                    old_hash = store.known([source]).get(source, (None, None))[0]
                if old_hash == raw_hash:
                    unchanged.append(source)
                    seen.add(source)
                    continue
                seen.add(source)
                counts["changed" if old_hash else "new"] += 1
                todo.append((source, raw_hash, raw, problem))
            counts["unchanged"] += len(unchanged)
            store.save(unchanged, pool.map(process, todo, chunksize=25) if pool else [process(d) for d in todo])
        if not counts["read"]:
            raise SystemExit("No documents were found, so nothing was changed.")
        counts["removed"] = store.finish()
        seconds = time.perf_counter() - started
        return {**{k: counts[k] for k in ("read", "new", "changed", "unchanged", "removed", "repeated_ids")},
                "seconds": round(seconds, 2), "documents_per_second": round(counts["read"] / seconds),
                "workers": workers, "totals": store.totals(), "fingerprint": store.fingerprint()}
    finally:
        if pool:
            pool.terminate()
            pool.join()
        store.close()


def describe(report):
    t = report["totals"]
    lines = [f"Read {report['read']}: {report['new']} new, {report['changed']} changed, "
             f"{report['unchanged']} unchanged, {report['removed']} removed",
             f"Saved: {t['good']} good documents, {t['duplicates']} of them duplicates, {t['chunks']} chunks",
             f"With a problem: {sum(t['problems'].values())}"]
    lines += [f"  {count:>6}  {problem}" for problem, count in t["problems"].items()]
    return "\n".join(lines + [f"{report['seconds']} seconds, {report['documents_per_second']} documents per second"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--db", type=Path, default=Path("logs") / "documents.db", help="logs/ is not in Git")
    parser.add_argument("--workers", type=int, default=1, help="processes that clean and split")
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    print(describe(run(args.input, args.db, args.workers)))


if __name__ == "__main__":
    main()
