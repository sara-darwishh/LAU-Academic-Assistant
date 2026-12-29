"""Turn data/sources/*.txt into chunks.json, embeddings.json and index_info.json.

Run after changing any source file:   python -m lau_assistant.build_index
Only look for mistakes, change nothing: python -m lau_assistant.build_index --check

Each source file needs these header lines, then "Rule I.1 – Title" headings:
    Section: ...
    Subsection: ...
    Academic Year: 2026–2027
    Official source:
    https://...
and can have these:
    Document: LAU Registrar's Office website     (default: LAU Academic Catalog)
    Topic: scholarships                          (one of config.TOPICS)
    Last verified: 2026-12-28                    (the day the text was last read against the page)
    Wording: condensed                           (default: official)
"""
import argparse
import json
import re
from datetime import date
from urllib.parse import urlparse

from . import config

RULE_HEADING = re.compile(r"^Rule\s+([A-Z]+(?:\.\d+)+)\s*[–—-]\s*(.+)$", re.MULTILINE)


def header(content, name, file_name):
    match = re.search(rf"^{name}:\s*(\S.*)$", content, re.MULTILINE)
    if not match:
        raise ValueError(f"{file_name}: missing '{name}:' line")
    return match.group(1).strip()


def optional_header(content, name, default, file_name):
    return header(content, name, file_name) if re.search(rf"^{name}:", content, re.MULTILINE) else default


def split_rules(content, file_name="source"):
    """One chunk per numbered rule, so a rule is never cut in half."""
    metadata = {
        "document": optional_header(content, "Document", "LAU Academic Catalog", file_name),
        "topic": optional_header(content, "Topic", "general", file_name),
        "wording": optional_header(content, "Wording", "official", file_name),
        "last_verified": optional_header(content, "Last verified", "", file_name),
        "academic_year": header(content, "Academic Year", file_name).replace("–", "-"),
        "section": header(content, "Section", file_name),
        "subsection": header(content, "Subsection", file_name),
    }
    # \s* also crosses the line break between the label and the URL.
    source_url = header(content, "Official source", file_name)
    headings = list(RULE_HEADING.finditer(content))
    if not headings:
        raise ValueError(f"{file_name}: no 'Rule X.1 – Title' headings found")

    rules = []
    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
        text = re.split(r"\n(?:Academic Year|Official source):",
                        content[match.start():end])[0].strip()
        rules.append({"text": text, "metadata": {
            **metadata, "rule_id": match.group(1),
            "rule_title": match.group(2).strip(), "source_url": source_url}})
    return rules


def build_chunks(sources_dir=config.SOURCES_DIR):
    """Files are read in name order. Add new files with a HIGHER number (02_, 03_),
    so existing chunk IDs, which the evaluation datasets use, do not change."""
    rules = []
    for path in sorted(sources_dir.glob("*.txt")):
        rules += split_rules(path.read_text(encoding="utf-8"), path.name)
    if not rules:
        raise ValueError(f"No .txt files found in {sources_dir}")
    return [{"chunk_id": f"chunk_{n}", **rule} for n, rule in enumerate(rules, start=1)]


def find_mistakes(chunks):
    """Mistakes that would show a student the wrong source. An empty list means fine."""
    mistakes, seen = [], set()
    for chunk in chunks:
        meta = chunk["metadata"]
        rule = meta["rule_id"]
        if rule in seen:
            mistakes.append(f"Rule {rule}: this rule ID is used twice")
        seen.add(rule)
        url = urlparse(meta["source_url"])
        host = url.hostname or ""
        if url.scheme != "https" or not (host == "lau.edu.lb" or host.endswith(".lau.edu.lb")):
            mistakes.append(f"Rule {rule}: {meta['source_url']} is not an official LAU address")
        if meta["topic"] not in config.TOPICS:
            mistakes.append(f"Rule {rule}: unknown topic '{meta['topic']}'")
        if meta["wording"] not in {"official", "condensed"}:
            mistakes.append(f"Rule {rule}: Wording must be official or condensed")
        try:
            if date.fromisoformat(meta["last_verified"]) > date.today():
                mistakes.append(f"Rule {rule}: 'Last verified' is in the future")
        except ValueError:
            mistakes.append(f"Rule {rule}: 'Last verified' must look like 2026-12-28")
    return mistakes


def old_sources(chunks, today=None):
    """Pages nobody compared with the website for a long time. A reminder, not a mistake."""
    today = today or date.today()
    return sorted({c["metadata"]["source_url"] for c in chunks
                   if (today - date.fromisoformat(c["metadata"]["last_verified"])).days
                   > config.VERIFY_AGAIN_AFTER_DAYS})


def save(path, data):
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="look for mistakes, change nothing")
    args = parser.parse_args()
    chunks = build_chunks()
    mistakes = find_mistakes(chunks)
    if mistakes:
        raise SystemExit("Nothing was saved. Fix these first:\n  " + "\n  ".join(mistakes))
    for url in old_sources(chunks):
        print(f"REMINDER: compare our text with the page again: {url}")
    if args.check:
        saved = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
        print(f"{len(chunks)} rules, no mistakes. " + (
            "The saved index is up to date." if saved == chunks else
            "The saved index is OLD. Run: python -m lau_assistant.build_index"))
        return

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    for chunk in chunks:
        tokens = len(model.tokenizer(chunk["text"])["input_ids"])
        if tokens > model.max_seq_length:
            print(f"WARNING: {chunk['chunk_id']} has {tokens} tokens, but the model reads "
                  f"only {model.max_seq_length}. Split this rule.")
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    save(config.CHUNKS_PATH, chunks)
    save(config.EMBEDDINGS_PATH,
         [{**chunk, "embedding": v.tolist()} for chunk, v in zip(chunks, vectors)])
    save(config.INDEX_INFO_PATH, {"embedding_model": config.EMBEDDING_MODEL,
                                  "dimensions": len(vectors[0]), "chunks": len(chunks)})
    print(f"Saved {len(chunks)} chunks and embeddings.")


if __name__ == "__main__":
    main()
