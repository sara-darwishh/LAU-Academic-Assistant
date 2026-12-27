"""Turn data/sources/*.txt into chunks.json, embeddings.json and index_info.json.

Run after changing any source file:   python -m lau_assistant.build_index

Each source file needs these header lines, then "Rule I.1 – Title" headings:
    Section: ...
    Subsection: ...
    Academic Year: 2026–2027
    Official source:
    https://...
"""
import json
import re

from . import config

RULE_HEADING = re.compile(r"^Rule\s+([A-Z]+(?:\.\d+)+)\s*[–—-]\s*(.+)$", re.MULTILINE)


def header(content, name, file_name):
    match = re.search(rf"^{name}:\s*(\S.*)$", content, re.MULTILINE)
    if not match:
        raise ValueError(f"{file_name}: missing '{name}:' line")
    return match.group(1).strip()


def split_rules(content, file_name="source"):
    """One chunk per numbered rule, so a rule is never cut in half."""
    metadata = {
        "document": "LAU Academic Catalog",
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


def save(path, data):
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def main():
    from sentence_transformers import SentenceTransformer

    chunks = build_chunks()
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
