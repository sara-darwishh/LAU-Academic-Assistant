"""Where the pipeline keeps its results: one SQLite file, which Python can read by itself.

A text is saved once, under the fingerprint of its cleaned words. Documents only point to it.
So two documents with the same text share one copy, and if one of them changes or disappears,
the other still has its text.
"""
import hashlib
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS info (name TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    source TEXT PRIMARY KEY, raw_hash TEXT, text_hash TEXT, problem TEXT, last_run INTEGER);
CREATE INDEX IF NOT EXISTS by_text ON documents (text_hash);
CREATE TABLE IF NOT EXISTS chunks (
    text_hash TEXT, position INTEGER, text TEXT, PRIMARY KEY (text_hash, position)) WITHOUT ROWID;
"""


class Store:
    def __init__(self, path, input_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")  # a stopped run never leaves half a batch
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        # Documents that are missing from the input get deleted, so a database belongs to one input.
        belongs_to = self._info("input", str(Path(input_path).resolve()))
        if belongs_to != str(Path(input_path).resolve()):
            self.close()
            raise SystemExit(f"{path} belongs to another input: {belongs_to}. Choose another --db.")
        self.run = int(self._info("run", "0")) + 1
        with self.db:
            self.db.execute("UPDATE info SET value = ? WHERE name = 'run'", (str(self.run),))

    def _info(self, name, default):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO info VALUES (?, ?)", (name, default))
        return self.db.execute("SELECT value FROM info WHERE name = ?", (name,)).fetchone()[0]

    def known(self, sources):
        """{source: (raw_hash, last_run)} for the documents that are already saved."""
        marks = ",".join("?" * len(sources))
        rows = self.db.execute(f"SELECT source, raw_hash, last_run FROM documents WHERE source IN ({marks})", sources)
        return {source: (raw_hash, run) for source, raw_hash, run in rows}

    def save(self, unchanged, processed):
        """One batch, completely or not at all.

        processed: (source, raw_hash, text_hash, problem, chunks), where chunks is empty for a problem."""
        with self.db:
            self.db.executemany("UPDATE documents SET last_run = ? WHERE source = ?",
                                [(self.run, source) for source in unchanged])
            self.db.executemany("INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?)",
                                [(s, raw, text, problem, self.run) for s, raw, text, problem, _ in processed])
            self.db.executemany("INSERT OR IGNORE INTO chunks VALUES (?, ?, ?)",
                                [(text, n, chunk) for _, _, text, _, chunks in processed
                                 for n, chunk in enumerate(chunks)])

    def finish(self):
        """Only after the whole input was read: forget what is no longer there."""
        with self.db:
            removed = self.db.execute("DELETE FROM documents WHERE last_run <> ?", (self.run,)).rowcount
            self.db.execute("DELETE FROM chunks WHERE text_hash NOT IN "
                            "(SELECT text_hash FROM documents WHERE text_hash IS NOT NULL)")
        return removed

    def one(self, query, *values):
        return self.db.execute(query, values).fetchone()[0]

    def totals(self):
        good = self.one("SELECT COUNT(*) FROM documents WHERE problem IS NULL")
        texts = self.one("SELECT COUNT(DISTINCT text_hash) FROM documents")
        return {"documents": self.one("SELECT COUNT(*) FROM documents"), "good": good,
                "different_texts": texts, "duplicates": good - texts,
                "chunks": self.one("SELECT COUNT(*) FROM chunks"),
                "problems": dict(self.db.execute("SELECT problem, COUNT(*) FROM documents WHERE problem IS NOT NULL "
                                                 "GROUP BY problem ORDER BY COUNT(*) DESC, problem"))}

    def fingerprint(self):
        """The same for two databases with the same documents and chunks, however they were made."""
        digest = hashlib.sha256()
        for query in ("SELECT source, raw_hash, text_hash, problem FROM documents ORDER BY source",
                      "SELECT text_hash, position, text FROM chunks ORDER BY text_hash, position"):
            for row in self.db.execute(query):
                digest.update(json.dumps(row).encode())
        return digest.hexdigest()[:16]

    def close(self):
        self.db.close()
