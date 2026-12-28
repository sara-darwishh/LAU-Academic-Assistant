"""Find the rules closest in meaning to a question. The only search code in the project."""
import json

import numpy as np

from . import config

REBUILD = "Run: python -m lau_assistant.build_index"


class RetrievalError(RuntimeError):
    """Search itself failed: missing files, or a problem with the embedding model."""


class Retriever:
    def __init__(self, encode=None, chunks=None):
        """encode(text) -> normalized vector. Tests pass a fake one; normally the
        real model loads the first time it is needed."""
        self.chunks = chunks if chunks is not None else load_index()
        if not self.chunks:
            raise RetrievalError(f"There are no rules to search. {REBUILD}")
        self.matrix = np.array([c["embedding"] for c in self.chunks], dtype=float)
        self._encode = encode

    def only(self, topics):
        """The same search, limited to some topics. It never loads the model twice."""
        chosen = [c for c in self.chunks if c.get("metadata", {}).get("topic") in topics]
        if not chosen:
            raise RetrievalError(f"There are no rules about {', '.join(sorted(topics))}. {REBUILD}")
        return Retriever(encode=self.encode, chunks=chosen)

    def encode(self, text):
        if self._encode is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(config.EMBEDDING_MODEL)
            self._encode = lambda t: model.encode(t, normalize_embeddings=True)
        return self._encode(text)

    def retrieve(self, question, k=config.TOP_K):
        """Return the k best (similarity, chunk) pairs, best first."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        if k < 1:
            raise ValueError("k must be at least 1.")
        try:
            # Vectors have length 1, so the dot product is the cosine similarity.
            scores = self.matrix @ np.asarray(self.encode(question), dtype=float)
        except Exception as error:  # download failed, wrong vector size, missing library...
            raise RetrievalError(f"{type(error).__name__}: {error}") from error
        if not np.all(np.isfinite(scores)):
            raise RetrievalError("the embedding model returned invalid numbers")
        order = np.argsort(-scores, kind="stable")[:k]
        return [(float(scores[i]), self.chunks[i]) for i in order]


def load_index():
    """Load the saved vectors, refusing any that do not fit the rules or the model."""
    try:
        index, chunks, info = (json.loads(path.read_text(encoding="utf-8")) for path in
                               (config.EMBEDDINGS_PATH, config.CHUNKS_PATH, config.INDEX_INFO_PATH))
    except (OSError, ValueError) as error:
        raise RetrievalError(f"Cannot read the saved rules ({type(error).__name__}). {REBUILD}") from error
    without_vectors = [{k: v for k, v in c.items() if k != "embedding"} for c in index]
    if without_vectors != chunks:
        raise RetrievalError(f"embeddings.json is out of date. {REBUILD}")
    # Two models can both give 384 numbers that mean completely different things.
    if info.get("embedding_model") != config.EMBEDDING_MODEL:
        raise RetrievalError(f"The vectors were made with another embedding model. {REBUILD}")
    return index
