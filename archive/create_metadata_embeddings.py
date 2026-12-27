
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


# 1. Locate project files
folder = Path(__file__).parent
chunks_path = folder / "chunks.json"
output_path = folder / "metadata_embeddings.json"


# 2. Load chunks
with chunks_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


# 3. Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# 4. Combine chunk text with selected metadata
texts = []

for chunk in chunks:
    metadata = chunk["metadata"]

    enhanced_text = (
        f"Rule: {metadata['rule_id']}\n"
        f"Title: {metadata['rule_title']}\n"
        f"Section: {metadata['section']}\n"
        f"Subsection: {metadata['subsection']}\n"
        f"Content:\n{chunk['text']}"
    )

    texts.append(enhanced_text)


# 5. Generate embeddings
print("Creating metadata-enhanced embeddings...")

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)


# 6. Save embeddings with original chunk information
results = []

for chunk, embedding, enhanced_text in zip(
    chunks, embeddings, texts
):
    results.append({
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "metadata": chunk["metadata"],
        "embedding_text": enhanced_text,
        "embedding": embedding.tolist()
    })


# 7. Save experimental embeddings
with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)


print("\n===== METADATA EMBEDDINGS CREATED =====")
print(f"Total embeddings: {len(results)}")
print(f"Embedding dimensions: {len(results[0]['embedding'])}")
print(f"Saved to: {output_path.name}")
