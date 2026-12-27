
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 1. Locate our project files
folder = Path(__file__).parent
chunks_path = folder / "chunks.json"
output_path = folder / "embeddings.json"

# 2. Load the chunks
with chunks_path.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

# 3. Load the embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 4. Extract the text from each chunk
texts = [chunk["text"] for chunk in chunks]

# 5. Convert the texts into embeddings
print("Creating embeddings...")
embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

# 6. Combine each embedding with its original chunk
results = []

for chunk, embedding in zip(chunks, embeddings):
    results.append({
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "metadata": chunk["metadata"],
        "embedding": embedding.tolist()
    })

# 7. Save the embeddings
with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("\n===== EMBEDDINGS CREATED =====")
print(f"Total embeddings: {len(results)}")
print(f"Embedding dimensions: {len(results[0]['embedding'])}")
print(f"Saved to: {output_path.name}")
