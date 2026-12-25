
import json
from pathlib import Path


# 1. Locate the project folder
folder = Path(__file__).parent

rule_path = folder / "rule.txt"
output_path = folder / "chunks.json"


# 2. Check that rule.txt exists
if not rule_path.exists():
    raise SystemExit("Error: rule.txt was not found.")


# 3. Read the document
text = rule_path.read_text(encoding="utf-8")

lines = text.splitlines()


# 4. Document metadata
document_title = ""
section = ""
subsection = ""
source_url = ""

chunks = []


# 5. Extract useful information and create chunks
for line in lines:

    line = line.strip()

    # Ignore empty lines
    if not line:
        continue

    # Extract document title
    if line.startswith("LAU Academic Catalog"):
        document_title = line
        continue

    # Extract section
    if line.startswith("Section:"):
        section = line.replace("Section:", "").strip()
        continue

    # Extract subsection
    if line.startswith("Subsection:"):
        subsection = line.replace("Subsection:", "").strip()
        continue

    # Extract official source URL
    if line.startswith("https://"):
        source_url = line
        continue

    # Ignore the source label
    if line == "Official source:":
        continue

    # Every remaining paragraph becomes a chunk
    chunk = {
        "chunk_id": f"chunk_{len(chunks) + 1}",
        "text": line,
        "metadata": {
            "document": document_title,
            "section": section,
            "subsection": subsection,
            "source_url": source_url
        }
    }

    chunks.append(chunk)

for chunk in chunks:
    chunk["metadata"]["source_url"] = source_url
# 6. Save chunks as JSON
with output_path.open("w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)


# 7. Display results
print("===== CHUNKING COMPLETED =====")
print(f"Total chunks created: {len(chunks)}")

for chunk in chunks:
    print(f"\n{chunk['chunk_id']}")
    print(f"Section: {chunk['metadata']['section']}")
    print(f"Subsection: {chunk['metadata']['subsection']}")
    print(f"Text: {chunk['text']}")

print(f"\nSaved to: {output_path.name}")
