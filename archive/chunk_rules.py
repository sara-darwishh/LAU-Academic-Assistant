
import json
import re
from pathlib import Path


# Locate project files
folder = Path(__file__).parent
input_path = folder / "rule.txt"
output_path = folder / "chunks.json"

# Official source
source_url = (
    "https://catalog.lau.edu.lb/2026-2027/"
    "undergraduate/academic-rules-procedures.php"
)


# Read the regulation
with input_path.open("r", encoding="utf-8") as file:
    content = file.read()


# Extract section information
section = "General Academic Rules"
subsection = "I. Repeating Courses"
academic_year = "2026-2027"


# Find each numbered rule heading
pattern = re.compile(
    r"^Rule\s+(I\.\d+)\s*[–—-]\s*(.+)$",
    re.MULTILINE
)

matches = list(pattern.finditer(content))

if not matches:
    raise ValueError(
        "No numbered rules found. Check the headings in rule.txt."
    )


# Create one chunk for each rule
chunks = []

for index, match in enumerate(matches):

    rule_id = match.group(1)
    rule_title = match.group(2).strip()

    start = match.start()

    if index + 1 < len(matches):
        end = matches[index + 1].start()
    else:
        end = len(content)

    rule_text = content[start:end].strip()

    # Remove the academic year and source information
    # if they appear after the final rule.
    rule_text = re.split(
        r"\nAcademic Year:|\nOfficial source:",
        rule_text
    )[0].strip()

    chunks.append({
        "chunk_id": f"chunk_{index + 1}",
        "text": rule_text,
        "metadata": {
            "document": "LAU Academic Catalog",
            "academic_year": academic_year,
            "section": section,
            "subsection": subsection,
            "rule_id": rule_id,
            "rule_title": rule_title,
            "source_url": source_url
        }
    })


# Save the chunks
with output_path.open("w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)


# Display results
print("\n===== CHUNKING COMPLETED =====")
print(f"Total chunks created: {len(chunks)}")

for chunk in chunks:
    print(f"\n{chunk['chunk_id']}")
    print(f"Rule: {chunk['metadata']['rule_id']}")
    print(f"Title: {chunk['metadata']['rule_title']}")
    print(f"Text: {chunk['text']}")

