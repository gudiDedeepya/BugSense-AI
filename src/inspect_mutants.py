
import json
from pathlib import Path
from collections import Counter

files = list(Path("data/mutants").rglob("meta.jsonl"))

counts = Counter()
total = 0

for file in files:
    with file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                counts[record["category"]] += 1
                total += 1

print("Metadata files:", len(files))
print("Total mutants:", total)
print("\nCategories:")

for category, count in sorted(counts.items()):
    print(category, count)
