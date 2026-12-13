
import pandas as pd
from pathlib import Path

generated_path = Path("data/dataset.csv")
external_path = Path("data/external/prg_bench/training_data.csv")
output_path = Path("data/combined_dataset.csv")

# Read both datasets
generated = pd.read_csv(generated_path)
external = pd.read_csv(external_path)

# Normalize category names
generated["category"] = generated["category"].replace({
    "incorrect_operator": "wrong_operator"
})

# Prepare generated dataset
generated["source"] = "generated"
generated["defect_explanation"] = ""

# Prepare external dataset
external["category"] = external["category"].replace({
    "incorrect_operator": "wrong_operator"
})

external["operator"] = ""
external["line"] = pd.NA
external["parent"] = ""
external["split"] = "train"
external["source"] = "prg_bench"

# Give IDs unique prefixes
generated["id"] = "gen_" + generated["id"].astype(str)
external["id"] = "prg_" + external["id"].astype(str)

# Keep common columns
columns = [
    "id",
    "problem_id",
    "parent",
    "category",
    "operator",
    "line",
    "failure_rate",
    "code",
    "split",
    "source",
    "defect_explanation",
]

generated = generated[columns]
external = external[columns]

# Combine
combined = pd.concat(
    [generated, external],
    ignore_index=True
)

# Basic checks
assert len(generated) == 142
assert len(external) == 75
assert len(combined) == 217
assert combined["id"].is_unique
assert combined["category"].notna().all()
assert combined["code"].notna().all()

# Save
combined.to_csv(output_path, index=False)

print("Combined dataset created!")
print("Total examples:", len(combined))
print("\nSources:")
print(combined["source"].value_counts())

print("\nCategories:")
print(combined["category"].value_counts())

print("\nSplits:")
print(combined["split"].value_counts())

print("\nSaved to:", output_path)
