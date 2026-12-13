
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

INPUT = Path("data/combined_dataset.csv")
OUTPUT = Path("data/combined_dataset_resplit.csv")

df = pd.read_csv(INPUT)

# Separate the two sources
generated = df[df["source"] == "generated"].copy()
external = df[df["source"] == "prg_bench"].copy()

# 1. Split generated examples by original problem.
# All mutants from one problem must stay together.
generated_split = {
    "array_max": "train",
    "count_greater": "train",
    "first_min_index": "train",
    "rotate_left": "train",
    "second_max": "val",
    "palindrome_check": "test",
    "sum_array": "test",
}

assert set(generated["problem_id"]) == set(generated_split)

generated["split"] = generated["problem_id"].map(generated_split)

# 2. Split PRG-Bench examples.
# Keep the only missing_reset example in training.
rare = external[external["category"] == "missing_reset"].copy()
remaining = external[external["category"] != "missing_reset"].copy()

assert len(rare) == 1
assert remaining["problem_id"].is_unique

# First: 12 examples for test, stratified by category.
external_train_val, external_test = train_test_split(
    remaining,
    test_size=12,
    random_state=42,
    stratify=remaining["category"]
)

# Next: 11 examples for validation.
external_train, external_val = train_test_split(
    external_train_val,
    test_size=11,
    random_state=42,
    stratify=external_train_val["category"]
)

# Assign splits
external_train = external_train.copy()
external_val = external_val.copy()
external_test = external_test.copy()

external_train["split"] = "train"
external_val["split"] = "val"
external_test["split"] = "test"
rare["split"] = "train"

# Combine everything
result = pd.concat(
    [
        generated,
        external_train,
        external_val,
        external_test,
        rare
    ],
    ignore_index=True
)

# 3. Safety checks
assert len(result) == 217
assert result["id"].is_unique
assert result["split"].notna().all()

# Verify generated problems do not cross splits
generated_check = result[result["source"] == "generated"]
assert generated_check.groupby("problem_id")["split"].nunique().max() == 1

# Verify external problems do not cross splits
external_check = result[result["source"] == "prg_bench"]
assert external_check.groupby("problem_id")["split"].nunique().max() == 1

# Save to a NEW file
result.to_csv(OUTPUT, index=False)

print("NEW DATASET CREATED!")
print("Total examples:", len(result))

print("\nSource distribution:")
print(pd.crosstab(result["source"], result["split"]))

print("\nCategory distribution:")
print(pd.crosstab(result["category"], result["split"]))

print("\nTotal split sizes:")
print(result["split"].value_counts())

print("\nSaved to:", OUTPUT)
