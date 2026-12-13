
import pandas as pd
from pathlib import Path

source = Path("data/external/prg_bench/classification_review.csv")
output = Path("data/external/prg_bench/final_labeled.csv")

# Our manually reviewed labels
labels = {
    1: "off_by_one",
    2: "other",
    5: "off_by_one",
    6: "off_by_one",
    7: "off_by_one",
    8: "array_indexing",
    9: "array_indexing",
    10: "other",
    11: "off_by_one",
    13: "wrong_variable",
    14: "other",
    15: "wrong_operator",
    16: "wrong_variable",
    18: "wrong_operator",
    20: "wrong_operator",
    22: "integer_overflow",
    23: "missing_reset",
    24: "array_indexing",
    25: "off_by_one",
    26: "wrong_operator",
    27: "off_by_one",
    28: "other",
    29: "other",
    30: "off_by_one",
    32: "off_by_one",
    36: "other",
    37: "off_by_one",
    38: "other",
    39: "off_by_one",
    40: "off_by_one",
    42: "off_by_one",
    43: "wrong_operator",
    45: "wrong_operator",
    46: "array_indexing",
    47: "array_indexing",
    48: "array_indexing",
    49: "off_by_one",
    53: "off_by_one",
    56: "other",
    57: "wrong_operator",
    59: "off_by_one",
    60: "other",
    61: "off_by_one",
    63: "other",
    64: "off_by_one",
    65: "off_by_one",
    68: "off_by_one",
    70: "array_indexing",
    71: "array_indexing",
    72: "off_by_one",
    73: "other",
    74: "integer_overflow",
    75: "wrong_operator",
    77: "other",
    78: "other",
    79: "wrong_operator",
    80: "wrong_operator",
    82: "array_indexing",
    83: "other",
    84: "other",
    87: "off_by_one",
    88: "wrong_operator",
    89: "wrong_operator",
    92: "wrong_operator",
    93: "wrong_variable",
    94: "array_indexing",
    95: "integer_overflow",
    99: "wrong_variable",
    100: "off_by_one",
    102: "array_indexing",
    103: "off_by_one",
    104: "other",
    105: "array_indexing",
    107: "other",
    109: "wrong_operator",
    112: "off_by_one",
    114: "wrong_operator",
    115: "other",
    120: "other",
    121: "wrong_variable",
    122: "wrong_variable",
    123: "off_by_one",
    125: "array_indexing",
    126: "other",
    127: "other",
    128: "other",
    133: "wrong_operator",
    134: "wrong_operator",
    135: "off_by_one",
    136: "wrong_operator",
    137: "integer_overflow",
    138: "off_by_one",
    139: "wrong_operator",
    141: "array_indexing",
    143: "off_by_one",
    144: "wrong_operator",
    145: "wrong_variable",
}

df = pd.read_csv(source)
df["id"] = df["id"].astype(int)

# Make sure every reviewed ID exists in the source file.
available_ids = set(df["id"])
missing_ids = set(labels) - available_ids

if missing_ids:
    raise ValueError(f"IDs missing from source file: {sorted(missing_ids)}")

if len(labels) != 97:
    raise ValueError(f"Expected 97 labels, found {len(labels)}")

# Keep the original PRG-Bench category.
df = df.rename(columns={"category": "prg_bug_type"})

# Add our reviewed BugSense category.
df["category"] = df["id"].map(labels)

# Keep only our manually reviewed examples.
final_df = df[df["id"].isin(labels)].copy()

# Select useful columns.
columns = [
    "id",
    "problem_id",
    "prg_bug_type",
    "category",
    "failure_rate",
    "code",
    "defect_explanation",
]

final_df = final_df[columns]
final_df = final_df[columns]
final_df.to_csv(output, index=False)

print("Final dataset created!")
print("Total examples:", len(final_df))
print("\nCategory distribution:")
print(final_df["category"].value_counts())
print("\nSaved to:", output)
