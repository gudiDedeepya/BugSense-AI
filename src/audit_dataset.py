
import pandas as pd

df = pd.read_csv("data/combined_dataset.csv")

print("TOTAL EXAMPLES:", len(df))

print("\n1. MISSING VALUES")
print(df.isnull().sum())

print("\n2. DUPLICATE CODE")
print("Duplicate code:", df["code"].duplicated().sum())

print("\n3. CATEGORY DISTRIBUTION BY SOURCE")
print(pd.crosstab(df["category"], df["source"]))

print("\n4. CATEGORY DISTRIBUTION BY SPLIT")
print(pd.crosstab(df["category"], df["split"]))

print("\n5. SOURCE DISTRIBUTION BY SPLIT")
print(pd.crosstab(df["source"], df["split"]))

print("\n6. UNIQUE PROBLEMS BY SPLIT")
for split in ["train", "val", "test"]:
    subset = df[df["split"] == split]
    print(split, ":", subset["problem_id"].nunique())

print("\n7. CODE LENGTH")
df["code_length"] = df["code"].astype(str).apply(len)
print(df["code_length"].describe())

print("\nAUDIT COMPLETE")
