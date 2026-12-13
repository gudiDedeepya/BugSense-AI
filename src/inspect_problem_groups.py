
import pandas as pd

df = pd.read_csv("data/combined_dataset.csv")

for problem, group in df.groupby("problem_id"):
    print("\nProblem:", problem)
    print("Source:", group["source"].iloc[0])
    print("Split:", ", ".join(sorted(group["split"].unique())))
    print("Examples:", len(group))
    print("Categories:")
    print(group["category"].value_counts().to_dict())
