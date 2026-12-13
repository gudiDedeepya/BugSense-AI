
import pandas as pd

INPUT = "data/external/prg_bench/killed_for_classification.csv"
OUTPUT = "data/external/prg_bench/classification_review.csv"


def classify(explanation):
    text = str(explanation).lower()

    # Check more specific patterns first.
    if any(x in text for x in [
        "overflow", "integer", "long long",
        "64-bit", "32-bit", "shift literal"
    ]):
        return "integer_overflow"

    if any(x in text for x in [
        "array size", "out of bounds", "index",
        "indexed", "position", "subscript"
    ]):
        return "array_indexing"

    if any(x in text for x in [
        "loop bound", "off-by-one", "one too small",
        "one too large", "endpoint", "i <",
        "i <=", "boundary"
    ]):
        return "off_by_one"

    if any(x in text for x in [
        "operator", "replaced", "changed from <",
        "changed from >", "xor", "comparison"
    ]):
        return "wrong_operator"

    if any(x in text for x in [
        "not reset", "missing reset", "reset",
        "stale value", "stale state", "clear"
    ]):
        return "missing_reset"

    if any(x in text for x in [
        "wrong variable", "instead of", "uses ",
        "assigned to", "wrong field"
    ]):
        return "wrong_variable"

    return "other"


def main():
    df = pd.read_csv(INPUT)

    df["suggested_category"] = df[
        "defect_explanation"
    ].apply(classify)

    df["final_category"] = ""

    df.to_csv(OUTPUT, index=False)

    print(df["suggested_category"].value_counts())
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
