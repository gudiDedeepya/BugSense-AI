"""Build a labeled BugNet real-test set and check for training leakage."""

from collections import Counter
from pathlib import Path
import re
from typing import Any, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


BUGNET_DIR = Path("data/external/bugnet")
LABELED_PATHS = (
    BUGNET_DIR / "review_labeled_bugnet_v1.csv",
    BUGNET_DIR / "review_labeled_bugnet_v2.csv",
)
PILOT_PATH = BUGNET_DIR / "pilot_all.csv"
OUTPUT_PATH = Path("data/real_test/real_test_v1.csv")
TRAINING_PATHS = (
    Path("data/dataset.csv"),
    Path("data/combined_dataset_resplit.csv"),
)
JOIN_KEYS = ("problem_id", "fail_line", "pass_line", "diff_tokens")
LABELED_COLUMNS = (*JOIN_KEYS, "auto_suggestion", "label", "notes")
OUTPUT_COLUMNS = (
    "source",
    "problem_id",
    "label",
    "fail_code",
    "pass_code",
    "diff_tokens",
    "n_changed_lines",
    "reportable_class",
    "labeler",
    "notes",
)
MINIMUM_CLASS_SIZE = 7
_LINE_NUMBER = re.compile(r"@L(\d+)\b")


def _require_columns(
    frame: pd.DataFrame, required: Sequence[str], description: str
) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{description} is missing required columns: {', '.join(sorted(missing))}"
        )


def join_labeled_to_pilot(
    labeled: pd.DataFrame, pilot: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join labels to pilot code pairs and return matched and unmatched rows."""
    _require_columns(labeled, (*JOIN_KEYS, "label"), "labeled rows")
    _require_columns(pilot, (*JOIN_KEYS, "fail_code", "pass_code"), "pilot data")

    pilot_columns = [*JOIN_KEYS, "fail_code", "pass_code"]
    if "original_status" in pilot.columns:
        pilot_columns.append("original_status")
    pilot_sources = pilot[pilot_columns].drop_duplicates()
    joined = labeled.merge(
        pilot_sources,
        on=list(JOIN_KEYS),
        how="left",
        indicator=True,
        sort=False,
    )
    unmatched = joined.loc[joined["_merge"] == "left_only", list(labeled.columns)]
    matched = joined.loc[joined["_merge"] == "both"].drop(columns="_merge")
    return matched.reset_index(drop=True), unmatched.reset_index(drop=True)


def _count_changed_lines(diff_tokens: str) -> int:
    """Count distinct source line numbers represented in a token diff."""
    return len(set(_LINE_NUMBER.findall(str(diff_tokens))))


def build_output_frame(matched: pd.DataFrame) -> pd.DataFrame:
    """Build the real-test schema without dropping any matched rows."""
    label_counts = Counter(matched["label"].astype(str))
    return pd.DataFrame(
        {
            "source": "bugnet",
            "problem_id": matched["problem_id"].astype(str),
            "label": matched["label"].astype(str),
            "fail_code": matched["fail_code"].astype(str),
            "pass_code": matched["pass_code"].astype(str),
            "diff_tokens": matched["diff_tokens"].astype(str),
            "n_changed_lines": matched["diff_tokens"]
            .astype(str)
            .map(_count_changed_lines),
            "reportable_class": matched["label"]
            .astype(str)
            .map(lambda label: label_counts[label] >= MINIMUM_CLASS_SIZE),
            "labeler": "self",
            "notes": matched["notes"].astype(str),
        },
        columns=OUTPUT_COLUMNS,
    ).reset_index(drop=True)


def _load_training_rows(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], dict[Path, set[str]]]:
    """Load code and problem IDs from available training datasets."""
    training_rows: list[dict[str, Any]] = []
    problem_ids_by_path: dict[Path, set[str]] = {}
    for path in paths:
        if not path.is_file():
            if path == TRAINING_PATHS[0]:
                raise FileNotFoundError(f"required training dataset not found: {path}")
            print(f"Optional training dataset not found; skipping: {path}")
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        _require_columns(frame, ("problem_id", "code"), str(path))
        problem_ids_by_path[path] = {
            str(value) for value in frame["problem_id"] if str(value).strip()
        }
        for row_index, row in frame.iterrows():
            code = str(row["code"])
            if not code.strip():
                continue
            training_rows.append(
                {
                    "path": path,
                    "row_index": row_index,
                    "id": str(row.get("id", row_index)),
                    "problem_id": str(row["problem_id"]),
                    "code": code,
                }
            )
    return training_rows, problem_ids_by_path


def check_training_leakage(
    real_test: pd.DataFrame,
    training_paths: Sequence[Path] = TRAINING_PATHS,
    threshold: float = 0.90,
) -> int:
    """Print near-duplicate code pairs and return affected test-row count."""
    training_rows, problem_ids_by_path = _load_training_rows(training_paths)
    test_problem_ids = set(real_test["problem_id"].astype(str))
    for path, training_problem_ids in problem_ids_by_path.items():
        overlap = sorted(test_problem_ids & training_problem_ids)
        print(
            f"Problem IDs shared with {path}: "
            + (", ".join(overlap) if overlap else "none")
        )
    all_overlaps = set().union(*problem_ids_by_path.values()) if problem_ids_by_path else set()
    print(
        "Problem IDs shared with any training data: "
        + (", ".join(sorted(test_problem_ids & all_overlaps)) or "none")
    )

    if real_test.empty or not training_rows:
        print(f"Near-duplicate test rows (cosine > {threshold:.2f}): 0")
        return 0

    test_codes = real_test["fail_code"].astype(str).tolist()
    all_codes = test_codes + [row["code"] for row in training_rows]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
    )
    vectors = vectorizer.fit_transform(all_codes)
    similarities = (vectors[: len(test_codes)] @ vectors[len(test_codes) :].T).tocoo()
    near_duplicate_rows: set[int] = set()
    print(f"Near-duplicate pairs (cosine > {threshold:.2f}):")
    for test_index, training_index, similarity in zip(
        similarities.row, similarities.col, similarities.data
    ):
        if similarity <= threshold:
            continue
        near_duplicate_rows.add(int(test_index))
        training = training_rows[int(training_index)]
        print(
            f"test_row={test_index} problem_id={real_test.iloc[test_index]['problem_id']} "
            f"<-> {training['path']} row={training['id']} "
            f"problem_id={training['problem_id']} cosine={float(similarity):.4f}"
        )
    if not near_duplicate_rows:
        print("none")
    print(
        f"Real-test rows with a near-duplicate in training data: "
        f"{len(near_duplicate_rows)}"
    )
    return len(near_duplicate_rows)


def _write_documentation(output_directory: Path) -> None:
    """Write source and category documentation alongside the test CSV."""
    readme = [
        "# BugSense Real-Test Set",
        "",
        "- Source: BugNet (`alexjercan/bugnet`), C++ test split; the dataset page does not state a license.",
        "- Only Runtime Error rows from the BugNet pilot are included.",
        "- One labeler (me).",
        "- Rows were sampled using rule suggestions (stratified, not random).",
        "- All matched labeled rows are kept; no rows are removed by diff length or class support.",
        "- Classes with fewer than 7 rows are marked `reportable_class=False` and are not reported in supported-class summaries.",
        "- `n_changed_lines` is informational and does not filter rows.",
        "",
    ]
    (output_directory / "README.md").write_text("\n".join(readme), encoding="utf-8")

    guide = [
        "# Label Guide",
        "",
        "- `off_by_one`: `<`, `<=`, `>`, `>=` swap or `+/-1` on a bound or index.",
        "- `array_indexing`: array size changed, index changed by more than 1, swapped dimensions, or one variable swapped for another when it is used as an array size, loop bound or index.",
        "- `wrong_operator`: an operator swapped for another.",
        "- `wrong_variable`: one variable replaced by another in a value computation (not a size, bound or index).",
        "- `integer_overflow`: `int` to `long long` or a cast added/removed.",
        "- `missing_reset`: a reset (`clear`, `fill`, assignment to the initial value) removed or missing.",
        "- `other`: anything else or unsure.",
        "",
    ]
    (output_directory / "label_guide.md").write_text(
        "\n".join(guide), encoding="utf-8"
    )


def build_real_test() -> pd.DataFrame:
    """Join hand labels and write the full real-test set and documentation."""
    for path in LABELED_PATHS:
        if not path.is_file():
            raise FileNotFoundError(f"required labeled CSV not found: {path}")
    if not PILOT_PATH.is_file():
        raise FileNotFoundError(f"required BugNet pilot CSV not found: {PILOT_PATH}")

    labeled_frames = []
    for path in LABELED_PATHS:
        frame = pd.read_csv(path, keep_default_na=False)
        _require_columns(frame, LABELED_COLUMNS, str(path))
        labeled_frames.append(frame.loc[:, LABELED_COLUMNS])
    labeled = pd.concat(labeled_frames, ignore_index=True)
    labeled["label"] = labeled["label"].astype(str).str.strip()
    labeled = labeled.loc[labeled["label"] != ""].copy()

    conflicting_labels = labeled.groupby(list(JOIN_KEYS), dropna=False)["label"].nunique()
    conflicts = conflicting_labels[conflicting_labels > 1]
    if not conflicts.empty:
        raise ValueError(
            f"{len(conflicts)} labeled diff(s) have conflicting human labels"
        )
    before_deduplication = len(labeled)
    labeled = labeled.drop_duplicates(subset=list(JOIN_KEYS), keep="first")
    print(
        f"Labeled rows after removing empty labels and duplicates: "
        f"{len(labeled)} (removed {before_deduplication - len(labeled)})"
    )

    pilot = pd.read_csv(PILOT_PATH, keep_default_na=False)
    matched, unmatched = join_labeled_to_pilot(labeled, pilot)
    matched_label_count = len(matched.loc[:, JOIN_KEYS].drop_duplicates())
    print(f"Matched labeled rows: {matched_label_count}/{len(labeled)}")
    print(f"Joined code pairs: {len(matched)}")
    if not unmatched.empty:
        print("Unmatched labeled rows:")
        print(
            unmatched.loc[:, [*JOIN_KEYS, "label"]].to_string(index=False)
        )
        raise ValueError(
            f"{len(unmatched)} labeled row(s) did not match data in {PILOT_PATH}"
        )

    if "original_status" in matched.columns:
        runtime_error = matched["original_status"].astype(str).str.contains(
            "runtime error", case=False, regex=False
        )
        if not runtime_error.all():
            raise ValueError("matched pilot rows include non-Runtime Error solutions")

    label_counts = Counter(matched["label"].astype(str))
    print("Label counts across all matched rows:")
    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count}")
    reportable_classes = sorted(
        label for label, count in label_counts.items() if count >= MINIMUM_CLASS_SIZE
    )
    non_reportable_classes = sorted(
        label for label, count in label_counts.items() if count < MINIMUM_CLASS_SIZE
    )
    print("Reportable classes (7 or more rows): " + ", ".join(reportable_classes))
    print(
        "Non-reportable classes (fewer than 7 rows): "
        + (", ".join(non_reportable_classes) or "none")
    )
    print(f"Distinct problem_ids: {matched['problem_id'].nunique()}")

    output = build_output_frame(matched)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)
    _write_documentation(OUTPUT_PATH.parent)
    check_training_leakage(output)
    print(f"Real-test rows written: {len(output)}")
    print(f"Output: {OUTPUT_PATH}")
    return output


def main() -> int:
    """Build the real-test set from the labeled BugNet review sheets."""
    build_real_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
