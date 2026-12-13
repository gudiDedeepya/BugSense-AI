"""Create a small review pilot from BugNet's C++ test split."""

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.external.make_review_sheet import auto_suggestion
from src.external.nearest import _changed_token_pairs, diff_size, tokenize_cpp


DATASET_REPO = "alexjercan/bugnet"
DATASET_CONFIG = "C++"
DATASET_SPLIT = "test"
TEST_FILE = "C++_test.jsonl"
CHANGE_TYPES = ("replace", "insert", "delete")
SUGGESTIONS = (
    "off_by_one",
    "wrong_operator",
    "wrong_variable",
    "integer_overflow",
    "array_indexing",
    "missing_reset",
    "other",
)


def extract_changed_lines(row: dict[str, Any]) -> tuple[str, str]:
    """Extract fail/pass changed lines using BugNet's 0-based half-open spans."""
    fail_code = "" if row.get("fail") is None else str(row["fail"])
    pass_code = "" if row.get("pass") is None else str(row["pass"])
    fail_start = int(row["i1"])
    fail_end = int(row["i2"])
    pass_start = int(row["j1"])
    pass_end = int(row["j2"])
    if fail_start < 0 or fail_end < fail_start:
        raise ValueError("invalid fail line span")
    if pass_start < 0 or pass_end < pass_start:
        raise ValueError("invalid pass line span")
    fail_lines = fail_code.splitlines()
    pass_lines = pass_code.splitlines()
    return (
        "\n".join(fail_lines[fail_start:fail_end]),
        "\n".join(pass_lines[pass_start:pass_end]),
    )


def _extract_line_spans(row: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return BugNet's 0-based span boundaries."""
    fail_start = int(row["i1"])
    fail_end = int(row["i2"])
    pass_start = int(row["j1"])
    pass_end = int(row["j2"])
    return fail_start, fail_end, pass_start, pass_end


def _format_diff_tokens(
    pairs: Sequence[dict[str, Any]],
) -> str:
    """Format changed token pairs with source line numbers."""
    formatted: list[str] = []
    for pair in pairs:
        old = pair["old"] if pair["old"] is not None else "<insert>"
        new = pair["new"] if pair["new"] is not None else "<delete>"
        old_line = f"L{pair['old_line']}" if pair["old_line"] is not None else "-"
        new_line = f"L{pair['new_line']}" if pair["new_line"] is not None else "-"
        formatted.append(f"{old}@{old_line} -> {new}@{new_line}")
    return "; ".join(formatted)


def _line_diff(
    fail_line: str,
    pass_line: str,
    fail_line_number: int,
    pass_line_number: int,
) -> tuple[str, int, list[str], list[str]]:
    """Tokenize changed lines and return readable pairs and a token diff size."""
    fail_tokens = [
        (token, line + fail_line_number - 1)
        for token, line in tokenize_cpp(fail_line)
    ]
    pass_tokens = [
        (token, line + pass_line_number - 1)
        for token, line in tokenize_cpp(pass_line)
    ]
    pairs = _changed_token_pairs(fail_tokens, pass_tokens)
    size = diff_size(
        [token for token, _line in fail_tokens],
        [token for token, _line in pass_tokens],
    )
    return (
        _format_diff_tokens(pairs),
        size,
        [token for token, _line in fail_tokens],
        [token for token, _line in pass_tokens],
    )


def _status_is_wrong_or_runtime(status: Any) -> bool:
    """Keep wrong-output and runtime-error statuses, excluding resource limits."""
    normalized = re.sub(r"[^a-z]+", " ", str(status).casefold()).strip()
    if any(term in normalized for term in ("time limit", "memory limit", "compile error")):
        return False
    return any(
        term in normalized
        for term in ("wrong answer", "wrong output", "runtime error")
    )


def _load_dataset() -> pd.DataFrame:
    """Load the test split via datasets, falling back to only its JSONL file."""
    try:
        from datasets import load_dataset

        dataset = load_dataset(DATASET_REPO, DATASET_CONFIG, split=DATASET_SPLIT)
        frame = dataset.to_pandas()
        method = "datasets.load_dataset"
    except Exception as load_error:
        print(
            "datasets.load_dataset failed; using the test-file-only Hugging Face "
            f"fallback ({type(load_error).__name__}: {load_error})"
        )
        from huggingface_hub import snapshot_download

        snapshot_dir = snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            allow_patterns=[TEST_FILE],
        )
        test_path = Path(snapshot_dir) / TEST_FILE
        frame = pd.read_json(test_path, lines=True)
        method = "huggingface_hub.snapshot_download + pandas.read_json"
    print(f"Loaded using: {method}")
    print(f"Columns: {frame.columns.tolist()}")
    return frame


def _stratified_review_rows(
    rows: list[dict[str, Any]],
    maximum: int = 60,
    per_category: int = 12,
    per_problem: int = 2,
) -> list[dict[str, Any]]:
    """Sample suggestions first, fill remaining slots from other, cap problems."""
    rng = random.Random()
    category_pools: dict[str, list[dict[str, Any]]] = {
        suggestion: [
            row for row in rows if row["auto_suggestion"] == suggestion
        ]
        for suggestion in SUGGESTIONS
        if suggestion != "other"
    }
    selected: list[dict[str, Any]] = []
    problem_counts: Counter[str] = Counter()
    for suggestion, pool in category_pools.items():
        rng.shuffle(pool)
        category_count = 0
        for row in pool:
            if category_count >= per_category:
                break
            problem_id = str(row["problem_id"])
            if problem_counts[problem_id] >= per_problem:
                continue
            selected.append(row)
            problem_counts[problem_id] += 1
            category_count += 1

    if len(selected) > maximum:
        selected = rng.sample(selected, maximum)
        problem_counts = Counter(str(row["problem_id"]) for row in selected)

    other_rows = [row for row in rows if row["auto_suggestion"] == "other"]
    rng.shuffle(other_rows)
    for row in other_rows:
        if len(selected) >= maximum:
            break
        problem_id = str(row["problem_id"])
        if problem_counts[problem_id] >= per_problem:
            continue
        selected.append(row)
        problem_counts[problem_id] += 1
    return selected


def build_pilot(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Filter BugNet rows, extract token diffs, and add category suggestions."""
    change_counts = frame["change"].value_counts(dropna=False)
    status_counts = frame["original_status"].value_counts(dropna=False)
    print("\noriginal_status value_counts:")
    print(status_counts.to_string())
    print("\nchange value_counts:")
    print(change_counts.to_string())

    kept = frame[
        frame["original_status"].map(_status_is_wrong_or_runtime)
        & frame["change"].astype(str).str.casefold().isin(CHANGE_TYPES)
    ]
    results: list[dict[str, Any]] = []
    for _index, series in kept.iterrows():
        row = series.to_dict()
        fail_line, pass_line = extract_changed_lines(row)
        fail_start, _fail_end, pass_start, _pass_end = _extract_line_spans(row)
        diff_tokens, changed_count, old_tokens, new_tokens = _line_diff(
            fail_line,
            pass_line,
            fail_start + 1,
            pass_start + 1,
        )
        results.append(
            {
                "problem_id": row.get("problem_id"),
                "change": str(row["change"]).casefold(),
                "fail_line": fail_line,
                "pass_line": pass_line,
                "diff_tokens": diff_tokens,
                "changed_token_count": changed_count,
                "auto_suggestion": auto_suggestion(old_tokens, new_tokens),
                "original_status": row.get("original_status"),
                "fail_code": row.get("fail"),
                "pass_code": row.get("pass"),
            }
        )
    return results


def _write_csv(
    path: Path, rows: list[dict[str, Any]], columns: Sequence[str]
) -> None:
    """Write records using the requested CSV field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def make_pilot(output_root: Path) -> dict[str, Any]:
    """Load BugNet and write the full pilot plus stratified review sheet."""
    frame = _load_dataset()
    results = build_pilot(frame)
    output_root.mkdir(parents=True, exist_ok=True)
    all_columns = [
        "problem_id",
        "change",
        "fail_line",
        "pass_line",
        "diff_tokens",
        "auto_suggestion",
        "original_status",
        "fail_code",
        "pass_code",
    ]
    all_export = [
        {column: row[column] for column in all_columns} for row in results
    ]
    _write_csv(output_root / "pilot_all.csv", all_export, all_columns)

    review_rows = _stratified_review_rows(results)
    review_columns = [
        "problem_id",
        "fail_line",
        "pass_line",
        "diff_tokens",
        "auto_suggestion",
        "label",
        "notes",
    ]
    review_export = [
        {
            "problem_id": row["problem_id"],
            "fail_line": row["fail_line"],
            "pass_line": row["pass_line"],
            "diff_tokens": row["diff_tokens"],
            "auto_suggestion": row["auto_suggestion"],
            "label": "",
            "notes": "",
        }
        for row in review_rows
    ]
    _write_csv(output_root / "review_sheet.csv", review_export, review_columns)

    suggestion_counts = Counter(row["auto_suggestion"] for row in results)
    change_counts = Counter(row["change"] for row in results)
    token_counts = Counter(row["changed_token_count"] for row in results)
    print("\nSuggested category counts:")
    for suggestion in SUGGESTIONS:
        print(f"{suggestion}: {suggestion_counts[suggestion]}")
    print("\nKept change-type counts:")
    for change in CHANGE_TYPES:
        print(f"{change}: {change_counts[change]}")
    print("\nChanged-token count distribution:")
    for count in sorted(token_counts):
        print(f"{count}: {token_counts[count]}")
    print(f"\nRows in pilot_all.csv: {len(results)}")
    print(f"Rows in review_sheet.csv: {len(review_export)}")
    print(f"Output directory: {output_root}")
    return {
        "pilot_rows": results,
        "review_rows": review_export,
        "suggestion_counts": suggestion_counts,
        "change_counts": change_counts,
        "token_counts": token_counts,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse output path and build the BugNet C++ test pilot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/external/bugnet"))
    args = parser.parse_args(argv)
    make_pilot(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
