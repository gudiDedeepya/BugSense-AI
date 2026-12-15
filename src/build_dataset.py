"""Assemble validated C++ mutants into a problem-split training dataset."""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

try:
    from src.normalize import normalize_code
except ModuleNotFoundError as error:
    if error.name != "src.normalize":
        raise

    def normalize_code(code: str) -> str:
        """Return source unchanged when the optional normalizer is unavailable."""
        return code


_DATA_COLUMNS = [
    "id",
    "problem_id",
    "parent",
    "category",
    "outcome",
    "operator",
    "line",
    "failure_rate",
    "code",
]
_SPLITS = ("train", "val", "test")


def load_records(base_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load stable validated records and count excluded validation outcomes."""
    records: list[dict[str, Any]] = []
    counters = {
        "records_read": 0,
        "skipped_infra_error": 0,
        "skipped_unvalidated": 0,
        "skipped_unstable": 0,
        "skipped_missing_file": 0,
        "dropped_label_conflict": 0,
        "dropped_duplicate": 0,
    }
    metadata_files = sorted(
        (base_dir / "data" / "mutants").glob("*/validated.jsonl")
    )
    for metadata_path in metadata_files:
        with metadata_path.open(encoding="utf-8") as metadata_file:
            for line in metadata_file:
                if not line.strip():
                    continue
                record = json.loads(line)
                counters["records_read"] += 1
                if record.get("outcome") == "infra_error":
                    counters["skipped_infra_error"] += 1
                elif record.get("validated") is not True:
                    counters["skipped_unvalidated"] += 1
                elif record.get("stable") is True:
                    records.append(record)
                else:
                    counters["skipped_unstable"] += 1
    return records, counters


def build_frame(base_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load, normalize, deduplicate, and frame validated mutant source records."""
    records, counters = load_records(base_dir)
    groups: dict[str, list[dict[str, Any]]] = {}

    for record in records:
        source_path = Path(record["file"])
        if not source_path.is_absolute():
            source_path = base_dir / source_path
        try:
            code = source_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            counters["skipped_missing_file"] += 1
            continue

        normalized_code = normalize_code(code)
        row = {
            "problem_id": source_path.parent.name,
            "parent": record["parent"],
            "category": record["category"],
            "outcome": record["outcome"],
            "operator": record["operator"],
            "line": record["line"],
            "failure_rate": record["failure_rate"],
            "code": normalized_code,
        }
        groups.setdefault(normalized_code, []).append(row)

    rows: list[dict[str, Any]] = []
    for grouped_rows in groups.values():
        categories = {row["category"] for row in grouped_rows}
        if len(categories) > 1:
            counters["dropped_label_conflict"] += len(grouped_rows)
            continue
        rows.append(grouped_rows[0])
        counters["dropped_duplicate"] += len(grouped_rows) - 1

    for index, row in enumerate(rows, start=1):
        row["id"] = f"m{index:06d}"
    frame = pd.DataFrame(rows, columns=_DATA_COLUMNS)
    return frame, counters


def assign_splits(
    frame: pd.DataFrame,
    seed: int,
    val_frac: float,
    test_frac: float,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Assign whole problems to reproducible train, validation, and test splits."""
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1:
        raise ValueError("val_frac and test_frac must each be in [0, 1)")
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac must be less than 1")

    problem_ids = sorted(frame["problem_id"].unique().tolist())
    if len(problem_ids) < 3:
        print(
            "Warning: fewer than 3 problems are available; assigning all "
            "problems to train and leaving val/test empty."
        )
        split_problems = {"train": problem_ids, "val": [], "test": []}
    else:
        shuffled_problems = problem_ids.copy()
        random.Random(seed).shuffle(shuffled_problems)
        val_count = max(1, round(len(problem_ids) * val_frac))
        test_count = max(1, round(len(problem_ids) * test_frac))

        while val_count + test_count > len(problem_ids) - 1:
            val_excess = val_count - len(problem_ids) * val_frac
            test_excess = test_count - len(problem_ids) * test_frac
            if val_count > 1 and (val_excess >= test_excess or test_count == 1):
                val_count -= 1
            else:
                test_count -= 1

        train_count = len(problem_ids) - val_count - test_count
        split_problems = {
            "train": shuffled_problems[:train_count],
            "val": shuffled_problems[train_count : train_count + val_count],
            "test": shuffled_problems[train_count + val_count :],
        }

    problem_to_split = {
        problem_id: split_name
        for split_name, problems in split_problems.items()
        for problem_id in problems
    }
    split_frame = frame.copy()
    split_frame["split"] = split_frame["problem_id"].map(problem_to_split)
    return split_frame, split_problems


def assign_frozen_splits(
    frame: pd.DataFrame,
    split_path: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Apply saved problem splits, failing when any dataset problem is missing."""
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    split_problems: dict[str, list[str]] = {}
    problem_to_split: dict[str, str] = {}
    for split_name in _SPLITS:
        problems = payload.get(split_name)
        if not isinstance(problems, list) or not all(
            isinstance(problem, str) for problem in problems
        ):
            raise ValueError(
                f"invalid frozen split '{split_name}' in {split_path}"
            )
        split_problems[split_name] = problems
        for problem in problems:
            if problem in problem_to_split:
                raise ValueError(
                    f"problem {problem!r} appears more than once in {split_path}"
                )
            problem_to_split[problem] = split_name

    missing = sorted(set(frame["problem_id"].astype(str)) - problem_to_split.keys())
    if missing:
        raise ValueError(
            "problems missing from frozen splits: " + ", ".join(missing)
        )

    split_frame = frame.copy()
    split_frame["split"] = split_frame["problem_id"].map(problem_to_split)
    if split_frame["split"].isna().any():
        raise ValueError(f"failed to assign every dataset row from {split_path}")
    return split_frame, split_problems


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format rows as a Markdown table without requiring optional packages."""
    def format_cell(value: Any) -> str:
        """Escape Markdown delimiters and flatten multiline table cells."""
        return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    formatted_headers = [format_cell(header) for header in headers]
    formatted_rows = [
        [format_cell(value) for value in row]
        for row in rows
    ]
    widths = [
        max(
            len(formatted_headers[index]),
            *(len(row[index]) for row in formatted_rows),
        )
        for index in range(len(formatted_headers))
    ]
    header_line = "| " + " | ".join(
        header.ljust(widths[index])
        for index, header in enumerate(formatted_headers)
    ) + " |"
    separator = "| " + " | ".join(
        "-" * widths[index] for index in range(len(widths))
    ) + " |"
    body = [
        "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"
        for row in formatted_rows
    ]
    return "\n".join([header_line, separator, *body])


def _build_stats(
    frame: pd.DataFrame,
    split_problems: dict[str, list[str]],
    counters: dict[str, int],
) -> str:
    """Build Markdown statistics for dataset size, labels, splits, and drops."""
    rows_per_split = [
        [split_name, int((frame["split"] == split_name).sum())]
        for split_name in _SPLITS
    ]

    categories = sorted(frame["category"].unique().tolist())
    category_rows = []
    for category in categories:
        counts = [
            int(((frame["category"] == category) & (frame["split"] == split)).sum())
            for split in _SPLITS
        ]
        category_rows.append([category, *counts, sum(counts)])

    outcomes = (
        "killed_wrong_output",
        "killed_runtime_error",
        "killed_timeout",
    )
    category_outcome_rows = []
    for category in categories:
        counts = [
            int(
                (
                    (frame["category"] == category)
                    & (frame["outcome"] == outcome)
                ).sum()
            )
            for outcome in outcomes
        ]
        category_outcome_rows.append([category, *counts, sum(counts)])

    operator_counts = (
        frame.groupby("operator").size().sort_index()
        if not frame.empty
        else pd.Series(dtype="int64")
    )
    operator_rows = [[operator, int(count)] for operator, count in operator_counts.items()]
    problem_rows = [
        [split_name, len(split_problems[split_name])]
        for split_name in _SPLITS
    ]

    if not frame.empty:
        mean_failure_rates = frame.groupby("category")["failure_rate"].mean().sort_index()
        failure_rate_rows = [
            [category, f"{float(rate):.6f}"]
            for category, rate in mean_failure_rates.items()
        ]
    else:
        failure_rate_rows = []

    counter_rows = [[name, value] for name, value in counters.items()]
    low_support = [
        category
        for category in categories
        if int(
            (
                (frame["category"] == category)
                & (frame["split"] == "train")
            ).sum()
        ) < 20
    ]
    warning = (
        "Categories with fewer than 20 rows in train: "
        + ", ".join(low_support)
        if low_support
        else "No categories have fewer than 20 rows in train."
    )

    sections = [
        "# Dataset statistics",
        "## Rows per split",
        _markdown_table(["Split", "Rows"], rows_per_split),
        "## Rows per category per split",
        _markdown_table(
            ["Category", "Train", "Val", "Test", "Total"],
            category_rows,
        ),
        "## Rows per category by outcome",
        _markdown_table(
            ["Category", *outcomes, "Total"],
            category_outcome_rows,
        ),
        "## Rows per operator",
        _markdown_table(["Operator", "Rows"], operator_rows),
        "## Problems per split",
        _markdown_table(["Split", "Problems"], problem_rows),
        "## Mean failure rate per category",
        _markdown_table(["Category", "Mean failure rate"], failure_rate_rows),
        "## Skipped and dropped items",
        _markdown_table(["Counter", "Count"], counter_rows),
        "## Low-support warning",
        f"**Warning:** {warning}",
    ]
    return "\n\n".join(sections) + "\n"


def write_outputs(
    frame: pd.DataFrame,
    split_problems: dict[str, list[str]],
    counters: dict[str, int],
    base_dir: Path,
    seed: int,
) -> None:
    """Write the CSV dataset, problem split JSON, and Markdown statistics."""
    data_dir = base_dir / "data"
    results_dir = base_dir / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        data_dir / "dataset.csv",
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )
    split_output = {"seed": seed, **split_problems}
    (data_dir / "splits.json").write_text(
        json.dumps(split_output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / "dataset_stats.md").write_text(
        _build_stats(frame, split_problems, counters),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and build the project training dataset."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parents[1]
    split_path = base_dir / "data" / "splits_frozen.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"frozen split file not found: {split_path}; "
            "run python -m src.freeze_splits first"
        )
    frame, counters = build_frame(base_dir)
    frame, split_problems = assign_frozen_splits(frame, split_path)
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    seed = int(split_payload.get("seed", 0))
    write_outputs(frame, split_problems, counters, base_dir, seed)
    print(
        f"Built {len(frame)} dataset rows from "
        f"{sum(len(problems) for problems in split_problems.values())} problems."
    )
    print(
        "Splits: "
        + ", ".join(
            f"{name}={len(problems)}" for name, problems in split_problems.items()
        )
    )
    print(
        "Skipped/dropped: "
        + ", ".join(f"{name}={count}" for name, count in counters.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
