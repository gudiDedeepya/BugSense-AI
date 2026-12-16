"""Tests for assembling and splitting the validated-mutant dataset."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.build_dataset import (
    assign_frozen_splits,
    assign_splits,
    build_frame,
    write_outputs,
)


def _add_record(
    base_dir: Path,
    problem_id: str,
    filename: str,
    code: str,
    category: str = "integer_overflow",
    validated: bool = True,
    stable: bool = True,
    outcome: str = "killed_wrong_output",
) -> None:
    """Write one mutant source and append its metadata record."""
    problem_dir = base_dir / "data" / "mutants" / problem_id
    problem_dir.mkdir(parents=True, exist_ok=True)
    source_path = problem_dir / filename
    if code != "__missing__":
        source_path.write_text(code, encoding="utf-8")

    record: dict[str, Any] = {
        "file": source_path.relative_to(base_dir).as_posix(),
        "category": category,
        "operator": "test_operator",
        "line": 1,
        "failure_rate": 0.25,
        "outcome": outcome,
        "parent": f"data/correct/{problem_id}/accepted.cpp",
        "validated": validated,
        "stable": stable,
    }
    metadata_path = problem_dir / "validated.jsonl"
    with metadata_path.open("a", encoding="utf-8") as metadata_file:
        metadata_file.write(json.dumps(record) + "\n")


def _six_problem_frame(base_dir: Path) -> pd.DataFrame:
    """Create six distinct problem rows and return their built dataset frame."""
    for index in range(6):
        _add_record(
            base_dir,
            f"problem_{index}",
            "mutant.cpp",
            f"// distinct {index}\nint main() {{ return {index}; }}\n",
        )
    frame, _ = build_frame(base_dir)
    return frame


def test_unvalidated_records_are_excluded(tmp_path: Path) -> None:
    """Only records explicitly marked validated are included."""
    _add_record(tmp_path, "one", "valid.cpp", "int main() {}\n")
    _add_record(
        tmp_path, "one", "unvalidated.cpp", "int other() {}\n", validated=False
    )

    frame, counters = build_frame(tmp_path)

    assert len(frame) == 1
    assert counters["skipped_unvalidated"] == 1


def test_infrastructure_errors_are_excluded_and_counted(tmp_path: Path) -> None:
    """Never include mutants that could not be validated due to I/O errors."""
    _add_record(tmp_path, "one", "infra.cpp", "int main() {}\n", validated=False)
    metadata_path = tmp_path / "data" / "mutants" / "one" / "validated.jsonl"
    record = json.loads(metadata_path.read_text(encoding="utf-8"))
    record["outcome"] = "infra_error"
    record["error"] = "PermissionError: temporarily locked"
    metadata_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    frame, counters = build_frame(tmp_path)

    assert frame.empty
    assert counters["skipped_infra_error"] == 1
    assert counters["skipped_unvalidated"] == 0


def test_unstable_records_are_excluded_and_counted(tmp_path: Path) -> None:
    """Only stable validated mutants enter the dataset."""
    _add_record(tmp_path, "one", "stable.cpp", "int main() { return 1; }\n")
    _add_record(
        tmp_path,
        "one",
        "unstable.cpp",
        "int main() { return 2; }\n",
        stable=False,
    )

    frame, counters = build_frame(tmp_path)

    assert len(frame) == 1
    assert frame.iloc[0]["problem_id"] == "one"
    assert counters["skipped_unstable"] == 1
    split_frame, split_problems = assign_splits(
        frame, seed=0, val_frac=0.15, test_frac=0.15
    )
    write_outputs(split_frame, split_problems, counters, tmp_path, seed=0)
    stats = (tmp_path / "results" / "dataset_stats.md").read_text(
        encoding="utf-8"
    )
    unstable_count = next(
        line for line in stats.splitlines() if "skipped_unstable" in line
    )
    assert [cell.strip() for cell in unstable_count.strip("|").split("|")] == [
        "skipped_unstable",
        "1",
    ]


def test_missing_source_files_are_counted(tmp_path: Path) -> None:
    """Skip validated records whose source files are missing."""
    _add_record(tmp_path, "one", "missing.cpp", "__missing__")

    frame, counters = build_frame(tmp_path)

    assert frame.empty
    assert counters["skipped_missing_file"] == 1


def test_problem_rows_never_cross_splits(tmp_path: Path) -> None:
    """Every problem is assigned to exactly one split."""
    frame = _six_problem_frame(tmp_path)

    split_frame, split_problems = assign_splits(frame, seed=3, val_frac=0.15, test_frac=0.15)

    assert all(
        split_frame.groupby("problem_id")["split"].nunique().eq(1)
    )
    assert all(split_problems[name] for name in ("train", "val", "test"))


def test_conflicting_labels_drop_all_matching_code(tmp_path: Path) -> None:
    """Drop every copy of normalized code that has conflicting categories."""
    shared_code = "int main() { return 1; }\n"
    _add_record(tmp_path, "one", "a.cpp", shared_code, category="integer_overflow")
    _add_record(tmp_path, "two", "b.cpp", shared_code, category="wrong_variable")

    frame, counters = build_frame(tmp_path)

    assert frame.empty
    assert counters["dropped_label_conflict"] == 2


def test_same_label_duplicates_keep_the_first(tmp_path: Path) -> None:
    """Keep one copy of matching code and count the remaining duplicates."""
    shared_code = "int main() { return 1; }\n"
    _add_record(tmp_path, "one", "first.cpp", shared_code)
    _add_record(tmp_path, "two", "second.cpp", shared_code)

    frame, counters = build_frame(tmp_path)

    assert len(frame) == 1
    assert frame.iloc[0]["problem_id"] == "one"
    assert counters["dropped_duplicate"] == 1


def test_csv_round_trip_preserves_multiline_code(tmp_path: Path) -> None:
    """Write and read CSV without changing multiline source text."""
    code = "int main() {\n    return 7;\n}\n"
    _add_record(tmp_path, "one", "mutant.cpp", code)
    frame, counters = build_frame(tmp_path)
    split_frame, split_problems = assign_splits(
        frame, seed=0, val_frac=0.15, test_frac=0.15
    )

    write_outputs(split_frame, split_problems, counters, tmp_path, seed=0)
    restored = pd.read_csv(tmp_path / "data" / "dataset.csv")

    assert restored.loc[0, "code"] == code
    assert restored.loc[0, "outcome"] == "killed_wrong_output"
    stats = (tmp_path / "results" / "dataset_stats.md").read_text(
        encoding="utf-8"
    )
    assert "Rows per category per split" in stats
    assert "Rows per category by outcome" in stats
    assert "Mean failure rate per category" in stats
    assert "fewer than 20 rows in train" in stats


def test_outcome_is_copied_and_stats_include_category_outcome_counts(
    tmp_path: Path,
) -> None:
    """Keep each validated outcome in the CSV and summarize category counts."""
    records = [
        ("one", "a.cpp", "int main() { return 1; }\n",
         "integer_overflow", "killed_wrong_output"),
        ("two", "b.cpp", "int main() { return 2; }\n",
         "integer_overflow", "killed_runtime_error"),
        ("three", "c.cpp", "int main() { return 3; }\n",
         "off_by_one", "killed_wrong_output"),
        ("four", "d.cpp", "int main() { return 4; }\n",
         "off_by_one", "killed_timeout"),
    ]
    for problem_id, filename, code, category, outcome in records:
        _add_record(
            tmp_path,
            problem_id,
            filename,
            code,
            category=category,
            outcome=outcome,
        )

    frame, counters = build_frame(tmp_path)
    split_frame, split_problems = assign_splits(
        frame, seed=0, val_frac=0.15, test_frac=0.15
    )
    write_outputs(split_frame, split_problems, counters, tmp_path, seed=0)

    restored = pd.read_csv(tmp_path / "data" / "dataset.csv")
    outcomes_by_code = dict(zip(restored["code"], restored["outcome"]))
    assert outcomes_by_code == {
        code: outcome for _problem, _filename, code, _category, outcome in records
    }
    stats = (tmp_path / "results" / "dataset_stats.md").read_text(
        encoding="utf-8"
    )
    lines = stats.splitlines()
    table_start = lines.index("## Rows per category by outcome") + 2
    table_rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in lines[table_start:lines.index("", table_start)]
        if line.startswith("|")
    ]
    assert table_rows[0] == [
        "Category",
        "killed_wrong_output",
        "killed_runtime_error",
        "killed_timeout",
        "Total",
    ]
    counts_by_category = {
        row[0]: [int(value) for value in row[1:]]
        for row in table_rows[2:]
    }
    assert counts_by_category == {
        "integer_overflow": [1, 1, 0, 2],
        "off_by_one": [1, 0, 1, 2],
    }


def test_seed_repeats_splits_and_another_seed_can_change_them(
    tmp_path: Path,
) -> None:
    """Produce deterministic split files for a seed and allow other layouts."""
    frame = _six_problem_frame(tmp_path)
    split_frames = []
    split_maps = []
    for seed in (0, 0, 1):
        split_frame, split_problems = assign_splits(
            frame, seed=seed, val_frac=0.15, test_frac=0.15
        )
        split_frames.append(split_frame)
        split_maps.append(split_problems)

    assert split_maps[0] == split_maps[1]
    assert split_frames[0]["split"].tolist() == split_frames[1]["split"].tolist()
    assert split_maps[0] != split_maps[2]


def test_two_problems_go_to_train_with_warning(
    tmp_path: Path, capsys: Any
) -> None:
    """Keep small datasets in train and report why val/test are empty."""
    _add_record(tmp_path, "one", "a.cpp", "int main() { return 1; }\n")
    _add_record(tmp_path, "two", "b.cpp", "int main() { return 2; }\n")
    frame, _ = build_frame(tmp_path)

    split_frame, split_problems = assign_splits(
        frame, seed=0, val_frac=0.15, test_frac=0.15
    )

    assert set(split_frame["split"]) == {"train"}
    assert split_problems == {"train": ["one", "two"], "val": [], "test": []}
    assert "fewer than 3 problems" in capsys.readouterr().out


def test_frozen_splits_are_applied_and_missing_problem_is_an_error(
    tmp_path: Path,
) -> None:
    """Use the frozen assignment and refuse to infer missing problem splits."""
    frame = _six_problem_frame(tmp_path)
    split_path = tmp_path / "data" / "splits_frozen.json"
    split_path.write_text(
        json.dumps(
            {
                "seed": 0,
                "train": ["problem_0", "problem_1"],
                "val": ["problem_2", "problem_3"],
                "test": ["problem_4", "problem_5"],
            }
        ),
        encoding="utf-8",
    )

    split_frame, split_problems = assign_frozen_splits(frame, split_path)

    assert split_problems["train"] == ["problem_0", "problem_1"]
    assert split_frame.groupby("problem_id")["split"].nunique().eq(1).all()
    assert dict(zip(split_frame["problem_id"], split_frame["split"])) == {
        f"problem_{index}": split
        for index, split in enumerate(
            ("train", "train", "val", "val", "test", "test")
        )
    }

    split_path.write_text(
        json.dumps({"seed": 0, "train": ["problem_0"], "val": [], "test": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="problems missing from frozen splits"):
        assign_frozen_splits(frame, split_path)


def test_repository_dataset_rows_match_frozen_problem_splits() -> None:
    """Reject any checked-in dataset row whose split differs from its problem."""
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "data" / "dataset.csv"
    if not dataset_path.is_file():
        pytest.skip("repository dataset.csv is absent")

    frozen_path = project_root / "data" / "splits_frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    problem_to_split = {
        problem: split
        for split in ("train", "val", "test")
        for problem in frozen[split]
    }
    dataset = pd.read_csv(dataset_path, keep_default_na=False)
    expected = dataset["problem_id"].map(problem_to_split)

    assert expected.notna().all(), "dataset contains problems missing from frozen splits"
    mismatches = dataset.loc[dataset["split"] != expected, ["problem_id", "split"]]
    assert mismatches.empty, (
        "dataset rows disagree with frozen splits: "
        + mismatches.to_dict(orient="records").__repr__()
    )
