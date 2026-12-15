"""Tests for frozen problem splits and leakage checks."""

import csv
import json
from pathlib import Path

import pytest

from src.freeze_splits import (
    CATEGORIES,
    SPLITS,
    find_problem_id_overlaps,
    find_tfidf_hits,
    optimize_problem_splits,
    write_frozen_splits,
)


def test_split_optimizer_is_deterministic_and_meets_category_support() -> None:
    """Keep problems intact while distributing category support and hand-built data."""
    category_rows = {
        f"problem_{category}_{index}": {category: 8}
        for category in CATEGORIES
        for index in range(3)
    }
    category_rows.update(
        {f"hb_ovf_{index}": {} for index in range(6)}
    )
    category_rows.update(
        {f"hb_rst_{index}": {} for index in range(6)}
    )

    first = optimize_problem_splits(category_rows, restarts=24, iterations=800)
    second = optimize_problem_splits(category_rows, restarts=24, iterations=800)

    assert first == second
    flattened = [problem for split in SPLITS for problem in first[split]]
    assert sorted(flattened) == sorted(category_rows)
    for category in CATEGORIES:
        for split in ("val", "test"):
            assert sum(
                category_rows[problem].get(category, 0)
                for problem in first[split]
            ) >= 8
    for prefix in ("hb_ovf_", "hb_rst_"):
        assert all(
            any(problem.startswith(prefix) for problem in first[split])
            for split in SPLITS
        )


def test_frozen_file_refuses_overwrite_without_force(tmp_path: Path) -> None:
    path = tmp_path / "splits_frozen.json"
    initial = {"train": ["a"], "val": ["b"], "test": ["c"]}
    write_frozen_splits(path, initial)

    with pytest.raises(FileExistsError, match="pass --force"):
        write_frozen_splits(path, {"train": [], "val": [], "test": []})

    write_frozen_splits(
        path, {"train": ["new"], "val": [], "test": []}, force=True
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["train"] == ["new"]
    assert saved["seed"] == 0


def test_leakage_checks_find_id_and_tfidf_matches(tmp_path: Path) -> None:
    real_test = tmp_path / "real_test.csv"
    solution_dir = tmp_path / "data" / "correct" / "cc_p12345-example"
    solution_dir.mkdir(parents=True)
    source = (
        "#include <iostream>\n"
        "int main() { int value = 42; std::cout << value << '\\n'; }\n"
    )
    solution = solution_dir / "sol_01.cpp"
    solution.write_text(source, encoding="utf-8")
    with real_test.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("problem_id", "fail_code", "pass_code"),
        )
        writer.writeheader()
        writer.writerow(
            {"problem_id": "p12345", "fail_code": source, "pass_code": ""}
        )

    overlaps = find_problem_id_overlaps(
        ["cc_p12345-example"], real_test
    )
    hits = find_tfidf_hits(tmp_path, real_test)

    assert overlaps == [
        {"problem": "cc_p12345-example", "problem_id": "p12345"}
    ]
    assert len(hits) == 1
    assert hits[0]["test_field"] == "fail_code"
    assert hits[0]["solution"] == "data/correct/cc_p12345-example/sol_01.cpp"
    assert hits[0]["cosine"] > 0.90
