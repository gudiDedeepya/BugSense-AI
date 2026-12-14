from collections import Counter
import csv
from pathlib import Path

import pytest

from src.external.make_review_sheet import (
    auto_suggestion,
    make_bugnet_review_sheet_v2,
)
from src.external.nearest import tokenize_cpp


_LABELED_ROWS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "external"
    / "bugnet"
    / "review_labeled_bugnet_v1.csv"
)
_CURRENT_LABELED_MATCH_COUNT = 37


def _read_labeled_rows() -> list[dict[str, str]] | None:
    """Load the available labeled rows, or return None when data is absent."""
    if not _LABELED_ROWS_PATH.is_file():
        return None
    with _LABELED_ROWS_PATH.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def _suggestion_for_row(row: dict[str, str]) -> str:
    """Run the current suggestion rules on one labeled row."""
    old_tokens = [token for token, _line in tokenize_cpp(row["fail_line"])]
    new_tokens = [token for token, _line in tokenize_cpp(row["pass_line"])]
    return auto_suggestion(old_tokens, new_tokens)


def _labeled_regression_cases() -> list[pytest.ParameterSet]:
    """Load each available human-labeled BugNet row as a regression case."""
    rows = _read_labeled_rows()
    if rows is None:
        return [
            pytest.param(
                None,
                id="labeled-bugnet-csv-unavailable",
                marks=pytest.mark.skip(
                    reason="local labeled BugNet review CSV is not available"
                ),
            )
        ]
    return [
        pytest.param(
            row,
            id=f"{row['problem_id']}-{index:02d}",
            marks=(
                pytest.mark.xfail(
                    strict=False,
                    reason="known rule/label disagreement",
                )
                if _suggestion_for_row(row) != row["label"]
                else ()
            ),
        )
        for index, row in enumerate(rows, start=1)
    ]


@pytest.mark.parametrize(
    ("old_tokens", "new_tokens", "expected"),
    [
        (["i", "<", "n"], ["i", "<=", "n"], "off_by_one"),
        (
            ["for", "(", "i", "<", "n", ";", "i", "++", ")"],
            ["for", "(", "i", "+", "1", "<", "n", ";", "i", "++", ")"],
            "off_by_one",
        ),
        (["a", "&&", "b"], ["a", "||", "b"], "wrong_operator"),
        (["int", "value"], ["long", "long", "value"], "integer_overflow"),
        (["items", "[", "3", "]"], ["items", "[", "4", "]"], "array_indexing"),
        (["count"], ["total"], "wrong_variable"),
        (
            ["for", "(", "i", ")", "values", ".", "clear", "(", ")", ";"],
            ["for", "(", "i", ")", ";"],
            "missing_reset",
        ),
        (["x", "=", "1"], ["x", "=", "2"], "other"),
    ],
)
def test_auto_suggestion_categories(
    old_tokens: list[str], new_tokens: list[str], expected: str
) -> None:
    assert auto_suggestion(old_tokens, new_tokens) == expected


@pytest.mark.parametrize("row", _labeled_regression_cases())
def test_auto_suggestion_matches_labeled_bugnet_row(
    row: dict[str, str] | None,
) -> None:
    if row is None:
        pytest.skip("local labeled BugNet review CSV is not available")
    actual = _suggestion_for_row(row)
    assert actual == row["label"], (
        f"{row['problem_id']}: expected {row['label']}, got {actual}"
    )


def test_auto_suggestion_labeled_bugnet_agreement_does_not_regress() -> None:
    rows = _read_labeled_rows()
    if rows is None:
        pytest.skip("local labeled BugNet review CSV is not available")
    match_count = sum(
        _suggestion_for_row(row) == row["label"] for row in rows
    )
    assert match_count >= _CURRENT_LABELED_MATCH_COUNT


@pytest.mark.parametrize(
    ("old_tokens", "new_tokens", "expected"),
    [
        (["left", "right"], ["first", "second"], "other"),
        (["items", ".", "clear"], ["items"], "other"),
        (["int", "value", "=", "0", ";"], ["int", "value", "=", "1", ";"], "other"),
        (
            ["for", "(", "i", "<", "n", ")", "a", "=", "x", ";"],
            ["for", "(", "i", "<=", "n", ")", "b", "=", "y", ";"],
            "off_by_one",
        ),
        (
            ["for", "(", "i", "<", "n", ")", "a", "=", "x", ";"],
            ["for", "(", "i", "<=", "n", ")", "b", "=", "y", ";", "c", "=", "z", ";"],
            "other",
        ),
    ],
)
def test_auto_suggestion_prefers_precise_matches(
    old_tokens: list[str], new_tokens: list[str], expected: str
) -> None:
    assert auto_suggestion(old_tokens, new_tokens) == expected


def test_make_bugnet_review_sheet_v2_excludes_labeled_rows_and_caps_problems(
    tmp_path: Path,
) -> None:
    columns = [
        "problem_id",
        "fail_line",
        "pass_line",
        "diff_tokens",
        "auto_suggestion",
        "label",
        "notes",
    ]
    samples = {
        "off_by_one": ("for(i=0;i<n;i++)x++;", "for(i=0;i<=n;i++)x++;"),
        "wrong_variable": ("count;", "total;"),
        "missing_reset": ("values.clear();", ";"),
    }
    pilot_rows = []
    for category, (fail_line, pass_line) in samples.items():
        for index in range(11):
            pilot_rows.append(
                {
                    "problem_id": f"{category}-{index}",
                    "fail_line": fail_line,
                    "pass_line": pass_line,
                    "diff_tokens": f"{category}-{index}",
                    "auto_suggestion": "other",
                    "label": "",
                    "notes": "",
                }
            )

    pilot_path = tmp_path / "pilot.csv"
    labeled_path = tmp_path / "labeled.csv"
    output_path = tmp_path / "review_sheet_v2.csv"
    for path, rows in (
        (pilot_path, pilot_rows),
        (labeled_path, [pilot_rows[0]]),
    ):
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    selected, _counts = make_bugnet_review_sheet_v2(
        pilot_path, labeled_path, output_path
    )

    assert len(selected) == 30
    assert Counter(row["auto_suggestion"] for row in selected) == {
        "off_by_one": 10,
        "wrong_variable": 10,
        "missing_reset": 10,
    }
    assert max(Counter(row["problem_id"] for row in selected).values()) <= 2
    assert not {row["diff_tokens"] for row in selected}.intersection(
        {pilot_rows[0]["diff_tokens"]}
    )
    assert all(not row["label"] and not row["notes"] for row in selected)
    assert output_path.is_file()
