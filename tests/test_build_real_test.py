import pandas as pd

from src.external.build_real_test import (
    JOIN_KEYS,
    build_output_frame,
    join_labeled_to_pilot,
)


def test_join_labeled_to_pilot_matches_codes_and_reports_unmatched_rows() -> None:
    labeled = pd.DataFrame(
        [
            {
                "problem_id": "p1",
                "fail_line": "x = 0;",
                "pass_line": "x = 1;",
                "diff_tokens": "0@L2 -> 1@L2",
                "label": "wrong_variable",
                "notes": "",
            },
            {
                "problem_id": "p2",
                "fail_line": "a[i]",
                "pass_line": "a[i + 1]",
                "diff_tokens": "i@L3 -> i@L4",
                "label": "off_by_one",
                "notes": "",
            },
            {
                "problem_id": "p3",
                "fail_line": "x;",
                "pass_line": "y;",
                "diff_tokens": "x@L5 -> y@L5",
                "label": "wrong_variable",
                "notes": "",
            },
        ]
    )
    pilot = pd.DataFrame(
        [
            {
                "problem_id": "p1",
                "fail_line": "x = 0;",
                "pass_line": "x = 1;",
                "diff_tokens": "0@L2 -> 1@L2",
                "fail_code": "int x = 0;",
                "pass_code": "int x = 1;",
            },
            {
                "problem_id": "p2",
                "fail_line": "a[i]",
                "pass_line": "a[i + 1]",
                "diff_tokens": "i@L3 -> i@L4",
                "fail_code": "a[i]",
                "pass_code": "a[i + 1]",
            },
        ]
    )

    matched, unmatched = join_labeled_to_pilot(labeled, pilot)
    output = build_output_frame(matched)

    assert len(matched) == 2
    assert len(output) == len(matched)
    assert output.problem_id.tolist() == ["p1", "p2"]
    assert output.n_changed_lines.tolist() == [1, 2]
    assert output.reportable_class.tolist() == [False, False]
    assert matched.loc[0, "fail_code"] == "int x = 0;"
    assert matched.loc[0, "pass_code"] == "int x = 1;"
    assert list(unmatched.loc[0, JOIN_KEYS]) == [
        "p3",
        "x;",
        "y;",
        "x@L5 -> y@L5",
    ]
