import pandas as pd

from src.external.audit_agreement import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    build_audit_report,
    parse_args,
)


def test_build_audit_report_from_tiny_dataframe() -> None:
    frame = pd.DataFrame(
        [
            {
                "problem_id": "p1",
                "diff_tokens": "i@L4 -> i@L4",
                "label": "off_by_one",
                "auto_suggestion": "off_by_one",
            },
            {
                "problem_id": "p2",
                "diff_tokens": "<@L2 -> <=@L2",
                "label": "wrong_operator",
                "auto_suggestion": "off_by_one",
            },
            {
                "problem_id": "p3",
                "diff_tokens": "clear@L8 -> <delete>@-",
                "label": "missing_reset",
                "auto_suggestion": "missing_reset",
            },
        ]
    )

    report = build_audit_report(frame)

    assert "Rows audited: **3**" in report
    assert "| off_by_one | 2 | 1 | 50.0% |" in report
    assert "| wrong_operator | 1 | 0 | 0.0% |" in report
    assert "| missing_reset | 1 | 1 | 100.0% |" in report
    assert "Exact agreement: **2/3 (66.7%)**" in report
    assert "| p2 | <@L2 -> <=@L2 | wrong_operator | off_by_one |" in report


def test_parse_args_uses_default_input_and_output() -> None:
    args = parse_args([])

    assert args.input == DEFAULT_INPUT
    assert args.out == DEFAULT_OUTPUT


def test_parse_args_matches_output_version_to_input() -> None:
    args = parse_args(
        ["--input", "data/external/bugnet/review_labeled_bugnet_v2.csv"]
    )

    assert args.input.name == "review_labeled_bugnet_v2.csv"
    assert args.out.as_posix() == "results/bugnet_audit_v2.md"


def test_parse_args_preserves_explicit_output_override() -> None:
    args = parse_args(
        [
            "--input",
            "data/external/bugnet/review_labeled_bugnet_v2.csv",
            "--out",
            "custom/audit.md",
        ]
    )

    assert args.out.as_posix() == "custom/audit.md"
