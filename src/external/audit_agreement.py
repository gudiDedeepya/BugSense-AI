"""Audit agreement between BugNet human labels and automatic suggestions."""

import argparse
from collections import Counter
from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.metrics import cohen_kappa_score


DEFAULT_INPUT = Path("data/external/bugnet/review_labeled_bugnet_v1.csv")
DEFAULT_OUTPUT = Path("results/bugnet_audit.md")
CATEGORY_ORDER = (
    "off_by_one",
    "wrong_operator",
    "wrong_variable",
    "integer_overflow",
    "array_indexing",
    "missing_reset",
    "other",
)


def _ordered_categories(labels: Sequence[str], suggestions: Sequence[str]) -> list[str]:
    """Keep known categories in project order and append any unexpected values."""
    observed = set(labels) | set(suggestions)
    return [category for category in CATEGORY_ORDER if category in observed] + sorted(
        observed - set(CATEGORY_ORDER)
    )


def _markdown_cell(value: object) -> str:
    """Escape values for a Markdown table cell."""
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def build_audit_report(frame: pd.DataFrame) -> str:
    """Build the complete human-label versus rule-suggestion audit."""
    required = {"problem_id", "diff_tokens", "label", "auto_suggestion"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"input is missing required columns: {', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("input contains no labeled rows")

    labels = frame["label"].astype("string").str.strip()
    suggestions = frame["auto_suggestion"].astype("string").str.strip()
    missing_values = labels.isna() | suggestions.isna() | labels.eq("") | suggestions.eq("")
    if missing_values.any():
        raise ValueError(
            f"input contains {int(missing_values.sum())} row(s) with a missing label "
            "or auto_suggestion"
        )

    label_values = labels.astype(str).tolist()
    suggestion_values = suggestions.astype(str).tolist()
    categories = _ordered_categories(label_values, suggestion_values)
    label_counts = Counter(label_values)
    suggestion_counts = Counter(suggestion_values)
    matched_counts = Counter(
        label
        for label, suggestion in zip(label_values, suggestion_values)
        if label == suggestion
    )
    row_count = len(frame)
    agreement_count = sum(matched_counts.values())
    agreement = agreement_count / row_count
    kappa = cohen_kappa_score(label_values, suggestion_values)

    lines = [
        "# BugNet Label Agreement Audit",
        "",
        f"Rows audited: **{row_count}**",
        "",
        "## Human label counts",
        "",
        "| Human label | Rows |",
        "| --- | ---: |",
    ]
    for category in categories:
        lines.append(f"| {_markdown_cell(category)} | {label_counts[category]} |")

    lines.extend(
        [
            "",
            "## Suggestion precision",
            "",
            "| auto_suggestion | Suggested rows | Agrees with label | Precision |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for category in categories:
        suggested = suggestion_counts[category]
        correct = matched_counts[category]
        precision = f"{correct / suggested:.1%}" if suggested else "n/a"
        lines.append(
            f"| {_markdown_cell(category)} | {suggested} | {correct} | {precision} |"
        )

    lines.extend(
        [
            "",
            "## Recall by human label",
            "",
            "| Human label | Labeled rows | Recovered by rules | Recall |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for category in categories:
        labeled = label_counts[category]
        recovered = matched_counts[category]
        recall = f"{recovered / labeled:.1%}" if labeled else "n/a"
        lines.append(
            f"| {_markdown_cell(category)} | {labeled} | {recovered} | {recall} |"
        )

    lines.extend(
        [
            "",
            "## Confusion matrix",
            "",
            "Rows are human labels; columns are `auto_suggestion`.",
            "",
            "| Human label \\ auto_suggestion | "
            + " | ".join(_markdown_cell(category) for category in categories)
            + " |",
            "| --- | "
            + " | ".join("---:" for _category in categories)
            + " |",
        ]
    )
    for label in categories:
        cells = [
            str(
                sum(
                    human_label == label and suggestion == category
                    for human_label, suggestion in zip(label_values, suggestion_values)
                )
            )
            for category in categories
        ]
        lines.append(f"| {_markdown_cell(label)} | " + " | ".join(cells) + " |")

    kappa_text = f"{kappa:.4f}" if pd.notna(kappa) else "undefined"
    lines.extend(
        [
            "",
            "## Overall agreement",
            "",
            f"- Cohen's kappa: **{kappa_text}**",
            f"- Exact agreement: **{agreement_count}/{row_count} "
            f"({agreement:.1%})**",
            "",
            "## Largest disagreements",
            "",
            "Categorical labels have no distance scale, so all mismatches tie; "
            "the first ten in input order are listed.",
            "",
            "| problem_id | diff_tokens | label | auto_suggestion |",
            "| --- | --- | --- | --- |",
        ]
    )
    disagreements = frame.loc[
        [label != suggestion for label, suggestion in zip(label_values, suggestion_values)]
    ]
    for _index, row in disagreements.head(10).iterrows():
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(row[column])
                for column in ("problem_id", "diff_tokens", "label", "auto_suggestion")
            )
            + " |"
        )
    if disagreements.empty:
        lines.append("| No disagreements |  |  |  |")

    return "\n".join(lines) + "\n"


def run_audit(input_path: Path, output_path: Path) -> str:
    """Read the labeled CSV, write the Markdown audit, and return its text."""
    if not input_path.is_file():
        raise FileNotFoundError(f"labeled review CSV not found: {input_path}")
    frame = pd.read_csv(input_path, keep_default_na=False)
    report = build_audit_report(frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report, end="")
    return report


def output_path_for_input(input_path: Path) -> Path:
    """Choose a version-matched audit filename for a labeled input CSV."""
    stem = input_path.stem
    prefix = "review_labeled_bugnet_"
    if stem == "review_labeled_bugnet_v1":
        return DEFAULT_OUTPUT
    if stem.startswith(prefix):
        return Path("results") / f"bugnet_audit_{stem[len(prefix):]}.md"
    return Path("results") / f"bugnet_audit_{stem}.md"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse input/output paths and derive the default output from the input."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = output_path_for_input(args.input)
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the agreement audit for the labeled BugNet review sheet."""
    args = parse_args(argv)
    run_audit(args.input, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
