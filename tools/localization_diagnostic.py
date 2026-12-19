"""Print real and synthetic target-line type diagnostics to the terminal."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.localization import (  # noqa: E402
    DATASET_PATH,
    REAL_TEST_PATH,
    prepare_real_rows,
    prepare_synthetic_rows,
    real_target_subset_indices,
)


DEFAULT_PREDICTIONS = (
    Path("results") / "runs" / "localizer_len1024_seed0" / "predictions.csv"
)
LINE_TYPES = (
    "array declaration",
    "#define or constant",
    "loop header",
    "subscript expression",
    "other",
)
_ARRAY_DECLARATION = re.compile(
    r"^\s*(?:(?:static|extern|const|constexpr|volatile|register)\s+)*"
    r"(?:(?:unsigned|signed|long|short)\s+)*"
    r"(?:void|bool|char|wchar_t|int|float|double|auto|size_t|"
    r"[A-Za-z_]\w*(?:::\w+)*(?:\s*<[^<>;=]+>)?)\s+"
    r"(?:[*&]\s*)?[A-Za-z_]\w*"
    r"(?:\s*,\s*(?:[*&]\s*)?[A-Za-z_]\w*)*\s*\[[^\]]+\]"
)
_NON_DECLARATION_START = re.compile(
    r"^\s*(?:return|cout|cerr|cin|for|while|if|else|switch|case|break|"
    r"continue|throw|delete|new)\b"
)
_DEFINE = re.compile(r"^\s*#\s*define\b")
_LOOP_HEADER = re.compile(r"\b(?:for|while)\s*\(")
_SUBSCRIPT = re.compile(r"\[[^\]]+\]")


def classify_line_type(line: str) -> str:
    """Classify a C++ source line using ordered syntax-light rules."""
    if not _NON_DECLARATION_START.search(line) and _ARRAY_DECLARATION.search(line):
        return "array declaration"
    if _DEFINE.search(line) or (
        re.search(r"\b(?:const|constexpr)\b", line) and "=" in line
    ):
        return "#define or constant"
    if _LOOP_HEADER.search(line):
        return "loop header"
    if _SUBSCRIPT.search(line):
        return "subscript expression"
    return "other"


def _line_text(code: str, line_number: int) -> str:
    """Return one normalized line, safely handling missing line numbers."""
    lines = code.splitlines()
    if line_number < 1 or line_number > len(lines):
        return "<line unavailable>"
    return lines[line_number - 1].strip()[:70]


def _parse_line_numbers(value: Any) -> list[int]:
    """Parse semicolon-separated line numbers."""
    if not str(value).strip():
        return []
    return [int(part) for part in str(value).split(";") if part.strip()]


def _target_original_lines(row: dict[str, Any]) -> list[int]:
    """Map normalized real targets back to fail-code original line numbers."""
    return [
        row["line_map"][target - 1]
        for target in row["normalized_targets"]
        if 1 <= target <= len(row["line_map"])
    ]


def run_diagnostic(
    predictions_path: Path = DEFAULT_PREDICTIONS,
    real_test_path: Path = REAL_TEST_PATH,
    dataset_path: Path = DATASET_PATH,
) -> None:
    """Print selected-row examples and line-type counts without saving files."""
    predictions = pd.read_csv(predictions_path, keep_default_na=False)
    real_predictions = predictions.loc[
        predictions["split"].astype(str).isin(("real", "real_test"))
    ]
    prediction_by_id = {
        str(row["id"]): row
        for row in real_predictions.to_dict(orient="records")
    }
    real_rows = prepare_real_rows(real_test_path)
    selected_real = [
        real_rows[index] for index in real_target_subset_indices(real_rows)
    ]

    print("Real rows with 1-3 normalized targets")
    print("| Row | Label | Target line text (normalized) | Model top-1 line text | Result |")
    print("|---:|---|---|---|---|")

    type_counts: Counter[str] = Counter()
    type_hits: Counter[str] = Counter()
    for row in selected_real:
        prediction = prediction_by_id.get(row["id"])
        if prediction is None:
            raise ValueError(f"missing saved prediction for {row['id']}")
        top_lines = _parse_line_numbers(prediction.get("top-3 predicted lines", ""))
        top1_original = top_lines[0] if top_lines else None
        target_original = _target_original_lines(row)
        target_texts = [
            _line_text(
                row["normalized_code"],
                row["normalized_targets"][index],
            )
            for index in range(len(row["normalized_targets"]))
        ]
        top1_normalized = None
        if top1_original in row["line_map"]:
            top1_normalized = row["line_map"].index(top1_original) + 1
        top1_text = (
            _line_text(row["normalized_code"], top1_normalized)
            if top1_normalized is not None
            else "<line unavailable>"
        )
        hit = top1_original in target_original
        row_number = int(row["id"].rsplit("_", 1)[1]) + 1
        print(
            f"| {row_number} | {row['category']} | "
            f"{' / '.join(target_texts)} | {top1_text} | "
            f"{'hit' if hit else 'miss'} |"
        )

        for normalized_target in row["normalized_targets"]:
            line = _line_text(row["normalized_code"], normalized_target)
            line_type = classify_line_type(line)
            type_counts[line_type] += 1
            original_target = row["line_map"][normalized_target - 1]
            if top1_original == original_target:
                type_hits[line_type] += 1

    print("\nReal target line types and model top-1 hit rates")
    print("| Type | Targets | Top-1 hits | Hit rate |")
    print("|---|---:|---:|---:|")
    for line_type in LINE_TYPES:
        count = type_counts[line_type]
        hits = type_hits[line_type]
        rate = f"{hits / count:.3f}" if count else "n/a"
        print(f"| {line_type} | {count} | {hits} | {rate} |")

    synthetic_test = [
        row for row in prepare_synthetic_rows(dataset_path)
        if row["split"] == "test" and row["target_normalized"] is not None
    ]
    synthetic_counts: Counter[str] = Counter()
    for row in synthetic_test:
        line = _line_text(row["normalized_code"], row["target_normalized"])
        synthetic_counts[classify_line_type(line)] += 1
    print("\nSynthetic test target line types")
    print("| Type | Targets |")
    print("|---|---:|")
    for line_type in LINE_TYPES:
        print(f"| {line_type} | {synthetic_counts[line_type]} |")


def main(argv: list[str] | None = None) -> int:
    """Print diagnostics for a saved localization predictions file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--real-test", type=Path, default=REAL_TEST_PATH)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    args = parser.parse_args(argv)
    run_diagnostic(args.predictions, args.real_test, args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
