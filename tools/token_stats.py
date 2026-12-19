"""Report UniXcoder token lengths before and after C++ normalization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import normalize_code


TOKENIZER_NAME = "microsoft/unixcoder-base"
DATASET_PATH = Path("data/dataset.csv")
PERCENTILES = (50, 75, 90, 95, 99)
TOKEN_LIMITS = (512, 1024)


def _token_length(tokenizer, code: str) -> int:
    """Count model tokens including the tokenizer's special tokens."""
    return len(tokenizer.encode(code, add_special_tokens=True))


def _line_token_position(tokenizer, code: str, line_number: int) -> int | None:
    """Return the 1-based token position of a source line's first token."""
    lines = code.splitlines(keepends=True)
    if line_number < 1 or line_number > len(lines):
        return None
    start = sum(len(line) for line in lines[: line_number - 1])
    end = start + len(lines[line_number - 1].rstrip("\r\n"))
    if start == end:
        return None
    encoding = tokenizer(
        code,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    for index, (token_start, token_end) in enumerate(encoding["offset_mapping"], 1):
        if token_start < end and token_end > start:
            return index
    return None


def _percentile_table(
    before: list[int], after: list[int]
) -> list[list[str | int]]:
    """Format token length percentiles and context-window overflow shares."""
    rows: list[list[str | int]] = []
    for percentile in PERCENTILES:
        rows.append(
            [
                f"p{percentile}",
                int(np.percentile(before, percentile)),
                int(np.percentile(after, percentile)),
                "",
                "",
            ]
        )
    for limit in TOKEN_LIMITS:
        rows.append(
            [
                f"share > {limit}",
                "",
                "",
                f"{sum(length > limit for length in before) / len(before):.2%}",
                f"{sum(length > limit for length in after) / len(after):.2%}",
            ]
        )
    return rows


def run_token_stats(dataset_path: Path = DATASET_PATH) -> str:
    """Compute token and changed-line position statistics for a dataset CSV."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"dataset not found: {dataset_path}")
    frame = pd.read_csv(dataset_path, keep_default_na=False)
    required = {"code", "line"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing columns: " + ", ".join(sorted(missing)))

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("UniXcoder fast tokenizer is required for offset mapping")

    before_lengths: list[int] = []
    after_lengths: list[int] = []
    line_positions: list[int] = []
    mapped_line_count = 0
    for row in frame.itertuples(index=False):
        code = str(row.code)
        normalized, line_map = normalize_code(code)
        before_lengths.append(_token_length(tokenizer, code))
        after_lengths.append(_token_length(tokenizer, normalized))

        try:
            original_line = int(row.line)
        except (TypeError, ValueError):
            continue
        try:
            normalized_line = line_map.index(original_line) + 1
        except ValueError:
            continue
        position = _line_token_position(tokenizer, normalized, normalized_line)
        if position is not None:
            mapped_line_count += 1
            line_positions.append(position)

    token_rows = _percentile_table(before_lengths, after_lengths)
    lines = [
        f"# UniXcoder token statistics ({len(frame)} dataset rows)",
        "",
        f"Tokenizer: `{TOKENIZER_NAME}`. Lengths and changed-line positions include special tokens; changed-line position is the first ordinary token overlapping the mapped line. Its denominator is {mapped_line_count} rows with a surviving, tokenized changed line.",
        "",
        "| Measure | Before | After | Before share | After share |",
        "|---|---:|---:|---:|---:|",
    ]
    for measure, before, after, before_share, after_share in token_rows:
        lines.append(
            f"| {measure} | {before} | {after} | {before_share} | {after_share} |"
        )
    lines.extend(
        [
            "",
            f"Changed lines beyond token 512: {sum(position > 512 for position in line_positions) / mapped_line_count:.2%} ({sum(position > 512 for position in line_positions)}/{mapped_line_count}).",
            f"Changed lines beyond token 1024: {sum(position > 1024 for position in line_positions) / mapped_line_count:.2%} ({sum(position > 1024 for position in line_positions)}/{mapped_line_count}).",
            f"Rows whose labelled line was removed or had no token: {len(frame) - mapped_line_count}.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Print token statistics for data/dataset.csv."""
    report = run_token_stats()
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
