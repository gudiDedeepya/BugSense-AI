"""Build a problem-split localization dataset from BugNet C++ pairs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import random
import re
from typing import Any, Iterable

import pandas as pd

from src.external.bugnet_pilot import (
    DATASET_CONFIG,
    DATASET_REPO,
)
from src.localization import extract_real_changed_lines, normalize_real_pair
from tools.localization_diagnostic import classify_line_type


REAL_TEST_PATH = Path("data/real_test/real_test_v1.csv")
OUTPUT_PATH = Path("data/external/bugnet/loc_train.csv")
OUTPUT_COLUMNS = (
    "problem_id",
    "split",
    "fail_code",
    "pass_code",
    "target_lines",
    "n_targets",
)
MAX_ROWS_SCANNED = 300_000
PROBLEM_ID_PATTERN = re.compile(r"p\d+", re.IGNORECASE)
SPLIT_ORDER = ("validation", "train", "test")
REJECTION_RULES = (
    "leakage",
    "identical_code",
    "no_targets",
    "more_than_3_targets",
    "cap_per_problem",
)


def _code_text(value: Any) -> str:
    """Convert dataset values to source text, treating nulls as empty code."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def normalize_problem_id(value: Any) -> str:
    """Canonicalize IDs such as ``cc_p01234-title`` and ``p01234`` alike."""
    identifier = str(value).strip().casefold()
    if identifier.startswith("cc_"):
        identifier = identifier[3:]
    match = PROBLEM_ID_PATTERN.search(identifier)
    return match.group(0).casefold() if match else identifier


def discover_bugnet_splits() -> tuple[list[str], dict[str, int | None]]:
    """Print Hugging Face config/split metadata, using repo files as fallback."""
    from datasets import get_dataset_config_names, get_dataset_split_names
    from huggingface_hub import HfApi

    configs: list[str] = []
    splits: list[str] = []
    try:
        configs = get_dataset_config_names(DATASET_REPO)
    except Exception as error:
        print(
            "datasets.get_dataset_config_names unavailable: "
            f"{type(error).__name__}: {error}"
        )
    try:
        splits = get_dataset_split_names(DATASET_REPO, DATASET_CONFIG)
    except Exception as error:
        print(
            "datasets.get_dataset_split_names unavailable: "
            f"{type(error).__name__}: {error}"
        )

    repo_info = HfApi().dataset_info(DATASET_REPO, files_metadata=True)
    file_sizes = {
        sibling.rfilename: getattr(sibling, "size", None)
        for sibling in repo_info.siblings
    }
    if not configs:
        configs = sorted(
            {
                name.rsplit("_", 1)[0]
                for name in file_sizes
                if name.endswith(".jsonl")
            }
        )
    cpp_prefix = f"{DATASET_CONFIG}_"
    fallback_splits = sorted(
        name[len(cpp_prefix) : -len(".jsonl")]
        for name in file_sizes
        if name.startswith(cpp_prefix) and name.endswith(".jsonl")
    )
    if not splits:
        splits = fallback_splits

    print(f"Available BugNet configs: {', '.join(configs) or 'unavailable'}")
    print(f"{DATASET_CONFIG} splits: {', '.join(splits) or 'unavailable'}")
    split_sizes = {
        split: file_sizes.get(f"{DATASET_CONFIG}_{split}.jsonl")
        for split in splits
    }
    print("C++ split file sizes:")
    for split in splits:
        size = split_sizes[split]
        size_text = f"{size:,} bytes" if size is not None else "unavailable"
        print(f"  {split}: {size_text}")
    return splits, split_sizes


def _stream_jsonl_split(split: str) -> Iterable[dict[str, Any]]:
    """Stream one Hugging Face split; fall back to HTTP JSONL streaming."""
    from datasets import load_dataset

    emitted = 0
    try:
        stream = load_dataset(
            DATASET_REPO,
            DATASET_CONFIG,
            split=split,
            streaming=True,
        )
        for row in stream:
            emitted += 1
            yield row
        return
    except Exception as error:
        if emitted:
            raise RuntimeError(
                f"BugNet streaming failed after {emitted} rows in {split}"
            ) from error
        print(
            f"datasets streaming unavailable for {split}: "
            f"{type(error).__name__}: {error}; streaming the JSONL file directly"
        )

    from huggingface_hub import hf_hub_url
    from urllib.request import urlopen

    filename = f"{DATASET_CONFIG}_{split}.jsonl"
    url = hf_hub_url(DATASET_REPO, filename=filename, repo_type="dataset")
    with urlopen(url, timeout=120) as response:
        for line in response:
            if line:
                yield json.loads(line)


def collect_localization_rows(
    pairs: Iterable[dict[str, Any]],
    real_test_rows: Iterable[dict[str, Any]],
    max_pairs: int = 3000,
    max_per_problem: int = 5,
    max_rows_scanned: int = MAX_ROWS_SCANNED,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream/filter pairs with per-problem reservoir sampling and rule counts."""
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    if max_per_problem < 1:
        raise ValueError("max_per_problem must be positive")
    if max_rows_scanned < 1:
        raise ValueError("max_rows_scanned must be positive")

    real_rows = list(real_test_rows)
    real_problem_ids = {
        normalize_problem_id(row.get("problem_id", ""))
        for row in real_rows
        if normalize_problem_id(row.get("problem_id", ""))
    }
    real_codes = {
        code
        for row in real_rows
        for code in (
            _code_text(row.get("fail_code")),
            _code_text(row.get("pass_code")),
        )
        if code
    }

    rng = random.Random(seed)
    selected_by_problem: dict[str, list[dict[str, Any]]] = {}
    eligible_by_problem: Counter[str] = Counter()
    problems_seen: set[str] = set()
    raw_id_examples: list[tuple[str, str]] = []
    seen_raw_ids: set[str] = set()
    rejected: Counter[str] = Counter()
    rows_scanned = 0
    selected_count = 0

    for pair in pairs:
        if rows_scanned >= max_rows_scanned or selected_count >= max_pairs:
            break
        rows_scanned += 1
        raw_problem_id = str(pair.get("problem_id", "")).strip()
        problem_id = normalize_problem_id(raw_problem_id)
        if problem_id:
            problems_seen.add(problem_id)
        if raw_problem_id and raw_problem_id not in seen_raw_ids:
            seen_raw_ids.add(raw_problem_id)
            if len(raw_id_examples) < 10:
                raw_id_examples.append((raw_problem_id, problem_id))

        fail_code = _code_text(pair.get("fail"))
        pass_code = _code_text(pair.get("pass"))
        if not problem_id or problem_id in real_problem_ids:
            rejected["leakage"] += 1
            continue
        if fail_code in real_codes or pass_code in real_codes:
            rejected["identical_code"] += 1
            continue

        normalized_fail, normalized_pass, _line_map = normalize_real_pair(
            fail_code, pass_code
        )
        target_lines = extract_real_changed_lines(
            normalized_fail, normalized_pass
        )
        if not target_lines:
            rejected["no_targets"] += 1
            continue
        if len(target_lines) > 3:
            rejected["more_than_3_targets"] += 1
            continue

        eligible_by_problem[problem_id] += 1
        if eligible_by_problem[problem_id] > max_per_problem:
            rejected["cap_per_problem"] += 1
            reservoir_index = rng.randrange(eligible_by_problem[problem_id])
            if reservoir_index < max_per_problem:
                selected_by_problem[problem_id][reservoir_index] = {
                    "problem_id": problem_id,
                    "fail_code": normalized_fail,
                    "pass_code": normalized_pass,
                    "target_lines": target_lines,
                    "n_targets": len(target_lines),
                }
            continue

        selected_by_problem.setdefault(problem_id, []).append(
            {
                "problem_id": problem_id,
                "fail_code": normalized_fail,
                "pass_code": normalized_pass,
                "target_lines": target_lines,
                "n_targets": len(target_lines),
            }
        )
        selected_count += 1

    selected_problems = list(selected_by_problem)
    split_order = sorted(selected_problems)
    random.Random(seed).shuffle(split_order)
    train_count = (
        min(
            len(split_order) - 1,
            max(1, int(len(split_order) * 0.85)),
        )
        if len(split_order) >= 2
        else len(split_order)
    )
    train_problems = set(split_order[:train_count])

    rows = []
    for problem_id in selected_problems:
        split = "train" if problem_id in train_problems else "val"
        for pair in selected_by_problem[problem_id]:
            rows.append(
                {
                    **pair,
                    "split": split,
                    "target_lines": ";".join(
                        str(line) for line in pair["target_lines"]
                    ),
                }
            )

    stats = {
        "rows_scanned": rows_scanned,
        "problems_seen": len(problems_seen),
        "problem_id_examples": raw_id_examples,
        "rejected": {
            rule: rejected[rule] for rule in REJECTION_RULES
        },
        "rejection_fractions": {
            rule: rejected[rule] / rows_scanned if rows_scanned else 0.0
            for rule in REJECTION_RULES
        },
    }
    return rows, stats


def build_localization_rows(
    pairs: Iterable[dict[str, Any]],
    real_test_rows: Iterable[dict[str, Any]],
    max_pairs: int = 3000,
    max_per_problem: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Filter BugNet pairs, cap sampling, and assign problem-level splits."""
    rows, _stats = collect_localization_rows(
        pairs,
        real_test_rows,
        max_pairs=max_pairs,
        max_per_problem=max_per_problem,
        seed=seed,
    )
    return rows


def localization_statistics(
    rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize split sizes, targets, line types, and program lengths."""
    records = list(rows)
    pair_counts: Counter[str] = Counter(row["split"] for row in records)
    problem_sets: dict[str, set[str]] = {"train": set(), "val": set()}
    target_counts: Counter[int] = Counter()
    line_type_counts: Counter[str] = Counter()
    line_count_total = 0
    program_count = 0
    for row in records:
        problem_sets[row["split"]].add(str(row["problem_id"]))
        target_lines = [
            int(value)
            for value in str(row["target_lines"]).split(";")
            if value.strip()
        ]
        target_counts[len(target_lines)] += 1
        fail_lines = str(row["fail_code"]).splitlines()
        pass_lines = str(row["pass_code"]).splitlines()
        line_count_total += len(fail_lines) + len(pass_lines)
        program_count += 2
        for target in target_lines:
            if 1 <= target <= len(fail_lines):
                line_type_counts[classify_line_type(fail_lines[target - 1])] += 1

    return {
        "pair_counts": dict(pair_counts),
        "problem_counts": {
            split: len(problems) for split, problems in problem_sets.items()
        },
        "target_counts": dict(sorted(target_counts.items())),
        "line_type_counts": {
            line_type: line_type_counts[line_type]
            for line_type in (
                "array declaration",
                "#define or constant",
                "loop header",
                "subscript expression",
                "other",
            )
        },
        "average_lines_per_program": (
            line_count_total / program_count if program_count else 0.0
        ),
    }


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write normalized localization examples as a UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row[column] for column in OUTPUT_COLUMNS}
            for row in rows
        )


def print_statistics(
    stats: dict[str, Any],
    collection_stats: dict[str, Any] | None = None,
) -> None:
    """Print the requested dataset summary and streaming rejection rates."""
    print("| Split | Pairs | Problems |")
    print("|---|---:|---:|")
    for split in ("train", "val"):
        print(
            f"| {split} | {stats['pair_counts'].get(split, 0)} | "
            f"{stats['problem_counts'].get(split, 0)} |"
        )
    print("\nTarget count distribution:")
    for count, amount in stats["target_counts"].items():
        print(f"{count}: {amount}")
    print("\nTarget line types:")
    for line_type, amount in stats["line_type_counts"].items():
        print(f"{line_type}: {amount}")
    print(
        "\nAverage lines per program: "
        f"{stats['average_lines_per_program']:.2f}"
    )
    if collection_stats is None:
        return
    print(f"\nRows scanned: {collection_stats['rows_scanned']:,}")
    print(f"Problems seen: {collection_stats['problems_seen']:,}")
    print("Problem ID examples (BugNet raw -> normalized):")
    for raw_id, normalized_id in collection_stats["problem_id_examples"]:
        print(f"  {raw_id} -> {normalized_id}")
    if not collection_stats["problem_id_examples"]:
        print("  none")
    print("Rejected rows by rule:")
    denominator = collection_stats["rows_scanned"]
    for rule in REJECTION_RULES:
        count = collection_stats["rejected"][rule]
        fraction = collection_stats["rejection_fractions"][rule]
        print(f"  {rule}: {count:,} ({fraction:.2%} of {denominator:,})")


def make_dataset(
    real_test_path: Path = REAL_TEST_PATH,
    output_path: Path = OUTPUT_PATH,
    max_pairs: int = 3000,
    max_per_problem: int = 5,
    max_rows_scanned: int = MAX_ROWS_SCANNED,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Load BugNet and write the filtered localization training CSV."""
    real_test = pd.read_csv(real_test_path, keep_default_na=False)
    required = {"problem_id", "fail_code", "pass_code"}
    missing = required - set(real_test.columns)
    if missing:
        raise ValueError(
            "real-test CSV is missing columns: " + ", ".join(sorted(missing))
        )
    real_rows = real_test.to_dict(orient="records")
    real_id_examples = []
    seen_real_ids: set[str] = set()
    for row in real_rows:
        raw_id = str(row.get("problem_id", "")).strip()
        normalized_id = normalize_problem_id(raw_id)
        if raw_id and raw_id not in seen_real_ids:
            real_id_examples.append((raw_id, normalized_id))
            seen_real_ids.add(raw_id)
        if len(real_id_examples) >= 10:
            break
    print("Problem ID examples (real_test raw -> normalized):")
    for raw_id, normalized_id in real_id_examples:
        print(f"  {raw_id} -> {normalized_id}")
    if not real_id_examples:
        print("  none")

    splits, _split_sizes = discover_bugnet_splits()
    ordered_splits = [
        split for split in SPLIT_ORDER if split in splits
    ]
    if not ordered_splits:
        raise RuntimeError(f"no splits found for BugNet config {DATASET_CONFIG}")

    def pair_stream() -> Iterable[dict[str, Any]]:
        for split in ordered_splits:
            print(f"Streaming BugNet split: {split}")
            yield from _stream_jsonl_split(split)

    rows, collection_stats = collect_localization_rows(
        pair_stream(),
        real_rows,
        max_pairs=max_pairs,
        max_per_problem=max_per_problem,
        max_rows_scanned=max_rows_scanned,
        seed=seed,
    )
    _write_rows(output_path, rows)
    print(
        f"Loaded {DATASET_REPO} ({DATASET_CONFIG}); "
        f"wrote {len(rows)} pairs to {output_path}"
    )
    print_statistics(localization_statistics(rows), collection_stats)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build the BugNet localization dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--real-test", type=Path, default=REAL_TEST_PATH)
    parser.add_argument("--max-pairs", type=int, default=3000)
    parser.add_argument("--max-per-problem", type=int, default=5)
    parser.add_argument("--max-rows-scanned", type=int, default=MAX_ROWS_SCANNED)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (
        args.max_pairs < 1
        or args.max_per_problem < 1
        or args.max_rows_scanned < 1
    ):
        parser.error("pair, per-problem, and scan limits must be positive")
    make_dataset(
        real_test_path=args.real_test,
        output_path=args.out,
        max_pairs=args.max_pairs,
        max_per_problem=args.max_per_problem,
        max_rows_scanned=args.max_rows_scanned,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
