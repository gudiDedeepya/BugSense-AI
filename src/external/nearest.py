"""Find the nearest verified correct solution for each incorrect submission."""

import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence


_TOKEN_PATTERN = re.compile(
    r"(?P<comment>//[^\r\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<token>"
    r"(?:u8|u|U|L)?\"(?:\\.|[^\"\\])*\""
    r"|(?:u8|u|U|L)?'(?:\\.|[^'\\])*'"
    r"|[A-Za-z_]\w*"
    r"|(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[uUlLfF]*)"
    r"|<=>|>>=|<<=|->\*|\.\.\.|::|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\|"
    r"|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\*\*|[^\s])"
)


def tokenize_cpp(source: str) -> list[tuple[str, int]]:
    """Return C++ tokens with source line numbers, omitting comments."""
    tokens: list[tuple[str, int]] = []
    line_number = 1
    previous_end = 0
    for match in _TOKEN_PATTERN.finditer(source):
        line_number += source.count("\n", previous_end, match.start())
        token = match.group("token")
        if token is not None:
            tokens.append((token, line_number))
        line_number += match.group(0).count("\n")
        previous_end = match.end()
    return tokens


def diff_size(old_tokens: Sequence[str], new_tokens: Sequence[str]) -> int:
    """Count inserted, deleted, and replaced tokens from SequenceMatcher opcodes."""
    size = 0
    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens)
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "delete":
            size += old_end - old_start
        elif operation == "insert":
            size += new_end - new_start
        elif operation == "replace":
            size += max(old_end - old_start, new_end - new_start)
    return size


def _changed_token_pairs(
    old_tokens: Sequence[tuple[str, int]],
    new_tokens: Sequence[tuple[str, int]],
) -> list[dict[str, Any]]:
    """Describe changed old/new tokens and their respective source lines."""
    old_values = [token for token, _line in old_tokens]
    new_values = [token for token, _line in new_tokens]
    pairs: list[dict[str, Any]] = []
    matcher = difflib.SequenceMatcher(None, old_values, new_values)
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        old_block = old_tokens[old_start:old_end]
        new_block = new_tokens[new_start:new_end]
        paired_count = min(len(old_block), len(new_block))
        for index in range(paired_count):
            old_token, old_line = old_block[index]
            new_token, new_line = new_block[index]
            pairs.append(
                {
                    "old": old_token,
                    "old_line": old_line,
                    "new": new_token,
                    "new_line": new_line,
                }
            )
        for old_token, old_line in old_block[paired_count:]:
            pairs.append(
                {
                    "old": old_token,
                    "old_line": old_line,
                    "new": None,
                    "new_line": None,
                }
            )
        for new_token, new_line in new_block[paired_count:]:
            pairs.append(
                {
                    "old": None,
                    "old_line": None,
                    "new": new_token,
                    "new_line": new_line,
                }
            )
    return pairs


def _correct_sort_key(path: Path) -> tuple[int, str]:
    """Sort numbered correct source files by their numeric suffix."""
    match = re.search(r"correct_(\d+)\.cpp$", path.name)
    return (int(match.group(1)) if match else 0, path.name)


def _bucket(diff: int) -> str:
    """Map a minimum token difference to a histogram bucket."""
    if diff <= 3:
        return str(diff)
    if diff <= 5:
        return "4-5"
    if diff <= 10:
        return "6-10"
    if diff <= 30:
        return "11-30"
    return "31+"


def _relative_path(path: Path, project_root: Path) -> str:
    """Format a path relative to the repository root."""
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _format_change(change: dict[str, Any]) -> str:
    """Format one token change with old and new line numbers."""
    old_token = change["old"] if change["old"] is not None else "<insert>"
    new_token = change["new"] if change["new"] is not None else "<delete>"
    old_location = (
        f"L{change['old_line']}" if change["old_line"] is not None else "-"
    )
    new_location = (
        f"L{change['new_line']}" if change["new_line"] is not None else "-"
    )
    return f"{old_token}@{old_location} -> {new_token}@{new_location}"


def find_nearest(output_root: Path) -> dict[str, Any]:
    """Write nearest-solution records and print their histogram and examples."""
    project_root = Path(__file__).resolve().parents[2]
    verified_path = output_root / "verified.jsonl"
    if not verified_path.is_file():
        raise FileNotFoundError(f"verified wrong-solution list not found: {verified_path}")

    records = [
        json.loads(line)
        for line in verified_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    correct_by_problem: dict[str, list[Path]] = {}
    for problem_dir in output_root.iterdir():
        if problem_dir.is_dir():
            correct_by_problem[problem_dir.name] = sorted(
                problem_dir.glob("correct_*.cpp"), key=_correct_sort_key
            )

    nearest_records: list[dict[str, Any]] = []
    for record in records:
        problem_slug = str(record["problem_slug"])
        correct_paths = correct_by_problem.get(problem_slug, [])
        if not correct_paths:
            raise FileNotFoundError(
                f"no verified correct solutions for problem {problem_slug}"
            )

        wrong_path = Path(str(record["path"]))
        if not wrong_path.is_absolute():
            wrong_path = project_root / wrong_path
        wrong_tokens = tokenize_cpp(wrong_path.read_text(encoding="utf-8"))
        wrong_values = [token for token, _line in wrong_tokens]
        best_path: Path | None = None
        best_tokens: list[tuple[str, int]] = []
        best_size: int | None = None
        for correct_path in correct_paths:
            correct_tokens = tokenize_cpp(correct_path.read_text(encoding="utf-8"))
            correct_values = [token for token, _line in correct_tokens]
            candidate_size = diff_size(correct_values, wrong_values)
            if best_size is None or candidate_size < best_size:
                best_path = correct_path
                best_tokens = correct_tokens
                best_size = candidate_size
        if best_path is None or best_size is None:
            raise RuntimeError(
                f"unable to compare correct solutions for {problem_slug}"
            )
        nearest_records.append(
            {
                "problem_slug": problem_slug,
                "path": str(record["path"]),
                "verdict": record.get("verdict"),
                "diff_size": best_size,
                "correct_path": _relative_path(best_path, project_root),
                "changed_tokens": _changed_token_pairs(best_tokens, wrong_tokens),
            }
        )

    nearest_path = output_root / "nearest.jsonl"
    nearest_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in nearest_records
        ),
        encoding="utf-8",
    )
    buckets = ("0", "1", "2", "3", "4-5", "6-10", "11-30", "31+")
    histogram: Counter[str] = Counter({bucket: 0 for bucket in buckets})
    for record in nearest_records:
        histogram[_bucket(record["diff_size"])] += 1

    _print_histogram(histogram, nearest_records, nearest_path)
    return {
        "nearest_path": nearest_path,
        "histogram": histogram,
        "records": nearest_records,
    }


def _print_histogram(
    histogram: Counter[str],
    records: list[dict[str, Any]],
    nearest_path: Path,
) -> None:
    """Print the fixed-size histogram and up to ten low-distance examples."""
    buckets = ("0", "1", "2", "3", "4-5", "6-10", "11-30", "31+")
    print("Minimum token diff histogram")
    print("Bucket | Count")
    print("-------|------")
    for bucket in buckets:
        print(f"{bucket} | {histogram[bucket]}")

    examples = [record for record in records if record["diff_size"] <= 5]
    examples = random.sample(examples, min(10, len(examples)))
    print(f"\nRandom examples with diff size <= 5: {len(examples)}")
    for index, record in enumerate(examples, start=1):
        print(
            f"{index}. {record['problem_slug']} | {record['path']} -> "
            f"{record['correct_path']} | diff={record['diff_size']}"
        )
        changes = record["changed_tokens"] or []
        if changes:
            for change in changes:
                print(f"   {_format_change(change)}")
        else:
            print("   (no changed tokens)")
    print(f"\nNearest-solution records: {nearest_path.as_posix()}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and generate nearest-correct-solution annotations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/external/cc"))
    args = parser.parse_args(argv)
    find_nearest(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
