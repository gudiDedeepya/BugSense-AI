"""Build a prioritized, human-labelable review sheet from verified mutants."""

import argparse
import csv
import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from src.external.nearest import tokenize_cpp
from src.runner import compile_cpp, retry_io, retry_temporary_directory, run_exe


_CATEGORIES = (
    "off_by_one",
    "array_indexing",
    "wrong_operator",
    "wrong_variable",
    "integer_overflow",
    "missing_reset",
    "other",
)
_BUGNET_PILOT = Path("data/external/bugnet/pilot_all.csv")
_BUGNET_LABELED = Path("data/external/bugnet/review_labeled_bugnet_v1.csv")
_BUGNET_REVIEW_V2 = Path("data/external/bugnet/review_sheet_v2.csv")
_BUGNET_REVIEW_COLUMNS = (
    "problem_id",
    "fail_line",
    "pass_line",
    "diff_tokens",
    "auto_suggestion",
    "label",
    "notes",
)
_RELATIONAL = {"<", "<=", ">", ">="}
_OPERATOR_PAIRS = {
    "&&": "||",
    "||": "&&",
    "==": "!=",
    "!=": "==",
    "+": "-",
    "-": "+",
    "*": "/",
    "/": "*",
    "+=": "-=",
    "-=": "+=",
    "max": "min",
    "min": "max",
}
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*\Z")
_NUMBER = re.compile(
    r"(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[uUlLfF]*)\Z"
)
_KEYWORDS = {
    "alignas", "alignof", "asm", "auto", "bool", "break", "case", "catch",
    "char", "class", "const", "constexpr", "continue", "default", "delete",
    "do", "double", "else", "enum", "explicit", "extern", "false", "float",
    "for", "friend", "goto", "if", "inline", "int", "long", "mutable",
    "namespace", "new", "noexcept", "nullptr", "operator", "private",
    "protected", "public", "register", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "template", "this", "thread_local", "throw",
    "true", "try", "typedef", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "while",
}
_CAST_LONG_LONG = ["(", "long", "long", ")"]


def _opcodes(
    old_tokens: Sequence[str], new_tokens: Sequence[str]
) -> list[tuple[str, int, int, int, int]]:
    """Return SequenceMatcher's edit operations between token streams."""
    return difflib.SequenceMatcher(None, old_tokens, new_tokens).get_opcodes()


def _contains_sequence(tokens: Sequence[str], sequence: Sequence[str]) -> bool:
    """Check whether a token sequence occurs contiguously."""
    width = len(sequence)
    return any(
        list(tokens[index : index + width]) == list(sequence)
        for index in range(len(tokens) - width + 1)
    )


def _is_identifier(token: str) -> bool:
    """Return whether a token is a non-keyword C++ identifier."""
    return bool(_IDENTIFIER.fullmatch(token)) and token not in _KEYWORDS


def _inside_square_brackets(tokens: Sequence[str], position: int) -> bool:
    """Return whether a token position is nested inside array subscripts."""
    depth = 0
    for token in tokens[:position]:
        if token == "[":
            depth += 1
        elif token == "]" and depth:
            depth -= 1
    return depth > 0


def _inside_for_header(tokens: Sequence[str], position: int) -> bool:
    """Return whether a token position lies inside a for-loop header."""
    for start, token in enumerate(tokens[:position]):
        if token != "for":
            continue
        opening = next(
            (index for index in range(start + 1, len(tokens)) if tokens[index] == "("),
            None,
        )
        if opening is None or opening >= position:
            continue
        depth = 0
        for index in range(opening, len(tokens)):
            if tokens[index] == "(":
                depth += 1
            elif tokens[index] == ")":
                depth -= 1
                if depth == 0:
                    if position < index:
                        return True
                    break
    return False


def _near_loop_or_index(tokens: Sequence[str], position: int) -> bool:
    """Identify a +1/-1 edit in an index or a loop header."""
    return _inside_square_brackets(tokens, position) or _inside_for_header(
        tokens, position
    )


def _added_or_removed_one_is_off_by_one(
    old_tokens: Sequence[str],
    new_tokens: Sequence[str],
    changes: Sequence[tuple[str, int, int, int, int]],
) -> bool:
    """Recognize a +1/-1 expression added or removed near an index or loop."""
    for operation, old_start, old_end, new_start, new_end in changes:
        old_block = list(old_tokens[old_start:old_end])
        new_block = list(new_tokens[new_start:new_end])
        if operation in {"insert", "replace"}:
            for sign in ("+", "-"):
                if _contains_sequence(new_block, [sign, "1"]):
                    position = new_start + new_block.index(sign)
                    if _near_loop_or_index(new_tokens, position):
                        return True
        if operation in {"delete", "replace"}:
            for sign in ("+", "-"):
                if _contains_sequence(old_block, [sign, "1"]):
                    position = old_start + old_block.index(sign)
                    if _near_loop_or_index(old_tokens, position):
                        return True
    return False


def _inside_vector_size(tokens: Sequence[str], position: int) -> bool:
    """Recognize numeric arguments used to size a vector or resize a container."""
    for opening in range(position - 1, -1, -1):
        if tokens[opening] != "(":
            continue
        nearby = tokens[max(0, opening - 16) : opening]
        if "vector" in nearby or "resize" in nearby:
            return True
    return False


def _is_array_size_or_index(tokens: Sequence[str], position: int) -> bool:
    """Check whether a changed numeric token appears in an index or size."""
    return _inside_square_brackets(tokens, position) or _inside_vector_size(
        tokens, position
    )


def _changed_token_count(
    changes: Sequence[tuple[str, int, int, int, int]],
) -> int:
    """Count inserted, deleted, and replaced tokens in non-equal opcodes."""
    count = 0
    for operation, old_start, old_end, new_start, new_end in changes:
        old_count = old_end - old_start
        new_count = new_end - new_start
        count += max(old_count, new_count) if operation == "replace" else old_count + new_count
    return count


def _is_relational_swap(
    old_tokens: Sequence[str],
    new_tokens: Sequence[str],
    changes: Sequence[tuple[str, int, int, int, int]],
) -> bool:
    """Check whether a token replacement swaps relational operators."""
    return any(
        operation == "replace"
        and old_end - old_start == 1
        and new_end - new_start == 1
        and old_tokens[old_start] in _RELATIONAL
        and new_tokens[new_start] in _RELATIONAL
        for operation, old_start, old_end, new_start, new_end in changes
    )


def _is_one_identifier_replacement(
    old_tokens: Sequence[str],
    new_tokens: Sequence[str],
    changes: Sequence[tuple[str, int, int, int, int]],
) -> bool:
    """Require one identifier substitution and at most two changed tokens."""
    if _changed_token_count(changes) not in {1, 2}:
        return False
    identifier_replacements = 0
    for operation, old_start, old_end, new_start, new_end in changes:
        if operation != "replace":
            continue
        old_block = old_tokens[old_start:old_end]
        new_block = new_tokens[new_start:new_end]
        paired_count = min(len(old_block), len(new_block))
        identifier_replacements += sum(
            _is_identifier(old_block[index])
            and _is_identifier(new_block[index])
            and old_block[index] != new_block[index]
            for index in range(paired_count)
        )
    return identifier_replacements == 1


def _is_precise_array_indexing_change(
    old_tokens: Sequence[str],
    new_tokens: Sequence[str],
    changes: Sequence[tuple[str, int, int, int, int]],
) -> bool:
    """Require one changed numeric token that is used as a size or index."""
    if _changed_token_count(changes) != 1 or len(changes) != 1:
        return False
    operation, old_start, old_end, new_start, new_end = changes[0]
    if (
        operation != "replace"
        or old_end - old_start != 1
        or new_end - new_start != 1
    ):
        return False
    old_number = old_tokens[old_start]
    new_number = new_tokens[new_start]
    return (
        _NUMBER.fullmatch(old_number) is not None
        and _NUMBER.fullmatch(new_number) is not None
        and (
            _is_array_size_or_index(old_tokens, old_start)
            or _is_array_size_or_index(new_tokens, new_start)
        )
    )


def _cast_ranges(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Return token ranges occupied by explicit long long casts."""
    return [
        (index, index + len(_CAST_LONG_LONG))
        for index in range(len(tokens) - len(_CAST_LONG_LONG) + 1)
        if list(tokens[index : index + len(_CAST_LONG_LONG)]) == _CAST_LONG_LONG
    ]


def _is_precise_integer_overflow_change(
    old_tokens: Sequence[str],
    new_tokens: Sequence[str],
    changes: Sequence[tuple[str, int, int, int, int]],
) -> bool:
    """Recognize only explicit int/long long type or cast edits."""
    for operation, old_start, old_end, new_start, new_end in changes:
        old_block = list(old_tokens[old_start:old_end])
        new_block = list(new_tokens[new_start:new_end])
        if old_block == ["int"] and new_block == ["long", "long"]:
            return True
        if old_block == ["long", "long"] and new_block == ["int"]:
            return True

    old_casts = _cast_ranges(old_tokens)
    new_casts = _cast_ranges(new_tokens)
    if len(old_casts) == len(new_casts):
        return False
    for operation, old_start, old_end, new_start, new_end in changes:
        if any(old_start < cast_end and old_end > cast_start for cast_start, cast_end in old_casts):
            return True
        if any(new_start < cast_end and new_end > cast_start for cast_start, cast_end in new_casts):
            return True
    return False


def _statement_bounds(
    tokens: Sequence[str], start: int, end: int
) -> tuple[int, int]:
    """Find the semicolon- or brace-delimited statement around an edit."""
    boundaries = {";", "{", "}"}
    left = start
    while left > 0 and tokens[left - 1] not in boundaries:
        left -= 1
    right = end
    while right < len(tokens) and tokens[right] not in boundaries:
        right += 1
    if right < len(tokens) and tokens[right] == ";":
        right += 1
    return left, right


def _is_reset_statement(
    tokens: Sequence[str], start: int, end: int
) -> bool:
    """Recognize a reset call or zero assignment touched by the edit."""
    if sum(token in {";", "{", "}"} for token in tokens[start:end]) > 1:
        return False
    left, right = _statement_bounds(tokens, start, end)
    statement = tokens[left:right]
    changed_start = max(0, start - left)
    changed_end = min(len(statement), end - left)

    reset_calls = {"clear", "fill", "memset", "resize", "assign"}
    for index, token in enumerate(statement[:-1]):
        if token not in reset_calls or statement[index + 1] != "(":
            continue
        depth = 0
        closing = None
        for position in range(index + 1, len(statement)):
            if statement[position] == "(":
                depth += 1
            elif statement[position] == ")":
                depth -= 1
                if depth == 0:
                    closing = position
                    break
        if closing is None or (
            changed_start >= closing + 1 or changed_end <= index
        ):
            continue
        if token != "clear" or closing == index + 2:
            return True

    for index, token in enumerate(statement[:-1]):
        if token != "=" or statement[index + 1] != "0":
            continue
        has_variable_target = index > 0 and (
            _is_identifier(statement[index - 1]) or statement[index - 1] == "]"
        )
        edit_changes_assignment = (
            changed_start <= index
            and changed_end > index + 1
            and "=" in statement[changed_start:changed_end]
            and "0" in statement[changed_start:changed_end]
        )
        declaration_prefixes = {
            "auto",
            "bool",
            "char",
            "double",
            "float",
            "int",
            "long",
            "short",
            "signed",
            "unsigned",
        }
        is_declaration = bool(statement) and statement[0] in declaration_prefixes
        if has_variable_target and edit_changes_assignment and not is_declaration:
            return True
    return False


def auto_suggestion(old_tokens: Sequence[str], new_tokens: Sequence[str]) -> str:
    """Apply the review-sheet heuristic rules in priority order."""
    changes = [
        opcode
        for opcode in _opcodes(old_tokens, new_tokens)
        if opcode[0] != "equal"
    ]
    off_by_one_signal = _is_relational_swap(
        old_tokens, new_tokens, changes
    ) or _added_or_removed_one_is_off_by_one(old_tokens, new_tokens, changes)
    if off_by_one_signal:
        return (
            "off_by_one"
            if _changed_token_count(changes) <= 3
            else "other"
        )

    if (
        len(changes) == 1
        and changes[0][0] == "replace"
        and changes[0][2] - changes[0][1] == 1
        and changes[0][4] - changes[0][3] == 1
        and _OPERATOR_PAIRS.get(old_tokens[changes[0][1]])
        == new_tokens[changes[0][3]]
    ):
        return "wrong_operator"

    if _is_precise_integer_overflow_change(old_tokens, new_tokens, changes):
        return "integer_overflow"

    if _is_one_identifier_replacement(old_tokens, new_tokens, changes):
        return "wrong_variable"

    if _is_precise_array_indexing_change(old_tokens, new_tokens, changes):
        return "array_indexing"

    for operation, old_start, old_end, new_start, new_end in changes:
        if operation in {"delete", "replace"} and _is_reset_statement(
            old_tokens, old_start, old_end
        ):
            return "missing_reset"
        if operation in {"insert", "replace"} and _is_reset_statement(
            new_tokens, new_start, new_end
        ):
            return "missing_reset"
    return "other"


def _path_key(value: str) -> str:
    """Normalize source paths for joining nearest and verified JSONL rows."""
    return value.replace("\\", "/").casefold()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON objects from a newline-delimited JSON file."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _select_rows(
    nearest_rows: list[dict[str, Any]],
    maximum: int = 80,
    per_problem: int = 3,
    maximum_diff: int = 40,
) -> list[dict[str, Any]]:
    """Select the smallest diffs, capped per problem and overall."""
    ordered = sorted(
        (row for row in nearest_rows if int(row["diff_size"]) <= maximum_diff),
        key=lambda row: (
            int(row["diff_size"]),
            str(row["problem_slug"]),
            str(row["path"]),
        ),
    )
    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in ordered:
        slug = str(row["problem_slug"])
        if counts[slug] >= per_problem:
            continue
        selected.append(row)
        counts[slug] += 1
        if len(selected) == maximum:
            break
    return selected


def _format_diff_tokens(changes: Sequence[dict[str, Any]]) -> str:
    """Format changed token pairs and line numbers for a CSV cell."""
    formatted = []
    for change in changes:
        old = change["old"] if change["old"] is not None else "<insert>"
        new = change["new"] if change["new"] is not None else "<delete>"
        old_line = (
            f"L{change['old_line']}" if change["old_line"] is not None else "-"
        )
        new_line = (
            f"L{change['new_line']}" if change["new_line"] is not None else "-"
        )
        formatted.append(f"{old}@{old_line} -> {new}@{new_line}")
    return "; ".join(formatted)


def _run_wrong_solution(
    source_path: Path, input_text: str
) -> str:
    """Compile and rerun a selected wrong solution on its first failing input."""
    with retry_temporary_directory(prefix="review_sheet_") as temporary_directory:
        executable = Path(temporary_directory) / "wrong.exe"
        compiled, message = retry_io(lambda: compile_cpp(source_path, executable))
        if not compiled:
            raise RuntimeError(
                f"could not recompile {source_path}: "
                f"{next(iter(message.splitlines()), 'compiler error')}"
            )
        _status, output = run_exe(executable, input_text, timeout=2.0)
        return output


def make_review_sheet(output_root: Path) -> list[dict[str, str]]:
    """Build and write the selected, rerun-verified review sheet."""
    project_root = Path(__file__).resolve().parents[2]
    nearest_rows = _read_jsonl(output_root / "nearest.jsonl")
    verified_rows = _read_jsonl(output_root / "verified.jsonl")
    verified_by_path = {
        _path_key(str(row["path"])): row for row in verified_rows
    }
    selected = _select_rows(nearest_rows)
    columns = [
        "problem_slug",
        "wrong_path",
        "nearest_correct_path",
        "diff_size",
        "diff_tokens",
        "first_failing_test_input",
        "expected_output",
        "actual_output",
        "auto_suggestion",
        "label",
        "notes",
    ]
    review_rows: list[dict[str, str]] = []
    for nearest in selected:
        wrong_path_value = str(nearest["path"])
        verified = verified_by_path.get(_path_key(wrong_path_value))
        if verified is None:
            raise ValueError(f"verified record missing for {wrong_path_value}")
        first_failure = verified.get("first_failing_test_index")
        if not isinstance(first_failure, int):
            raise ValueError(f"first failing test index missing for {wrong_path_value}")

        slug = str(nearest["problem_slug"])
        tests_path = output_root / slug / "tests.json"
        tests = json.loads(tests_path.read_text(encoding="utf-8"))
        if not 0 <= first_failure < len(tests):
            raise ValueError(f"test index out of range for {wrong_path_value}")
        test = tests[first_failure]
        wrong_path = Path(wrong_path_value)
        if not wrong_path.is_absolute():
            wrong_path = project_root / wrong_path
        actual = _run_wrong_solution(wrong_path, str(test["input"]))
        wrong_tokens = [
            token for token, _line in tokenize_cpp(wrong_path.read_text(encoding="utf-8"))
        ]
        correct_path_value = str(nearest["correct_path"])
        correct_path = Path(correct_path_value)
        if not correct_path.is_absolute():
            correct_path = project_root / correct_path
        correct_tokens = [
            token
            for token, _line in tokenize_cpp(
                correct_path.read_text(encoding="utf-8")
            )
        ]

        review_rows.append(
            {
                "problem_slug": slug,
                "wrong_path": wrong_path_value,
                "nearest_correct_path": correct_path_value,
                "diff_size": str(nearest["diff_size"]),
                "diff_tokens": _format_diff_tokens(nearest["changed_tokens"]),
                "first_failing_test_input": str(test["input"])[:300],
                "expected_output": str(test["output"])[:100],
                "actual_output": actual[:100],
                "auto_suggestion": auto_suggestion(correct_tokens, wrong_tokens),
                "label": "",
                "notes": "",
            }
        )

    output_path = output_root / "review_sheet.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(review_rows)

    guide_path = output_root / "label_guide.md"
    guide_path.write_text(
        "\n".join(
            [
                "off_by_one: A loop bound or index is shifted by one, or a relational boundary changes.",
                "array_indexing: A numeric constant used as an array/vector size or index changes.",
                "wrong_operator: A logical, comparison, arithmetic, or max/min operator is swapped.",
                "wrong_variable: One identifier is replaced by another identifier of the same kind.",
                "integer_overflow: An int/long long type or long long cast changes.",
                "missing_reset: A clear, fill, or reinitialization statement is added or removed.",
                "other: The change does not fit any category above.",
                "",
                "Valid labels: " + ", ".join(_CATEGORIES),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return review_rows


def _bugnet_row_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Identify a BugNet review row across the pilot and labeled sheets."""
    return tuple(
        str(row.get(column, ""))
        for column in ("problem_id", "fail_line", "pass_line", "diff_tokens")
    )


def make_bugnet_review_sheet_v2(
    pilot_path: Path = _BUGNET_PILOT,
    labeled_path: Path = _BUGNET_LABELED,
    output_path: Path = _BUGNET_REVIEW_V2,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Reclassify the pilot and write a balanced, unlabeled v2 review sheet."""
    for path in (pilot_path, labeled_path):
        if not path.is_file():
            raise FileNotFoundError(f"BugNet review input not found: {path}")

    with pilot_path.open(newline="", encoding="utf-8") as csv_file:
        pilot_rows = list(csv.DictReader(csv_file))
    with labeled_path.open(newline="", encoding="utf-8") as csv_file:
        labeled_rows = list(csv.DictReader(csv_file))
    required = set(_BUGNET_REVIEW_COLUMNS) - {"label", "notes"}
    for path, rows in ((pilot_path, pilot_rows), (labeled_path, labeled_rows)):
        if rows and required - set(rows[0]):
            missing = ", ".join(sorted(required - set(rows[0])))
            raise ValueError(f"{path} is missing required columns: {missing}")

    labeled_keys = {_bugnet_row_key(row) for row in labeled_rows}
    suggestion_counts: Counter[str] = Counter()
    candidates: list[dict[str, str]] = []
    seen_keys = set()
    for row in pilot_rows:
        old_tokens = [
            token for token, _line in tokenize_cpp(str(row["fail_line"]))
        ]
        new_tokens = [
            token for token, _line in tokenize_cpp(str(row["pass_line"]))
        ]
        suggestion = auto_suggestion(old_tokens, new_tokens)
        suggestion_counts[suggestion] += 1
        key = _bugnet_row_key(row)
        if key in labeled_keys or key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append(
            {
                "problem_id": str(row["problem_id"]),
                "fail_line": str(row["fail_line"]),
                "pass_line": str(row["pass_line"]),
                "diff_tokens": str(row["diff_tokens"]),
                "auto_suggestion": suggestion,
                "label": "",
                "notes": "",
            }
        )

    selected: list[dict[str, str]] = []
    selected_keys: set[tuple[str, str, str, str]] = set()
    problem_counts: Counter[str] = Counter()

    def add_candidates(category: str, amount: int) -> int:
        added = 0
        for candidate in candidates:
            key = _bugnet_row_key(candidate)
            problem_id = candidate["problem_id"]
            if (
                candidate["auto_suggestion"] != category
                or key in selected_keys
                or problem_counts[problem_id] >= 2
            ):
                continue
            selected.append(candidate)
            selected_keys.add(key)
            problem_counts[problem_id] += 1
            added += 1
            if added == amount:
                break
        return added

    for category, fallback_to_other in (
        ("off_by_one", False),
        ("wrong_variable", True),
        ("missing_reset", True),
    ):
        added = add_candidates(category, 10)
        if added < 10 and fallback_to_other:
            added += add_candidates("other", 10 - added)
        if added < 10:
            raise ValueError(
                f"not enough unlabeled {category} rows to make v2 sheet: "
                f"selected {added} of 10"
            )

    if len(selected) != 30:
        raise RuntimeError(f"expected 30 new review rows, selected {len(selected)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_BUGNET_REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(selected)
    return selected, suggestion_counts


def main(argv: list[str] | None = None) -> int:
    """Create the review CSV and print the first rows and suggestion counts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/external/cc"))
    parser.add_argument("--bugnet-v2", action="store_true")
    parser.add_argument("--pilot", type=Path, default=_BUGNET_PILOT)
    parser.add_argument("--labeled", type=Path, default=_BUGNET_LABELED)
    parser.add_argument("--v2-out", type=Path, default=_BUGNET_REVIEW_V2)
    args = parser.parse_args(argv)
    if args.bugnet_v2:
        rows, pilot_counts = make_bugnet_review_sheet_v2(
            args.pilot, args.labeled, args.v2_out
        )
        print("Reclassified pilot suggestion counts:")
        for category in _CATEGORIES:
            print(f"{category}: {pilot_counts[category]}")
        selected_counts = Counter(row["auto_suggestion"] for row in rows)
        print(f"Review sheet: {args.v2_out.as_posix()}")
        print(f"Rows: {len(rows)}")
        print("Selected category counts:")
        for category in _CATEGORIES:
            print(f"{category}: {selected_counts[category]}")
        return 0
    rows = make_review_sheet(args.out)
    counts = Counter(row["auto_suggestion"] for row in rows)
    print(f"Review sheet: {(args.out / 'review_sheet.csv').as_posix()}")
    print(f"Rows: {len(rows)}")
    print("Auto-suggestion counts:")
    for category in _CATEGORIES:
        print(f"{category}: {counts[category]}")
    print("First 5 rows:")
    for row in rows[:5]:
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
