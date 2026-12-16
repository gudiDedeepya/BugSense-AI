"""Import mutation-rich CodeContests solutions and tests into the project."""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

from src.pipeline import _choose_solution_indices, _discover_mutators


_MIN_CANDIDATES = 15
_MAX_SOLUTIONS = 3
_MAX_TESTS = 30
_MAX_INPUT_BYTES = 20 * 1024
_PROBLEM_ID = re.compile(r"p\d{4,}", re.IGNORECASE)


def _real_test_problem_ids(path: Path) -> set[str]:
    """Load real-test problem identifiers for leakage prevention."""
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as csv_file:
        return {
            value.strip().casefold()
            for row in csv.DictReader(csv_file)
            if (value := row.get("problem_id", "").strip())
        }


def _problem_id(slug: str, problem_dir: Path) -> str | None:
    """Find a BugNet-style problem identifier in the slug or metadata."""
    match = _PROBLEM_ID.search(slug)
    if match is not None:
        return match.group(0).casefold()

    metadata_path = problem_dir / "meta.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in ("problem_id", "id", "name"):
        value = metadata.get(key)
        if value is not None:
            match = _PROBLEM_ID.search(str(value))
            if match is not None:
                return match.group(0).casefold()
    return None


def _correct_sources(problem_dir: Path) -> list[Path]:
    """Return distinct correct-source files in stable filename order."""
    paths = sorted(
        {
            *problem_dir.glob("correct_*.cpp"),
            *problem_dir.glob("sol_*.cpp"),
        },
        key=lambda path: path.name.casefold(),
    )
    distinct: list[Path] = []
    seen_sources: set[str] = set()
    for path in paths:
        source = path.read_text(encoding="utf-8")
        if source in seen_sources:
            continue
        seen_sources.add(source)
        distinct.append(path)
    return distinct


def _test_pairs(path: Path) -> list[dict[str, str]]:
    """Read paired tests, discard oversized inputs, and keep the first 30."""
    if not path.is_file():
        return []
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "input" in payload:
        inputs = payload.get("input")
        outputs = payload.get("output", payload.get("expected_output"))
        raw_tests = (
            [
                {"input": input_text, "output": output_text}
                for input_text, output_text in zip(inputs, outputs)
            ]
            if isinstance(inputs, list) and isinstance(outputs, list)
            else []
        )
    elif isinstance(payload, dict):
        raw_tests = []
        for group_name in ("public_tests", "private_tests", "generated_tests"):
            group = payload.get(group_name)
            if not isinstance(group, dict):
                continue
            inputs = group.get("input")
            outputs = group.get("output", group.get("expected_output"))
            if isinstance(inputs, list) and isinstance(outputs, list):
                raw_tests.extend(
                    {"input": input_text, "output": output_text}
                    for input_text, output_text in zip(inputs, outputs)
                )
    elif isinstance(payload, list):
        raw_tests = payload
    else:
        raw_tests = []

    pairs: list[dict[str, str]] = []
    for test in raw_tests:
        if not isinstance(test, dict):
            continue
        input_text = test.get("input")
        output_text = test.get("output", test.get("expected_output"))
        if not isinstance(input_text, str) or not isinstance(output_text, str):
            continue
        if len(input_text.encode("utf-8")) > _MAX_INPUT_BYTES:
            continue
        pairs.append({"input": input_text, "output": output_text})
        if len(pairs) == _MAX_TESTS:
            break
    return pairs


def import_cc(base_dir: Path, cc_root: Path | None = None) -> tuple[list[dict[str, Any]], int]:
    """Import eligible problems and return per-problem counts and leakage skips."""
    if cc_root is None:
        cc_root = base_dir / "data" / "external" / "cc"
    if not cc_root.is_absolute():
        cc_root = base_dir / cc_root

    real_test_ids = _real_test_problem_ids(
        base_dir / "data" / "real_test" / "real_test_v1.csv"
    )
    mutators = _discover_mutators()
    imported: list[dict[str, Any]] = []
    skipped_leakage = 0

    for problem_dir in sorted(
        (path for path in cc_root.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    ) if cc_root.is_dir() else []:
        identifier = _problem_id(problem_dir.name, problem_dir)
        if identifier is not None and identifier in real_test_ids:
            skipped_leakage += 1
            continue

        source_paths = _correct_sources(problem_dir)
        if not source_paths:
            continue

        prepared: list[tuple[Path, str, dict[str, int]]] = []
        for source_path in source_paths:
            source = source_path.read_text(encoding="utf-8")
            category_counts = {
                category: len(module.generate_mutants(source))
                for _module_name, module, category in mutators
            }
            prepared.append((source_path, source, category_counts))

        total_candidates = sum(
            sum(category_counts.values())
            for _source_path, _source, category_counts in prepared
        )
        if total_candidates < _MIN_CANDIDATES:
            continue

        tests = _test_pairs(problem_dir / "tests.json")
        if not tests:
            print(f"Warning: skipping {problem_dir.name}: no usable tests found.")
            continue

        selected_indices = _choose_solution_indices(
            [category_counts for _path, _source, category_counts in prepared],
            max_solutions=_MAX_SOLUTIONS,
        )
        problem_name = f"cc_{problem_dir.name}"
        solution_dir = base_dir / "data" / "correct" / problem_name
        solution_dir.mkdir(parents=True, exist_ok=True)
        selected_paths: set[str] = set()
        for output_index, prepared_index in enumerate(selected_indices, start=1):
            source_path = prepared[prepared_index][0]
            output_path = solution_dir / f"sol_{output_index:02d}.cpp"
            shutil.copyfile(source_path, output_path)
            selected_paths.add(output_path.name)
        for stale_path in solution_dir.glob("sol_*.cpp"):
            if stale_path.name not in selected_paths:
                stale_path.unlink()

        tests_dir = base_dir / "data" / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / f"{problem_name}.json").write_text(
            json.dumps(tests, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        imported.append(
            {
                "problem": problem_name,
                "solutions_copied": len(selected_indices),
                "tests_written": len(tests),
            }
        )
    return imported, skipped_leakage


def main(argv: list[str] | None = None) -> int:
    """Import CodeContests problems from the default data directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cc-root", type=Path)
    args = parser.parse_args(argv)
    base_dir = args.base_dir.resolve()
    imported, skipped_leakage = import_cc(base_dir, args.cc_root)

    print("Problem | Solutions copied | Tests written")
    print("--------|------------------|-------------")
    for row in imported:
        print(
            f"{row['problem']} | {row['solutions_copied']} | "
            f"{row['tests_written']}"
        )
    print(f"Skipped problems (leakage): {skipped_leakage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
