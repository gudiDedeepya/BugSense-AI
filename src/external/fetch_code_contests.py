"""Stream CodeContests C++ solutions and verify them against dataset tests."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from src.runner import compile_cpp, retry_io, retry_temporary_directory, run_exe


CPP_LANGUAGE = 2
MAX_TESTS = 30
MAX_INPUT_BYTES = 20 * 1024
VERDICTS = ("compile_error", "wrong_answer", "runtime_error", "timeout", "passed_all")


def same_output(actual: str, expected: str) -> bool:
    """Compare outputs while ignoring trailing whitespace only."""
    return actual.rstrip() == expected.rstrip()


def _cpp_sources(value: Any) -> list[str]:
    """Return non-empty C++ source strings from a solutions column."""
    if not isinstance(value, dict):
        return []
    languages = value.get("language")
    sources = value.get("solution")
    if not isinstance(languages, (list, tuple)) or not isinstance(
        sources, (list, tuple)
    ):
        return []
    return [
        source
        for language, source in zip(languages, sources)
        if language == CPP_LANGUAGE and isinstance(source, str) and source.strip()
    ]


def _test_pairs(problem: dict[str, Any]) -> list[dict[str, str]]:
    """Collect at most 30 paired tests in public/private/generated order."""
    pairs: list[dict[str, str]] = []
    for key in ("public_tests", "private_tests", "generated_tests"):
        tests = problem.get(key)
        if not isinstance(tests, dict):
            continue
        inputs = tests.get("input")
        outputs = tests.get("output")
        if not isinstance(inputs, (list, tuple)) or not isinstance(
            outputs, (list, tuple)
        ):
            continue
        for input_text, output_text in zip(inputs, outputs):
            if isinstance(input_text, str) and isinstance(output_text, str):
                pairs.append({"input": input_text, "output": output_text})
                if len(pairs) == MAX_TESTS:
                    return pairs
    return pairs


def _has_clear_time_limit(value: Any) -> bool:
    """Check that the dataset supplies a positive seconds/nanos time limit."""
    if not isinstance(value, dict):
        return False
    seconds = value.get("seconds")
    nanos = value.get("nanos")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int)
        or isinstance(nanos, bool)
        or not isinstance(nanos, int)
        or seconds < 0
        or not 0 <= nanos < 1_000_000_000
    ):
        return False
    return seconds > 0 or nanos > 0


def _valid_tests(problem: dict[str, Any]) -> list[dict[str, str]] | None:
    """Return usable test pairs, or None when tests are absent or oversized."""
    tests = _test_pairs(problem)
    if not tests or any(
        len(test["input"].encode("utf-8")) > MAX_INPUT_BYTES for test in tests
    ):
        return None
    return tests


def _slug(problem: dict[str, Any], used: set[str]) -> str:
    """Create a stable filesystem-safe slug, disambiguating collisions."""
    name = str(problem.get("name") or "").strip()
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore")
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.decode("ascii").lower()).strip("-")
    if not slug:
        slug = "problem"
    if slug in used:
        contest_id = problem.get("cf_contest_id")
        index = str(problem.get("cf_index") or "").strip().lower()
        suffix = "-".join(str(part) for part in (contest_id, index) if part)
        slug = f"{slug}-{suffix}" if suffix else slug
    base = slug
    ordinal = 2
    while slug in used:
        slug = f"{base}-{ordinal}"
        ordinal += 1
    used.add(slug)
    return slug


def _run_solution(
    source: str,
    tests: list[dict[str, str]],
    timeout: float = 2.0,
) -> tuple[str, int | None, str | None]:
    """Compile and run one solution; return its verdict and first failed index."""
    with retry_temporary_directory(prefix="code_contests_") as temporary_directory:
        directory = Path(temporary_directory)
        source_path = directory / "solution.cpp"
        executable = directory / "solution.exe"
        source_path.write_text(source, encoding="utf-8")
        compiled, message = retry_io(lambda: compile_cpp(source_path, executable))
        if not compiled:
            first_error_line = next(
                (line.strip() for line in message.splitlines() if line.strip()),
                "",
            )
            return "compile_error", None, first_error_line

        for index, test in enumerate(tests):
            status, actual = run_exe(executable, test["input"], timeout=timeout)
            if status == "timeout":
                return "timeout", index, None
            if status == "runtime_error":
                return "runtime_error", index, None
            if not same_output(actual, test["output"]):
                return "wrong_answer", index, None
        return "passed_all", None, None


def _process_problem(
    problem: dict[str, Any], output_root: Path, used_slugs: set[str]
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]] | None:
    """Verify a candidate problem and save it if its correct solution passes."""
    if not _has_clear_time_limit(problem.get("time_limit")):
        return None
    tests = _valid_tests(problem)
    correct_sources = _cpp_sources(problem.get("solutions"))
    wrong_sources = _cpp_sources(problem.get("incorrect_solutions"))
    if tests is None or not correct_sources or len(wrong_sources) < 3:
        return None

    correct_verdict, _first_failure, _error_line = _run_solution(
        correct_sources[0], tests
    )
    if correct_verdict != "passed_all":
        return None

    slug = _slug(problem, used_slugs)
    problem_dir = output_root / slug
    problem_dir.mkdir(parents=True, exist_ok=True)
    (problem_dir / "correct_01.cpp").write_text(correct_sources[0], encoding="utf-8")
    (problem_dir / "tests.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metadata: dict[str, Any] = {
        "name": problem.get("name"),
        "cf_contest_id": problem.get("cf_contest_id"),
        "cf_index": problem.get("cf_index"),
        "difficulty": problem.get("difficulty"),
    }
    verification: list[dict[str, Any]] = []
    kept_rows: list[dict[str, Any]] = []
    compile_error_rows: list[dict[str, str]] = []
    kept_index = 0
    for candidate_index, source in enumerate(wrong_sources[:10], start=1):
        verdict, first_failure, first_error_line = _run_solution(source, tests)
        saved_path: str | None = None
        if verdict in {"wrong_answer", "runtime_error", "timeout"}:
            kept_index += 1
            filename = f"wrong_{kept_index:02d}.cpp"
            (problem_dir / filename).write_text(source, encoding="utf-8")
            saved_path = (problem_dir / filename).as_posix()
            kept_rows.append(
                {
                    "problem_slug": slug,
                    "path": saved_path,
                    "verdict": verdict,
                    "first_failing_test_index": first_failure,
                }
            )
        elif verdict == "compile_error":
            diagnostic_dir = output_root / "compile_errors"
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            diagnostic_path = (
                diagnostic_dir / f"{slug}_candidate_{candidate_index:02d}.cpp"
            )
            diagnostic_path.write_text(source, encoding="utf-8")
            saved_path = diagnostic_path.as_posix()
            compile_error_rows.append(
                {
                    "problem_slug": slug,
                    "path": saved_path,
                    "first_error_line": first_error_line or "",
                }
            )
        verification.append(
            {
                "candidate_index": candidate_index,
                "verdict": verdict,
                "first_failing_test_index": first_failure,
                "first_error_line": first_error_line,
                "path": saved_path,
            }
        )

    metadata["wrong_solution_verification"] = verification
    (problem_dir / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return slug, kept_rows, compile_error_rows


def _normalize_error_line(error_line: str) -> str:
    """Replace source identifiers and numeric locations in a compiler error."""
    normalized = re.sub(r"\b\d+\b", "<NUM>", error_line)
    return re.sub(r"\b[A-Za-z_]\w*\b", "<ID>", normalized)


def _problem_identity(problem: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Return fields that uniquely identify a CodeContests problem row."""
    return (
        problem.get("name"),
        problem.get("cf_contest_id"),
        problem.get("cf_index"),
    )


def _augment_correct_solutions(output_root: Path, correct_limit: int) -> int:
    """Stream again and add passing correct sources to kept problems."""
    if correct_limit < 1:
        raise ValueError("--correct must be at least 1")
    try:
        import datasets
    except ImportError as error:
        raise RuntimeError(
            "The 'datasets' package is required; install it with "
            "`python -m pip install datasets`."
        ) from error

    problem_dirs: dict[tuple[Any, Any, Any], Path] = {}
    for metadata_path in output_root.glob("*/meta.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        problem_dirs[_problem_identity(metadata)] = metadata_path.parent
    if not problem_dirs:
        return 0

    unfinished = set(problem_dirs)
    added = 0
    stream = datasets.load_dataset(
        "deepmind/code_contests", split="train", streaming=True
    )
    for problem in stream:
        identity = _problem_identity(problem)
        if identity not in unfinished:
            continue
        problem_dir = problem_dirs[identity]
        tests = json.loads((problem_dir / "tests.json").read_text(encoding="utf-8"))
        existing_correct_files = list(problem_dir.glob("correct_*.cpp"))
        saved_sources = {
            path.read_text(encoding="utf-8")
            for path in existing_correct_files
        }
        source_count = len(existing_correct_files)
        if source_count >= correct_limit:
            unfinished.remove(identity)
            continue

        candidates: list[str] = []
        candidate_limit = correct_limit - source_count
        for source in _cpp_sources(problem.get("solutions")):
            if source not in saved_sources:
                candidates.append(source)
            if len(candidates) >= candidate_limit:
                break
        for source in candidates:
            verdict, _first_failure, _error_line = _run_solution(source, tests)
            if verdict != "passed_all":
                continue
            source_count += 1
            saved_sources.add(source)
            (problem_dir / f"correct_{source_count:02d}.cpp").write_text(
                source, encoding="utf-8"
            )
            added += 1
            if source_count >= correct_limit:
                break
        print(
            f"Additional correct pass: {problem.get('name', 'unnamed')} "
            f"({source_count}/{correct_limit} saved)",
            flush=True,
        )
        unfinished.remove(identity)
        if not unfinished:
            break
    return added


def fetch_code_contests(
    problems: int, output_root: Path, correct_limit: int = 30
) -> dict[str, Any]:
    """Stream training records until the requested number of problems are kept."""
    if problems < 1:
        raise ValueError("--problems must be at least 1")
    if correct_limit < 1:
        raise ValueError("--correct must be at least 1")
    try:
        import datasets
    except ImportError as error:
        raise RuntimeError(
            "The 'datasets' package is required; install it with "
            "`python -m pip install datasets`."
        ) from error

    output_root.mkdir(parents=True, exist_ok=True)
    stream = datasets.load_dataset(
        "deepmind/code_contests", split="train", streaming=True
    )
    used_slugs: set[str] = set()
    verified_rows: list[dict[str, Any]] = []
    compile_error_rows: list[dict[str, str]] = []
    verdict_counts: Counter[str] = Counter({verdict: 0 for verdict in VERDICTS})
    kept_problems = 0
    candidates_seen = 0

    for problem in stream:
        candidates_seen += 1
        try:
            result = _process_problem(problem, output_root, used_slugs)
        except (OSError, RuntimeError) as error:
            print(
                f"Warning: skipping candidate {candidates_seen} "
                f"({problem.get('name', 'unnamed')}): {type(error).__name__}: {error}"
            )
            continue
        if result is None:
            continue
        _slug_value, problem_rows, problem_compile_errors = result
        kept_problems += 1
        verified_rows.extend(problem_rows)
        compile_error_rows.extend(problem_compile_errors)
        problem_dir = output_root / _slug_value
        verification_path = problem_dir / "meta.json"
        metadata = json.loads(verification_path.read_text(encoding="utf-8"))
        for verification in metadata["wrong_solution_verification"]:
            verdict_counts[verification["verdict"]] += 1
        print(f"[{kept_problems}/{problems}] {problem.get('name', _slug_value)}")
        if kept_problems >= problems:
            break

    verified_path = output_root / "verified.jsonl"
    verified_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in verified_rows),
        encoding="utf-8",
    )
    compile_errors_path = output_root / "compile_errors.jsonl"
    compile_errors_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in compile_error_rows
        ),
        encoding="utf-8",
    )
    error_message_counts = Counter(
        _normalize_error_line(row["first_error_line"])
        for row in compile_error_rows
    )
    added_correct = _augment_correct_solutions(output_root, correct_limit)
    summary = {
        "problems_kept": kept_problems,
        "candidates_seen": candidates_seen,
        "wrong_solution_verdicts": dict(verdict_counts),
        "verified_path": verified_path.as_posix(),
        "compile_error_path": compile_errors_path.as_posix(),
        "compile_error_count": len(compile_error_rows),
        "compile_error_messages": error_message_counts,
        "additional_correct_saved": added_correct,
    }
    _print_summary(summary)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    """Print the pilot size and per-verdict totals."""
    print("\nCodeContests pilot summary")
    print(f"Problems kept: {summary['problems_kept']}")
    print(f"Candidates scanned: {summary['candidates_seen']}")
    print("\nVerdict | Count")
    print("--------|------")
    for verdict in VERDICTS:
        print(f"{verdict} | {summary['wrong_solution_verdicts'].get(verdict, 0)}")
    print(f"\nVerified rows: {summary['verified_path']}")
    print(f"Additional correct solutions saved: {summary['additional_correct_saved']}")
    print("\nMost common normalized compile errors")
    if summary["compile_error_messages"]:
        for message, count in summary["compile_error_messages"].most_common(10):
            print(f"{count} | {message}")
    else:
        print("No compile errors")
    print(f"Compile error log: {summary['compile_error_path']}")


def main(argv: list[str] | None = None) -> int:
    """Parse command-line options and fetch a streaming CodeContests pilot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", type=int, default=50)
    parser.add_argument(
        "--correct",
        type=int,
        default=30,
        help="maximum correct solutions per kept problem, including correct_01.cpp",
    )
    parser.add_argument("--out", type=Path, default=Path("data/external/cc"))
    args = parser.parse_args(argv)
    fetch_code_contests(args.problems, args.out, args.correct)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
