"""Compile and validate generated C++ mutants against their references."""

import argparse
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

from src.runner import compile_cpp, run_exe
from src.stress import load_generator, run_trials


_KILLED_OUTCOMES = {
    "killed_wrong_output",
    "killed_runtime_error",
    "killed_timeout",
}
_OUTCOME_ORDER = (
    "compile_error",
    "killed_wrong_output",
    "killed_runtime_error",
    "killed_timeout",
    "survived",
)


def is_ambiguous(record: dict[str, Any]) -> bool:
    """Return whether an edit may belong to multiple bug categories.

    This is a placeholder for a future check that rejects edits whose mutation
    could reasonably be assigned to two categories.
    """
    return False


def _resolve_path(value: str, project_root: Path) -> Path:
    """Resolve a metadata path against the project root when it is relative."""
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root / path


def _new_executable_path(source: Path, directory: Path) -> Path:
    """Reserve a unique executable path named from the source stem."""
    descriptor, name = tempfile.mkstemp(
        prefix=f"{source.stem}_", suffix=".exe", dir=directory
    )
    os.close(descriptor)
    return Path(name)


def _classify(failure_details: list[dict[str, Any]]) -> str:
    """Choose one outcome from trial differences, preferring execution failures."""
    if any(
        detail["status"] == "timeout"
        and detail["reference_status"] != "timeout"
        for detail in failure_details
    ):
        return "killed_timeout"
    if any(
        detail["status"] == "runtime_error"
        and detail["reference_status"] != "runtime_error"
        for detail in failure_details
    ):
        return "killed_runtime_error"
    if any(
        detail["status"] == "ok"
        and detail["reference_status"] == "ok"
        and detail["expected"].split() != detail["actual"].split()
        for detail in failure_details
    ):
        return "killed_wrong_output"
    return "survived"


def validate_problem(
    problem_name: str,
    trials: int = 300,
    seed: int = 0,
    data_dir: Path = Path("data"),
    timeout: float = 2.0,
) -> list[dict[str, Any]]:
    """Validate all mutant records for a problem and write validated.jsonl."""
    random.seed(seed)
    project_root = data_dir.resolve().parent
    problem_dir = data_dir / "mutants" / problem_name
    metadata_path = problem_dir / "meta.jsonl"
    generator = load_generator(data_dir / "generators" / f"{problem_name}.py")
    records = [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    temp_root = project_root / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    validated: list[dict[str, Any]] = []
    parent_executables: dict[str, Path] = {}

    with tempfile.TemporaryDirectory(
        prefix=f"validate_{problem_name}_", dir=temp_root
    ) as temporary_directory:
        executable_dir = Path(temporary_directory)
        for record in records:
            parent_path = _resolve_path(record["parent"], project_root)
            parent_key = str(parent_path.resolve())
            if parent_key not in parent_executables:
                parent_exe = _new_executable_path(parent_path, executable_dir)
                compiled, message = compile_cpp(parent_path, parent_exe)
                if not compiled:
                    raise RuntimeError(
                        f"reference failed to compile ({parent_path}):\n{message}"
                    )
                parent_executables[parent_key] = parent_exe
            parent_exe = parent_executables[parent_key]

            mutant_path = _resolve_path(record["file"], project_root)
            mutant_exe = _new_executable_path(mutant_path, executable_dir)
            compiled, _message = compile_cpp(mutant_path, mutant_exe)
            if not compiled:
                outcome = "compile_error"
                trials_run = 0
                failures = 0
                first_fail_trial = None
                first_fail_input = None
                failure_rate = 0.0
            else:
                trial_result = run_trials(
                    parent_exe,
                    mutant_exe,
                    generator,
                    trials,
                    stop_on_fail=False,
                    timeout=timeout,
                )
                trials_run = trial_result["trials_run"]
                failures = trial_result["failures"]
                failure_rate = failures / trials_run if trials_run else 0.0
                first_fail_trial = trial_result["first_fail_trial"]
                first_fail = trial_result["first_fail"]
                first_fail_input = (
                    first_fail["input"][:500] if first_fail is not None else None
                )
                outcome = _classify(trial_result["failure_details"])

            validated.append(
                {
                    **record,
                    "outcome": outcome,
                    "trials_run": trials_run,
                    "failures": failures,
                    "failure_rate": failure_rate,
                    "first_fail_trial": first_fail_trial,
                    "first_fail_input": first_fail_input,
                    "seed": seed,
                    "validated": outcome in _KILLED_OUTCOMES,
                }
            )

    output_path = problem_dir / "validated.jsonl"
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in validated),
        encoding="utf-8",
    )
    _print_summary(validated)
    return validated


def _print_summary(records: list[dict[str, Any]]) -> None:
    """Print per-mutant validation results and totals by outcome."""
    print(f"{'File':<44} {'Operator':<22} {'Line':<6} {'Outcome':<22} Failure rate")
    for record in records:
        print(
            f"{str(record.get('file', '')):<44} "
            f"{str(record.get('operator', '')):<22} "
            f"{str(record.get('line', '')):<6} "
            f"{record['outcome']:<22} {record['failure_rate']:.4f}"
        )
    print("Totals:")
    for outcome in _OUTCOME_ORDER:
        total = sum(record["outcome"] == outcome for record in records)
        print(f"{outcome}: {total}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and validate a problem's mutant set."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("problem_name")
    argument_parser.add_argument("--trials", type=int, default=300)
    argument_parser.add_argument("--seed", type=int, default=0)
    args = argument_parser.parse_args(argv)
    validate_problem(args.problem_name, trials=args.trials, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
