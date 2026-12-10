"""Compile and validate generated C++ mutants against their references."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

from src.runner import compile_cpp, run_exe
from src.stress import load_generator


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


def _compile_timed(
    source: Path,
    executable: Path,
) -> tuple[bool, str, float]:
    """Compile one C++ source and return its elapsed time."""
    started = time.perf_counter()
    compiled, message = compile_cpp(source, executable)
    return compiled, message, time.perf_counter() - started


def _run_reference(
    parent: Path,
    executable: Path,
    inputs: list[str],
    timeout: float,
) -> tuple[list[tuple[str, str]], float, int, str | None]:
    """Run a reference for each input and capture its outputs and timing."""
    outputs: list[tuple[str, str]] = []
    run_seconds = 0.0
    launches = 0
    error: str | None = None
    for index, input_text in enumerate(inputs):
        started = time.perf_counter()
        try:
            status, stdout = run_exe(executable, input_text, timeout=timeout)
        finally:
            run_seconds += time.perf_counter() - started
            launches += 1
        outputs.append((status, stdout))
        if status != "ok":
            error = (
                f"reference parent {parent} returned {status} "
                f"on input {index}"
            )
            break
    return outputs, run_seconds, launches, error


def _run_mutant(
    record: dict[str, Any],
    executable: Path,
    reference_outputs: list[tuple[str, str]],
    inputs: list[str],
    stage_a: int,
    n_total: int,
    two_stage: bool,
    timeout: float,
    seed: int,
) -> tuple[dict[str, Any], float, int]:
    """Run one mutant using cached reference outputs and staged trial limits."""
    failure_details: list[dict[str, Any]] = []
    run_seconds = 0.0
    launches = 0
    stage_limit = stage_a if two_stage else n_total

    def run_range(start: int, end: int) -> None:
        """Run this mutant over an input range in input order."""
        nonlocal run_seconds, launches
        for index in range(start, end):
            reference_status, expected = reference_outputs[index]
            started = time.perf_counter()
            try:
                status, actual = run_exe(
                    executable, inputs[index], timeout=timeout
                )
            finally:
                run_seconds += time.perf_counter() - started
                launches += 1

            output_differs = (
                reference_status == "ok"
                and status == "ok"
                and expected.split() != actual.split()
            )
            status_differs = (
                status in {"runtime_error", "timeout"}
                and status != reference_status
            )
            if status_differs or output_differs:
                failure_details.append(
                    {
                        "trial": index,
                        "input": inputs[index],
                        "expected": expected,
                        "actual": actual,
                        "status": status,
                        "reference_status": reference_status,
                    }
                )

    run_range(0, stage_limit)
    if two_stage and not failure_details:
        run_range(stage_limit, n_total)

    trials_run = stage_limit if failure_details and two_stage else n_total
    failures = len(failure_details)
    failure_rate = failures / trials_run if trials_run else 0.0
    first_fail = failure_details[0] if failure_details else None
    outcome = _classify(failure_details)
    validated_record = {
        **record,
        "outcome": outcome,
        "trials_run": trials_run,
        "failures": failures,
        "failure_rate": failure_rate,
        "first_fail_trial": first_fail["trial"] if first_fail else None,
        "first_fail_input": (
            first_fail["input"][:500] if first_fail is not None else None
        ),
        "seed": seed,
        "validated": outcome in _KILLED_OUTCOMES,
        "stage_a": stage_a,
        "n_total": n_total,
    }
    return validated_record, run_seconds, launches


def _accumulate_timing(
    timings: dict[str, float | int] | None,
    key: str,
    seconds: float,
    count_key: str | None = None,
    count: int = 0,
) -> None:
    """Merge a worker's timing into the caller's metrics on the main thread."""
    if timings is None:
        return
    timings[key] = float(timings.get(key, 0.0)) + seconds
    if count_key is not None:
        timings[count_key] = int(timings.get(count_key, 0)) + count


def _classify(failure_details: list[dict[str, Any]]) -> str:
    """Choose the existing outcome priority from input-ordered failures."""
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
    timings: dict[str, float | int] | None = None,
    workers: int | None = None,
    stage_a: int = 100,
    no_two_stage: bool = False,
) -> list[dict[str, Any]]:
    """Compile and concurrently validate mutants against cached parent outputs."""
    if trials < 0:
        raise ValueError("trials must be non-negative")
    if stage_a < 1:
        raise ValueError("stage_a must be at least 1")
    worker_count = workers if workers is not None else min(8, os.cpu_count() or 1)
    if worker_count < 1:
        raise ValueError("workers must be at least 1")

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
    records.sort(
        key=lambda record: (
            Path(str(record["file"])).name.casefold(),
            Path(str(record["file"])).name,
            str(record["file"]),
        )
    )

    n_total = trials
    effective_stage_a = min(stage_a, n_total)
    inputs: list[str] = []
    input_generation_seconds = 0.0
    for _ in range(n_total):
        started = time.perf_counter()
        try:
            inputs.append(generator())
        finally:
            input_generation_seconds += time.perf_counter() - started
    _accumulate_timing(
        timings, "input_generation_seconds", input_generation_seconds
    )

    temp_root = project_root / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    parent_sources: dict[str, Path] = {}
    mutant_sources: list[tuple[int, Path, str]] = []
    for index, record in enumerate(records):
        parent_path = _resolve_path(record["parent"], project_root)
        parent_key = str(parent_path.resolve())
        parent_sources.setdefault(parent_key, parent_path)
        mutant_path = _resolve_path(record["file"], project_root)
        mutant_sources.append((index, mutant_path, parent_key))

    with tempfile.TemporaryDirectory(
        prefix=f"validate_{problem_name}_", dir=temp_root
    ) as temporary_directory:
        executable_dir = Path(temporary_directory)
        parent_executables = {
            key: _new_executable_path(source, executable_dir)
            for key, source in parent_sources.items()
        }
        mutant_executables = {
            index: _new_executable_path(source, executable_dir)
            for index, source, _parent_key in mutant_sources
        }

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            compile_futures = {}
            for parent_key, source in parent_sources.items():
                future = executor.submit(
                    _compile_timed, source, parent_executables[parent_key]
                )
                compile_futures[future] = ("parent", parent_key)
            for index, source, _parent_key in mutant_sources:
                future = executor.submit(
                    _compile_timed, source, mutant_executables[index]
                )
                compile_futures[future] = ("mutant", index)

            parent_compile_results: dict[str, tuple[bool, str]] = {}
            mutant_compile_results: dict[int, tuple[bool, str]] = {}
            for future in as_completed(compile_futures):
                kind, key = compile_futures[future]
                compiled, message, seconds = future.result()
                _accumulate_timing(
                    timings, "compile_seconds", seconds, "compile_calls", 1
                )
                if kind == "parent":
                    parent_compile_results[str(key)] = (compiled, message)
                else:
                    mutant_compile_results[int(key)] = (compiled, message)

            for parent_key, source in parent_sources.items():
                compiled, message = parent_compile_results[parent_key]
                if not compiled:
                    raise RuntimeError(
                        f"reference failed to compile ({source}):\n{message}"
                    )

            reference_futures = {
                executor.submit(
                    _run_reference,
                    parent_sources[parent_key],
                    parent_executables[parent_key],
                    inputs,
                    timeout,
                ): parent_key
                for parent_key in parent_sources
            }
            reference_outputs: dict[str, list[tuple[str, str]]] = {}
            reference_errors: list[str] = []
            for future in as_completed(reference_futures):
                parent_key = reference_futures[future]
                outputs, seconds, launches, error = future.result()
                _accumulate_timing(
                    timings, "run_seconds", seconds, "program_launches", launches
                )
                if timings is not None:
                    timings["reference_launches"] = (
                        int(timings.get("reference_launches", 0)) + launches
                    )
                reference_outputs[parent_key] = outputs
                if error is not None:
                    reference_errors.append(error)
            if reference_errors:
                raise RuntimeError(sorted(reference_errors)[0])

            validated: list[dict[str, Any]] = []
            mutant_futures = {}
            for index, record in enumerate(records):
                compiled, _message = mutant_compile_results[index]
                if not compiled:
                    validated.append(
                        {
                            **record,
                            "outcome": "compile_error",
                            "trials_run": 0,
                            "failures": 0,
                            "failure_rate": 0.0,
                            "first_fail_trial": None,
                            "first_fail_input": None,
                            "seed": seed,
                            "validated": False,
                            "stage_a": effective_stage_a,
                            "n_total": n_total,
                        }
                    )
                    continue
                parent_key = mutant_sources[index][2]
                future = executor.submit(
                    _run_mutant,
                    record,
                    mutant_executables[index],
                    reference_outputs[parent_key],
                    inputs,
                    effective_stage_a,
                    n_total,
                    not no_two_stage,
                    timeout,
                    seed,
                )
                mutant_futures[future] = index

            for future in as_completed(mutant_futures):
                record, seconds, launches = future.result()
                _accumulate_timing(
                    timings, "run_seconds", seconds, "program_launches", launches
                )
                validated.append(record)

    validated.sort(
        key=lambda record: (
            Path(str(record["file"])).name.casefold(),
            Path(str(record["file"])).name,
            str(record["file"]),
        )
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
    for record in sorted(records, key=lambda item: Path(str(item["file"])).name):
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
    argument_parser.add_argument(
        "--workers", type=int, default=min(8, os.cpu_count() or 1)
    )
    argument_parser.add_argument("--stage-a", type=int, default=100)
    argument_parser.add_argument("--no-two-stage", action="store_true")
    args = argument_parser.parse_args(argv)
    validate_problem(
        args.problem_name,
        trials=args.trials,
        seed=args.seed,
        workers=args.workers,
        stage_a=args.stage_a,
        no_two_stage=args.no_two_stage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
