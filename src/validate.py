"""Compile and validate generated C++ mutants against their references."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.runner import (
    CHECKED_FLAGS,
    compile_cpp,
    probe_bounds_checking,
    retry_temporary_directory,
    run_exe,
)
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
    "infra_error",
)
_REFERENCE_UNSTABLE_REASON = "reference differs at -O0"
_ABNORMAL_STATUSES = {"runtime_error", "timeout"}
_COMPLETES_NORMALLY_REASON = "completes normally on some runs"


def _load_test_cases(path: Path) -> list[dict[str, str]]:
    """Load input/expected-output pairs saved for deterministic test mode."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"tests file must contain a JSON list: {path}")
    test_cases = []
    for test in payload[:30]:
        if not isinstance(test, dict):
            continue
        input_text = test.get("input")
        expected = test.get("output", test.get("expected_output"))
        if isinstance(input_text, str) and isinstance(expected, str):
            test_cases.append({"input": input_text, "output": expected})
    if not test_cases:
        raise ValueError(f"tests file contains no usable tests: {path}")
    return test_cases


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


def _new_executable_path(
    source: Path, directory: Path, label: str = ""
) -> Path:
    """Reserve a unique executable path named from the source stem."""
    descriptor, name = tempfile.mkstemp(
        prefix=f"{label}{source.stem}_", suffix=".exe", dir=directory
    )
    os.close(descriptor)
    return Path(name)


def _compile_timed(
    source: Path,
    executable: Path,
    extra_flags: list[str],
) -> tuple[bool, str, float]:
    """Compile one C++ source and return its elapsed time."""
    started = time.perf_counter()
    compiled, message = compile_cpp(source, executable, extra_flags)
    return compiled, message, time.perf_counter() - started


def _compile_o0_timed(
    source: Path,
    executable: Path,
    extra_flags: list[str],
) -> tuple[bool, str, float]:
    """Compile one C++ source at -O0 and return its elapsed time."""
    started = time.perf_counter()
    result = subprocess.run(
        [
            "g++",
            "-O0",
            "-std=c++17",
            *extra_flags,
            str(source),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode == 0, result.stderr, time.perf_counter() - started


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


def _failure_kind(
    status: str,
    actual: str,
    reference_status: str,
    expected: str,
) -> str | None:
    """Classify one execution difference relative to its reference output."""
    if status == "timeout" and reference_status != "timeout":
        return "timeout"
    if status == "runtime_error" and reference_status != "runtime_error":
        return "runtime_error"
    if (
        status == "ok"
        and reference_status == "ok"
        and expected.split() != actual.split()
    ):
        return "wrong_output"
    return None


def _repeated_runs_are_stable(
    initial_status: str,
    initial_stdout: str,
    repeated_runs: list[tuple[str, str]],
    require_abnormal: bool = False,
) -> tuple[bool, str | None]:
    """Compare repeated executions, grouping crashes and timeouts together."""
    if require_abnormal or initial_status in _ABNORMAL_STATUSES:
        if initial_status not in _ABNORMAL_STATUSES or any(
            status not in _ABNORMAL_STATUSES
            for status, _stdout in repeated_runs
        ):
            return False, _COMPLETES_NORMALLY_REASON
        return True, None

    baseline = (initial_status, initial_stdout.split())
    if any(
        (status, stdout.split()) != baseline
        for status, stdout in repeated_runs
    ):
        return False, "output differs between repeated runs"
    return True, None


def _check_stability(
    failure_details: list[dict[str, Any]],
    inputs: list[str],
    reference_outputs: list[tuple[str, str]],
    parent_source: Path,
    mutant_source: Path,
    mutant_o2_executable: Path,
    executable_dir: Path,
    timeout: float,
    extra_flags: list[str],
    require_abnormal: bool = False,
) -> tuple[bool, str | None, float, int, int, list[str]]:
    """Repeat failed cases, then verify the verdict with an -O0 build."""
    started = time.perf_counter()
    compile_calls = 0
    launches = 0
    stability_statuses: list[str] = []

    def finish(
        stable: bool, reason: str | None
    ) -> tuple[bool, str | None, float, int, int, list[str]]:
        """Return the stability verdict with elapsed work counters."""
        return (
            stable,
            reason,
            time.perf_counter() - started,
            compile_calls,
            launches,
            stability_statuses,
        )

    for detail in failure_details[:20]:
        index = int(detail["trial"])
        initial_status = str(detail["status"])
        repeated: list[tuple[str, str]] = []
        stability_statuses.append(initial_status)
        for _ in range(3):
            status, stdout = run_exe(
                mutant_o2_executable, inputs[index], timeout=timeout
            )
            launches += 1
            repeated.append((status, stdout))
            stability_statuses.append(status)
        stable, reason = _repeated_runs_are_stable(
            initial_status,
            str(detail["actual"]),
            repeated,
            require_abnormal=require_abnormal,
        )
        if not stable:
            return finish(False, reason)

    timeout_details = [
        detail
        for detail in failure_details[:20]
        if detail["status"] == "timeout"
    ]
    for detail in timeout_details:
        status, _stdout = run_exe(
            mutant_o2_executable,
            inputs[int(detail["trial"])],
            timeout=10.0,
        )
        launches += 1
        stability_statuses.append(status)
        if status not in _ABNORMAL_STATUSES:
            return finish(False, _COMPLETES_NORMALLY_REASON)

    reference_o0_executable = _new_executable_path(
        parent_source, executable_dir, label="O0_reference_"
    )
    mutant_o0_executable = _new_executable_path(
        mutant_source, executable_dir, label="O0_mutant_"
    )
    reference_compiled, _reference_message, _reference_compile_seconds = (
        _compile_o0_timed(parent_source, reference_o0_executable, extra_flags)
    )
    compile_calls += 1
    if not reference_compiled:
        return finish(False, _REFERENCE_UNSTABLE_REASON)

    mutant_compiled, _mutant_message, _mutant_compile_seconds = _compile_o0_timed(
        mutant_source, mutant_o0_executable, extra_flags
    )
    compile_calls += 1
    if not mutant_compiled:
        return finish(False, "mutant fails to compile at -O0")

    o2_kinds: list[str] = []
    o0_kinds: list[str | None] = []
    for detail in failure_details[:20]:
        index = int(detail["trial"])
        o2_reference_status, o2_expected = reference_outputs[index]
        o2_kind = _failure_kind(
            str(detail["status"]),
            str(detail["actual"]),
            o2_reference_status,
            o2_expected,
        )
        o2_kinds.append(o2_kind or "")

        reference_status, reference_stdout = run_exe(
            reference_o0_executable, inputs[index], timeout=timeout
        )
        launches += 1
        if (
            reference_status != o2_reference_status
            or reference_stdout.split() != o2_expected.split()
        ):
            return finish(False, _REFERENCE_UNSTABLE_REASON)

        mutant_status, mutant_stdout = run_exe(
            mutant_o0_executable, inputs[index], timeout=timeout
        )
        launches += 1
        o0_kinds.append(
            _failure_kind(
                mutant_status,
                mutant_stdout,
                reference_status,
                reference_stdout,
            )
        )

    count = len(o2_kinds)
    if count == 0 or sum(kind is not None for kind in o0_kinds) / count < 0.9:
        return finish(False, "passes at -O0")
    matching_kinds = sum(
        (
            o0_kind in {"runtime_error", "timeout", "wrong_output"}
            if o2_kind in _ABNORMAL_STATUSES
            else o0_kind == o2_kind
        )
        for o0_kind, o2_kind in zip(o0_kinds, o2_kinds)
    )
    if matching_kinds / count < 0.9:
        return finish(False, "failure type differs at -O0")
    return finish(True, None)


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
    build_flags: str,
) -> tuple[dict[str, Any], float, int, list[dict[str, Any]]]:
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
        "fail_indices": [
            int(detail["trial"]) for detail in failure_details[:20]
        ],
        "seed": seed,
        "validated": outcome in _KILLED_OUTCOMES,
        "stage_a": stage_a,
        "n_total": n_total,
        "build_flags": build_flags,
        "stability_statuses": [],
    }
    return validated_record, run_seconds, launches, failure_details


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
    timeout: float | None = None,
    timings: dict[str, float | int] | None = None,
    workers: int | None = None,
    stage_a: int = 100,
    no_two_stage: bool = False,
    stability_check: bool = True,
    plain_build: bool = False,
) -> list[dict[str, Any]]:
    """Compile and concurrently validate mutants against cached parent outputs."""
    if trials < 0:
        raise ValueError("trials must be non-negative")
    if stage_a < 1:
        raise ValueError("stage_a must be at least 1")
    worker_count = workers if workers is not None else min(8, os.cpu_count() or 1)
    if worker_count < 1:
        raise ValueError("workers must be at least 1")
    extra_flags = [] if plain_build else list(CHECKED_FLAGS)
    if timeout is None:
        # MinGW's debug-mode diagnostic can exceed the normal 2-second limit.
        timeout = 5.0 if extra_flags and os.name == "nt" else 2.0
    build_flags = " ".join(["-O2", "-std=c++17", *extra_flags])

    project_root = data_dir.resolve().parent
    problem_dir = data_dir / "mutants" / problem_name
    metadata_path = problem_dir / "meta.jsonl"
    tests_path = data_dir / "tests" / f"{problem_name}.json"
    tests_mode = tests_path.is_file()
    if tests_mode:
        test_cases = _load_test_cases(tests_path)
        n_total = len(test_cases)
        inputs = [test["input"] for test in test_cases]
        effective_stage_a = min(10, n_total)
        _accumulate_timing(timings, "input_generation_seconds", 0.0)
    else:
        random.seed(seed)
        generator = load_generator(data_dir / "generators" / f"{problem_name}.py")
        n_total = trials
        effective_stage_a = min(stage_a, n_total)
        inputs = []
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

    with retry_temporary_directory(
        prefix=f"validate_{problem_name}_", directory=temp_root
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
                    _compile_timed,
                    source,
                    parent_executables[parent_key],
                    extra_flags,
                )
                compile_futures[future] = ("parent", parent_key)
            for index, source, _parent_key in mutant_sources:
                future = executor.submit(
                    _compile_timed,
                    source,
                    mutant_executables[index],
                    extra_flags,
                )
                compile_futures[future] = ("mutant", index)

            parent_compile_results: dict[str, tuple[bool, str]] = {}
            mutant_compile_results: dict[int, tuple[bool, str]] = {}
            mutant_compile_errors: dict[int, str] = {}
            for future in as_completed(compile_futures):
                kind, key = compile_futures[future]
                try:
                    compiled, message, seconds = future.result()
                except Exception as error:
                    if kind == "mutant":
                        mutant_compile_errors[int(key)] = _error_text(error)
                        continue
                    raise RuntimeError(
                        f"reference compilation failed ({key}): {error}"
                    ) from error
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

            if tests_mode:
                expected_outputs = [
                    ("ok", test["output"]) for test in test_cases
                ]
                reference_outputs = {
                    parent_key: expected_outputs
                    for parent_key in parent_sources
                }
            else:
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
                        timings,
                        "run_seconds",
                        seconds,
                        "program_launches",
                        launches,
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

            validated_by_index: dict[int, dict[str, Any]] = {}
            failure_details_by_index: dict[int, list[dict[str, Any]]] = {}
            mutant_futures = {}
            for index, record in enumerate(records):
                if index in mutant_compile_errors:
                    infra_record = _infra_error_record(
                        record,
                        mutant_compile_errors[index],
                        seed,
                        effective_stage_a,
                        n_total,
                        build_flags,
                    )
                    validated_by_index[index] = infra_record
                    _warn_infra_error(infra_record)
                    continue
                compiled, _message = mutant_compile_results[index]
                if not compiled:
                    validated_by_index[index] = {
                        **record,
                        "outcome": "compile_error",
                        "trials_run": 0,
                        "failures": 0,
                        "failure_rate": 0.0,
                        "first_fail_trial": None,
                        "first_fail_input": None,
                        "fail_indices": [],
                        "seed": seed,
                        "validated": False,
                        "stage_a": effective_stage_a,
                        "n_total": n_total,
                        "build_flags": build_flags,
                        "stable": None,
                        "unstable_reason": None,
                        "stability_statuses": [],
                    }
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
                    build_flags,
                )
                mutant_futures[future] = index

            for future in as_completed(mutant_futures):
                index = mutant_futures[future]
                try:
                    record, seconds, launches, failure_details = future.result()
                except Exception as error:
                    record = _infra_error_record(
                        records[index],
                        _error_text(error),
                        seed,
                        effective_stage_a,
                        n_total,
                        build_flags,
                    )
                    validated_by_index[index] = record
                    _warn_infra_error(record)
                    continue
                _accumulate_timing(
                    timings, "run_seconds", seconds, "program_launches", launches
                )
                validated_by_index[index] = record
                failure_details_by_index[index] = failure_details

            if stability_check:
                stability_futures = {}
                for index, record in validated_by_index.items():
                    if record["outcome"] not in _KILLED_OUTCOMES:
                        continue
                    _record_index, mutant_source, parent_key = mutant_sources[index]
                    future = executor.submit(
                        _check_stability,
                        failure_details_by_index[index],
                        inputs,
                        reference_outputs[parent_key],
                        parent_sources[parent_key],
                        mutant_source,
                        mutant_executables[index],
                        executable_dir,
                        timeout,
                        extra_flags,
                    )
                    stability_futures[future] = index

                for future in as_completed(stability_futures):
                    index = stability_futures[future]
                    record = validated_by_index[index]
                    try:
                        (
                            stable,
                            reason,
                            seconds,
                            compiles,
                            launches,
                            stability_statuses,
                        ) = future.result()
                    except Exception as error:
                        infra_record = _infra_error_record(
                            records[index],
                            _error_text(error),
                            seed,
                            effective_stage_a,
                            n_total,
                            build_flags,
                        )
                        validated_by_index[index] = infra_record
                        _warn_infra_error(infra_record)
                        continue
                    record["stable"] = stable
                    record["unstable_reason"] = reason
                    record["stability_statuses"] = stability_statuses
                    _accumulate_timing(
                        timings,
                        "stability_seconds",
                        seconds,
                        "stability_compiles",
                        compiles,
                    )
                    if timings is not None:
                        timings["stability_launches"] = (
                            int(timings.get("stability_launches", 0)) + launches
                        )
            else:
                for record in validated_by_index.values():
                    if record["outcome"] in _KILLED_OUTCOMES:
                        record["stable"] = None
                        record["unstable_reason"] = None
                        record["stability_statuses"] = []

            validated = list(validated_by_index.values())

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


def _recheck_record_stability(
    record: dict[str, Any],
    problem_name: str,
    data_dir: Path,
) -> tuple[bool, str | None, list[str]]:
    """Re-run only one saved mutant's stability checks on its failed inputs."""
    project_root = data_dir.resolve().parent
    parent_source = _resolve_path(str(record["parent"]), project_root)
    mutant_source = _resolve_path(str(record["file"]), project_root)
    if not parent_source.is_file() or not mutant_source.is_file():
        raise FileNotFoundError(
            f"missing parent or mutant source for {record.get('file')}"
        )

    seed = int(record.get("seed", 0))
    n_total = int(record.get("n_total", record.get("trials_run", 0)))
    if n_total < 1:
        raise ValueError(f"invalid n_total for {record.get('file')}: {n_total}")

    tests_path = data_dir / "tests" / f"{problem_name}.json"
    tests_mode = tests_path.is_file()
    if tests_mode:
        test_cases = _load_test_cases(tests_path)
        inputs = [test["input"] for test in test_cases]
    else:
        generator = load_generator(
            data_dir / "generators" / f"{problem_name}.py"
        )
        random_state = random.getstate()
        try:
            random.seed(seed)
            inputs = [generator() for _ in range(n_total)]
        finally:
            random.setstate(random_state)

    first_fail_trial = record.get("first_fail_trial")
    if first_fail_trial is None:
        raise ValueError(f"no saved first failure for {record.get('file')}")
    first_fail_trial = int(first_fail_trial)
    if first_fail_trial < 0 or first_fail_trial >= len(inputs):
        raise ValueError(f"invalid first failure index for {record.get('file')}")
    failure_input = inputs[first_fail_trial]
    saved_input = record.get("first_fail_input")
    if isinstance(saved_input, str) and saved_input and not failure_input.startswith(saved_input):
        raise ValueError(
            f"generator no longer reproduces the first failure for {record.get('file')}"
        )
    inputs = [failure_input]

    build_flags = str(record.get("build_flags", ""))
    flag_parts = build_flags.split()
    extra_flags = flag_parts[2:] if len(flag_parts) >= 2 else []
    timeout = 5.0 if extra_flags and os.name == "nt" else 2.0
    temporary_root = project_root / "tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)

    with retry_temporary_directory(
        prefix=f"recheck_{problem_name}_", directory=temporary_root
    ) as temporary_directory:
        executable_dir = Path(temporary_directory)
        parent_executable = _new_executable_path(
            parent_source, executable_dir, label="parent_"
        )
        mutant_executable = _new_executable_path(
            mutant_source, executable_dir, label="mutant_"
        )
        parent_compiled, parent_message, _parent_seconds = _compile_timed(
            parent_source, parent_executable, extra_flags
        )
        if not parent_compiled:
            raise RuntimeError(
                f"reference failed to compile for recheck: {parent_message}"
            )
        mutant_compiled, mutant_message, _mutant_seconds = _compile_timed(
            mutant_source, mutant_executable, extra_flags
        )
        if not mutant_compiled:
            raise RuntimeError(
                f"mutant failed to compile for recheck: {mutant_message}"
            )

        if tests_mode:
            reference_status = "ok"
            expected = test_cases[first_fail_trial]["output"]
        else:
            reference_status, expected = run_exe(
                parent_executable, inputs[0], timeout=timeout
            )
            if reference_status != "ok":
                raise RuntimeError(
                    f"reference returned {reference_status} on recheck input"
                )
        status, actual = run_exe(
            mutant_executable, inputs[0], timeout=timeout
        )
        reference_outputs = [(reference_status, expected)]
        failure_details = [
            {
                "trial": 0,
                "input": inputs[0],
                "expected": expected,
                "actual": actual,
                "status": status,
                "reference_status": reference_status,
            }
        ]

        stable, reason, _seconds, _compiles, _launches, statuses = (
            _check_stability(
                failure_details,
                inputs,
                reference_outputs,
                parent_source,
                mutant_source,
                mutant_executable,
                executable_dir,
                timeout,
                extra_flags,
                require_abnormal=True,
            )
        )
    return stable, reason, statuses


def recheck_unstable(
    problem_name: str,
    data_dir: Path = Path("data"),
) -> Counter[tuple[str, str]]:
    """Recheck only unstable runtime-error/timeout records without regeneration."""
    problem_dir = data_dir / "mutants" / problem_name
    validated_path = problem_dir / "validated.jsonl"
    if not validated_path.is_file():
        raise FileNotFoundError(f"validated records not found: {validated_path}")

    output_lines: list[str] = []
    newly_stable: Counter[tuple[str, str]] = Counter()
    rechecked_count = 0
    with validated_path.open(encoding="utf-8") as validated_file:
        original_lines = validated_file.readlines()

    for original_line in original_lines:
        if not original_line.strip():
            output_lines.append(original_line)
            continue
        record = json.loads(original_line)
        if (
            record.get("stable") is False
            and record.get("outcome") in {"killed_runtime_error", "killed_timeout"}
        ):
            stable, reason, statuses = _recheck_record_stability(
                record, problem_name, data_dir
            )
            record["stable"] = stable
            record["unstable_reason"] = reason
            record["stability_statuses"] = statuses
            rechecked_count += 1
            if stable:
                newly_stable[
                    (str(record["outcome"]), str(record.get("operator", "")))
                ] += 1
            output_lines.append(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
        else:
            output_lines.append(original_line)

    validated_path.write_text("".join(output_lines), encoding="utf-8")
    newly_stable_count = sum(newly_stable.values())
    print(
        f"Rechecked {rechecked_count} unstable abnormal mutant(s); "
        f"{newly_stable_count} newly stable."
    )
    if newly_stable:
        print("Newly stable by outcome and operator:")
        print(f"{'Outcome':<22} {'Operator':<28} Count")
        for (outcome, operator), count in sorted(newly_stable.items()):
            print(f"{outcome:<22} {operator:<28} {count}")
    return newly_stable


def _error_text(error: Exception) -> str:
    """Format an exception as one line suitable for validation metadata."""
    return f"{type(error).__name__}: {error}".replace("\r", " ").replace("\n", " ")


def _infra_error_record(
    record: dict[str, Any],
    error_text: str,
    seed: int,
    stage_a: int,
    n_total: int,
    build_flags: str,
) -> dict[str, Any]:
    """Build a non-validated record for a mutant blocked by infrastructure."""
    return {
        **record,
        "outcome": "infra_error",
        "trials_run": 0,
        "failures": 0,
        "failure_rate": 0.0,
        "first_fail_trial": None,
        "first_fail_input": None,
        "fail_indices": [],
        "seed": seed,
        "validated": False,
        "stage_a": stage_a,
        "n_total": n_total,
        "build_flags": build_flags,
        "stable": None,
        "unstable_reason": None,
        "stability_statuses": [],
        "error": error_text,
    }


def _warn_infra_error(record: dict[str, Any]) -> None:
    """Print a one-line warning identifying the affected mutant."""
    mutant_id = record.get("id") or record.get("file", "unknown")
    print(f"Warning: mutant {mutant_id} infra_error: {record['error']}")


def _print_summary(records: list[dict[str, Any]]) -> None:
    """Print per-mutant validation results and totals by outcome."""
    print(
        f"{'File':<44} {'Operator':<22} {'Line':<6} "
        f"{'Outcome':<22} {'Stable':<8} Failure rate"
    )
    for record in sorted(records, key=lambda item: Path(str(item["file"])).name):
        print(
            f"{str(record.get('file', '')):<44} "
            f"{str(record.get('operator', '')):<22} "
            f"{str(record.get('line', '')):<6} "
            f"{record['outcome']:<22} "
            f"{str(record.get('stable')):<8} {record['failure_rate']:.4f}"
        )
    print("Totals:")
    for outcome in _OUTCOME_ORDER:
        total = sum(record["outcome"] == outcome for record in records)
        print(f"{outcome}: {total}")
    unstable = sum(
        record.get("stable") is False
        and record.get("unstable_reason") != _REFERENCE_UNSTABLE_REASON
        for record in records
    )
    reference_unstable = sum(
        record.get("unstable_reason") == _REFERENCE_UNSTABLE_REASON
        for record in records
    )
    print(f"unstable: {unstable}")
    print(f"reference_unstable: {reference_unstable}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and validate a problem's mutant set."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("problem_name", nargs="?")
    argument_parser.add_argument(
        "--recheck-unstable",
        metavar="PROBLEM",
        help="re-run stability checks for unstable abnormal mutants only",
    )
    argument_parser.add_argument("--trials", type=int, default=300)
    argument_parser.add_argument("--seed", type=int, default=0)
    argument_parser.add_argument(
        "--workers", type=int, default=min(8, os.cpu_count() or 1)
    )
    argument_parser.add_argument("--stage-a", type=int, default=100)
    argument_parser.add_argument("--no-two-stage", action="store_true")
    argument_parser.add_argument("--no-stability-check", action="store_true")
    argument_parser.add_argument("--plain-build", action="store_true")
    args = argument_parser.parse_args(argv)
    if args.recheck_unstable is not None:
        if args.problem_name is not None:
            argument_parser.error(
                "do not provide problem_name with --recheck-unstable"
            )
        recheck_unstable(args.recheck_unstable)
        return 0
    if args.problem_name is None:
        argument_parser.error(
            "problem_name is required unless --recheck-unstable is used"
        )
    if not args.plain_build:
        probe_bounds_checking()
    validate_problem(
        args.problem_name,
        trials=args.trials,
        seed=args.seed,
        workers=args.workers,
        stage_a=args.stage_a,
        no_two_stage=args.no_two_stage,
        stability_check=not args.no_stability_check,
        plain_build=args.plain_build,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
