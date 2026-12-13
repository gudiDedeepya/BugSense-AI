import importlib.util
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.runner import compile_cpp, retry_io, run_exe


def load_generator(path: str | Path) -> Callable[[], str]:
    """Load a generator module and return its generate function."""
    spec = importlib.util.spec_from_file_location("gen", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load generator from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate


def _unique_executable(source: Path) -> Path:
    """Reserve a unique executable path under tmp using the source stem."""
    tmp_dir = Path("tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f"{source.stem}_", suffix=".exe", dir=tmp_dir
    )
    os.close(descriptor)
    return Path(name)


def _generate_timed(
    generate: Callable[[], str], timings: dict[str, float | int] | None
) -> str:
    """Generate one input and optionally accumulate its execution time."""
    if timings is None:
        return generate()
    started = time.perf_counter()
    try:
        return generate()
    finally:
        timings["input_generation_seconds"] = (
            float(timings.get("input_generation_seconds", 0.0))
            + time.perf_counter()
            - started
        )


def _run_timed(
    executable: Path,
    input_text: str,
    timeout: float,
    timings: dict[str, float | int] | None,
) -> tuple[str, str]:
    """Run one executable and optionally accumulate time and launch count."""
    if timings is None:
        return run_exe(executable, input_text, timeout=timeout)
    started = time.perf_counter()
    try:
        return run_exe(executable, input_text, timeout=timeout)
    finally:
        timings["run_seconds"] = (
            float(timings.get("run_seconds", 0.0))
            + time.perf_counter()
            - started
        )
        timings["program_launches"] = int(timings.get("program_launches", 0)) + 1


def run_trials(
    ref_exe: Path,
    test_exe: Path,
    generate: Callable[[], str],
    trials: int,
    stop_on_fail: bool,
    timeout: float = 2.0,
    timings: dict[str, float | int] | None = None,
) -> dict[str, Any]:
    """Compare two executables on generated inputs and report trial failures."""
    trials_run = 0
    failures: list[dict[str, Any]] = []
    first_fail_trial: int | None = None
    first_fail: dict[str, Any] | None = None

    for trial in range(trials):
        input_text = _generate_timed(generate, timings)
        reference_status, expected = _run_timed(
            ref_exe, input_text, timeout, timings
        )
        status, actual = _run_timed(test_exe, input_text, timeout, timings)
        trials_run += 1
        output_differs = (
            reference_status == "ok"
            and status == "ok"
            and expected.split() != actual.split()
        )
        status_differs = (
            status in {"runtime_error", "timeout"}
            and status != reference_status
        )
        differs = status_differs or output_differs
        if not differs:
            continue

        failure = {
            "input": input_text,
            "expected": expected,
            "actual": actual,
            "status": status,
            "reference_status": reference_status,
        }
        failures.append(failure)
        if first_fail is None:
            first_fail_trial = trial
            first_fail = failure
        if stop_on_fail:
            break

    return {
        "trials_run": trials_run,
        "failures": len(failures),
        "first_fail_trial": first_fail_trial,
        "first_fail": first_fail,
        "failure_details": failures,
    }


def stress(
    ref_cpp: str | Path,
    test_cpp: str | Path,
    gen_py: str | Path,
    trials: int = 200,
) -> dict[str, Any]:
    """Compile both programs and stop at the first differing trial."""
    ref_source = Path(ref_cpp)
    test_source = Path(test_cpp)
    ref_exe = _unique_executable(ref_source)
    test_exe = _unique_executable(test_source)

    try:
        ok, msg = compile_cpp(ref_source, ref_exe)
        assert ok, f"reference failed to compile:\n{msg}"

        ok, msg = compile_cpp(test_source, test_exe)
        if not ok:
            return {"result": "compile_error", "message": msg}

        result = run_trials(
            ref_exe,
            test_exe,
            load_generator(gen_py),
            trials,
            stop_on_fail=True,
        )
        first_fail = result["first_fail"]
        if first_fail is not None:
            return {
                "result": "fail",
                "trial": result["first_fail_trial"],
                "status": first_fail["status"],
                "input": first_fail["input"],
                "expected": first_fail["expected"],
                "actual": first_fail["actual"],
            }
        return {"result": "pass", "trials": result["trials_run"]}
    finally:
        retry_io(lambda: ref_exe.unlink(missing_ok=True))
        retry_io(lambda: test_exe.unlink(missing_ok=True))


if __name__ == "__main__":
    import sys

    ref, test, gen = sys.argv[1:4]
    print(stress(ref, test, gen))