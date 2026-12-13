from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import src.runner as runner
from src.runner import CHECKED_FLAGS, compile_cpp, run_exe


def test_sum_array():
    src = Path("data/correct/sum_array/sol_01.cpp")
    exe = Path("tmp/sum_array.exe")
    ok, msg = compile_cpp(src, exe)
    assert ok, msg
    status, out = run_exe(exe, "3\n1 2 3\n")
    assert status == "ok"
    assert out.strip() == "6"


def test_compile_cpp_includes_optional_extra_flags(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Pass optional compiler flags through to g++."""
    captured: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        """Capture the command and return a successful compiler result."""
        captured["command"] = command
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    compiled, message = compile_cpp(
        tmp_path / "source.cpp", tmp_path / "program.exe", CHECKED_FLAGS
    )

    assert compiled
    assert message == ""
    assert "-D_GLIBCXX_DEBUG" in captured["command"]


def test_bounds_probe_accepts_nonzero_exit_and_caches_result(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Treat a failed probe execution as active checking and run it once."""
    monkeypatch.setattr(runner, "_bounds_checking_result", None)
    compile_calls = 0
    run_calls = 0

    def compile_probe(
        source: Path,
        executable: Path,
        extra_flags: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Record the probe compilation and its checked flags."""
        nonlocal compile_calls
        compile_calls += 1
        assert extra_flags == CHECKED_FLAGS
        return True, ""

    def run_probe(
        executable: Path,
        input_text: str,
        timeout: float = 2.0,
    ) -> tuple[str, str]:
        """Represent the non-zero exit from checked vector access."""
        nonlocal run_calls
        run_calls += 1
        return "runtime_error", ""

    monkeypatch.setattr(runner, "compile_cpp", compile_probe)
    monkeypatch.setattr(runner, "run_exe", run_probe)

    assert runner.probe_bounds_checking(tmp_path) is True
    assert runner.probe_bounds_checking(tmp_path / "not_used") is True
    assert compile_calls == 1
    assert run_calls == 1


def test_bounds_probe_warns_when_checked_build_is_inactive(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """Warn when the bounds-check probe program exits successfully."""
    monkeypatch.setattr(runner, "_bounds_checking_result", None)

    def compile_without_debug_mode(
        source: Path,
        executable: Path,
        extra_flags: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Pretend compilation succeeds without implementing debug mode."""
        return True, ""

    def run_without_debug_mode(
        executable: Path,
        input_text: str,
        timeout: float = 2.0,
    ) -> tuple[str, str]:
        """Pretend the out-of-bounds probe exits successfully."""
        return "ok", "3"

    monkeypatch.setattr(
        runner,
        "compile_cpp",
        compile_without_debug_mode,
    )
    monkeypatch.setattr(runner, "run_exe", run_without_debug_mode)

    assert runner.probe_bounds_checking(tmp_path) is False
    assert (
        "bounds checking is not active on this compiler; "
        "out-of-bounds mutants will remain unstable"
    ) in capsys.readouterr().out


def test_retry_io_succeeds_after_two_permission_errors(
    monkeypatch: Any,
) -> None:
    """Retry transient permission errors and grow the delay each time."""
    calls = 0
    delays: list[float] = []

    def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("temporarily locked")
        return "done"

    monkeypatch.setattr(runner, "sleep", delays.append)

    assert runner.retry_io(operation) == "done"
    assert calls == 3
    assert delays == [0.25, 0.375]


def test_retry_io_reraises_after_all_attempts_fail(
    monkeypatch: Any,
) -> None:
    """Re-raise the final I/O error when all retry attempts are exhausted."""
    calls = 0
    delays: list[float] = []

    def operation() -> None:
        nonlocal calls
        calls += 1
        raise PermissionError("still locked")

    monkeypatch.setattr(runner, "sleep", delays.append)

    with pytest.raises(PermissionError, match="still locked"):
        runner.retry_io(operation, attempts=3, delay=0.1)

    assert calls == 3
    assert delays == pytest.approx([0.1, 0.15])