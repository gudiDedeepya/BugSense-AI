import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import src.runner as runner
from src.runner import CHECKED_FLAGS, compile_cpp, run_exe


@pytest.mark.skipif(runner.os.name == "nt", reason="requires non-Windows import")
def test_import_runner_skips_windows_error_mode_on_non_windows(
    monkeypatch: Any,
) -> None:
    """Importing runner on non-Windows must not call the Windows API."""
    calls: list[int] = []
    fake_kernel32 = SimpleNamespace(
        SetErrorMode=lambda mode: calls.append(mode) or 0
    )
    monkeypatch.setattr(
        runner.ctypes,
        "windll",
        SimpleNamespace(kernel32=fake_kernel32),
        raising=False,
    )

    importlib.reload(runner)

    assert calls == []


@pytest.mark.parametrize("fail_on_call", [1, 2])
def test_windows_error_mode_suppression_never_raises(
    monkeypatch: Any, fail_on_call: int
) -> None:
    """Ignore errors from reading or setting the Windows error mode."""
    calls: list[int] = []

    def set_error_mode(mode: int) -> int:
        calls.append(mode)
        if len(calls) == fail_on_call:
            raise OSError("SetErrorMode failed")
        return 0x0100

    monkeypatch.setattr(
        runner.ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(SetErrorMode=set_error_mode)),
        raising=False,
    )

    runner._suppress_windows_error_dialogs()

    assert calls[0] == 0
    if fail_on_call == 1:
        assert calls == [0]
    else:
        assert calls == [0, 0x8103]


def test_sum_array(tmp_path: Path) -> None:
    src = Path("data/correct/sum_array/sol_01.cpp")
    exe = tmp_path / "sum_array.exe"
    ok, msg = compile_cpp(src, exe)
    assert ok, msg
    status, out = run_exe(exe, "3\n1 2 3\n")
    assert status == "ok"
    assert out.strip() == "6"


def test_compile_cpp_creates_nested_output_directory(tmp_path: Path) -> None:
    """Compile successfully when the executable's parent directories are absent."""
    source = tmp_path / "program.cpp"
    source.write_text("#include <iostream>\nint main() { std::cout << 7; }\n")
    output_directory = tmp_path / "not-created" / "nested"
    executable = output_directory / "program.exe"

    assert not output_directory.exists()
    compiled, message = compile_cpp(source, executable)

    assert compiled, message
    assert output_directory.is_dir()
    status, output = run_exe(executable, "")
    assert status == "ok"
    assert output == "7"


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