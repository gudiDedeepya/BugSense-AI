from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    assert "-D_GLIBCXX_ASSERTIONS" in captured["command"]


def test_bounds_probe_warns_when_checked_build_is_inactive(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """Warn when the bounds-check probe program exits successfully."""
    def compile_without_assertions(
        source: Path,
        executable: Path,
        extra_flags: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Pretend compilation succeeds without implementing assertions."""
        return True, ""

    def run_without_assertions(
        executable: Path,
        input_text: str,
        timeout: float = 2.0,
    ) -> tuple[str, str]:
        """Pretend the out-of-bounds probe exits successfully."""
        return "ok", "3"

    monkeypatch.setattr(
        runner,
        "compile_cpp",
        compile_without_assertions,
    )
    monkeypatch.setattr(runner, "run_exe", run_without_assertions)

    assert runner.probe_bounds_checking(tmp_path) is False
    assert (
        "bounds checking is not active on this compiler; "
        "out-of-bounds mutants will remain unstable"
    ) in capsys.readouterr().out