"""C++ build and execution helpers.

Debug mode does not cover raw C arrays such as ``int a[10]`` and makes vector
accesses slower, which is acceptable for validation.
"""

import subprocess
import tempfile
import threading
from pathlib import Path


CHECKED_FLAGS = ["-D_GLIBCXX_DEBUG"]
_BOUNDS_PROBE_WARNING = (
    "Warning: bounds checking is not active on this compiler; "
    "out-of-bounds mutants will remain unstable"
)
_bounds_checking_result: bool | None = None
_bounds_checking_lock = threading.Lock()


def compile_cpp(
    source: Path,
    out: Path,
    extra_flags: list[str] | None = None,
) -> tuple[bool, str]:
    """Compile a C++ file with optional extra flags."""
    command = ["g++", "-O2", "-std=c++17", *(extra_flags or [])]
    command.extend([str(source), "-o", str(out)])
    result = subprocess.run(
        command,
        capture_output=True, text=True,
    )
    return result.returncode == 0, result.stderr


def probe_bounds_checking(temp_root: Path | None = None) -> bool:
    """Probe whether CHECKED_FLAGS abort on an out-of-bounds vector access."""
    global _bounds_checking_result
    if _bounds_checking_result is not None:
        return _bounds_checking_result

    with _bounds_checking_lock:
        if _bounds_checking_result is not None:
            return _bounds_checking_result
        _bounds_checking_result = _run_bounds_checking_probe(temp_root)
        return _bounds_checking_result


def _run_bounds_checking_probe(temp_root: Path | None) -> bool:
    """Compile and run the checked-build bounds probe."""
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="bounds_probe_",
        dir=temp_root,
    ) as temporary_directory:
        directory = Path(temporary_directory)
        source = directory / "probe.cpp"
        executable = directory / "probe.exe"
        source.write_text(
            "#include <bits/stdc++.h>\n"
            "using namespace std;\n"
            "int main() { vector<int> v(3); cout << v[5]; }\n",
            encoding="utf-8",
        )
        try:
            compiled, _message = compile_cpp(source, executable, CHECKED_FLAGS)
        except OSError:
            compiled = False
        if compiled:
            try:
                status, _output = run_exe(executable, "", timeout=5.0)
            except OSError:
                status = "launch_error"
            if status == "runtime_error":
                return True

    print(_BOUNDS_PROBE_WARNING)
    return False


def run_exe(exe: Path, input_text: str, timeout: float = 2.0) -> tuple[str, str]:
    """Run a compiled program on input.
    Returns (status, stdout); status is 'ok', 'timeout', or 'runtime_error'."""
    try:
        r = subprocess.run(
            [str(exe)], input=input_text, capture_output=True,
            text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "timeout", ""
    if r.returncode != 0:
        return "runtime_error", r.stdout
    return "ok", r.stdout