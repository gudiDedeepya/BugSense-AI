import subprocess
from pathlib import Path


def compile_cpp(source: Path, out: Path) -> tuple[bool, str]:
    """Compile a C++ file. Returns (success, compiler_message)."""
    result = subprocess.run(
        ["g++", "-O2", "-std=c++17", str(source), "-o", str(out)],
        capture_output=True, text=True,
    )
    return result.returncode == 0, result.stderr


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