from pathlib import Path
from src.runner import compile_cpp, run_exe


def test_sum_array():
    src = Path("data/correct/sum_array/sol_01.cpp")
    exe = Path("tmp/sum_array.exe")
    ok, msg = compile_cpp(src, exe)
    assert ok, msg
    status, out = run_exe(exe, "3\n1 2 3\n")
    assert status == "ok"
    assert out.strip() == "6"