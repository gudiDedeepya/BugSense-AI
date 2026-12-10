import importlib.util
from pathlib import Path
from src.runner import compile_cpp, run_exe


def load_generator(path):
    spec = importlib.util.spec_from_file_location("gen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate


def stress(ref_cpp, test_cpp, gen_py, trials=200):
    ref_exe, test_exe = Path("tmp/ref.exe"), Path("tmp/test.exe")

    ok, msg = compile_cpp(Path(ref_cpp), ref_exe)
    assert ok, f"reference failed to compile:\n{msg}"

    ok, msg = compile_cpp(Path(test_cpp), test_exe)
    if not ok:
        return {"result": "compile_error", "message": msg}

    generate = load_generator(gen_py)
    for t in range(trials):
        inp = generate()
        _, expected = run_exe(ref_exe, inp)
        status, actual = run_exe(test_exe, inp)
        if status != "ok" or expected.split() != actual.split():
            return {"result": "fail", "trial": t, "status": status,
                    "input": inp, "expected": expected, "actual": actual}
    return {"result": "pass", "trials": trials}


if __name__ == "__main__":
    import sys
    ref, test, gen = sys.argv[1:4]
    print(stress(ref, test, gen))