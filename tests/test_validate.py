"""Tests for mutant validation."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import src.validate as validate_module
from src.validate import validate_problem
from src.runner import probe_bounds_checking


@pytest.mark.parametrize(
    ("initial_status", "initial_stdout", "repeated_runs", "expected"),
    [
        (
            "runtime_error",
            "partial output",
            [("timeout", ""), ("runtime_error", "other output")],
            (True, None),
        ),
        (
            "runtime_error",
            "",
            [("ok", "normal output")],
            (False, "completes normally on some runs"),
        ),
        (
            "ok",
            "wrong answer",
            [("ok", "different answer")],
            (False, "output differs between repeated runs"),
        ),
        (
            "ok",
            "wrong answer",
            [("ok", "wrong answer\n")],
            (True, None),
        ),
    ],
)
def test_repeated_run_stability_rules(
    initial_status: str,
    initial_stdout: str,
    repeated_runs: list[tuple[str, str]],
    expected: tuple[bool, str | None],
) -> None:
    assert validate_module._repeated_runs_are_stable(
        initial_status, initial_stdout, repeated_runs
    ) == expected


_REFERENCE_SOURCE = """#include <iostream>
int main() {
    int value;
    if (!(std::cin >> value)) return 0;
    std::cout << value << '\\n';
}
"""
_RANDOM_GENERATOR = """import random

def generate() -> str:
    \"\"\"Return a small random integer input.\"\"\"
    return f"{random.randint(0, 100)}\\n"
"""


def _create_project(
    root: Path,
    mutant_source: str | None = None,
    generator_source: str = _RANDOM_GENERATOR,
    mutants: list[tuple[str, str]] | None = None,
    reference_source: str = _REFERENCE_SOURCE,
) -> Path:
    """Create isolated data files and mutant metadata records."""
    data_dir = root / "data"
    problem_dir = data_dir / "mutants" / "tiny"
    generator_dir = data_dir / "generators"
    problem_dir.mkdir(parents=True)
    generator_dir.mkdir(parents=True)

    parent_path = root / "accepted.cpp"
    parent_path.write_text(reference_source, encoding="utf-8")
    (generator_dir / "tiny.py").write_text(generator_source, encoding="utf-8")

    if mutants is None:
        if mutant_source is None:
            raise ValueError("mutant_source is required when mutants are omitted")
        mutants = [("mutant.cpp", mutant_source)]
    metadata_records: list[dict[str, Any]] = []
    for filename, source in mutants:
        mutant_path = problem_dir / filename
        mutant_path.write_text(source, encoding="utf-8")
        metadata_records.append(
            {
                "file": mutant_path.as_posix(),
                "category": "integer_overflow",
                "operator": "test",
                "line": 1,
                "original_snippet": "",
                "mutated_snippet": "",
                "parent": parent_path.as_posix(),
            }
        )
    (problem_dir / "meta.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in metadata_records),
        encoding="utf-8",
    )
    return data_dir


def _create_tests_mode_project(
    root: Path,
    mutant_source: str,
    tests: list[dict[str, str]],
) -> Path:
    """Create a test-file-backed validation project without a generator."""
    data_dir = _create_project(root, mutant_source)
    (data_dir / "generators" / "tiny.py").unlink()
    tests_dir = data_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "tiny.json").write_text(
        json.dumps(tests), encoding="utf-8"
    )
    return data_dir


def _validate(
    data_dir: Path,
    timeout: float | None = None,
    seed: int = 0,
    workers: int = 1,
    stage_a: int = 5,
    no_two_stage: bool = False,
    stability_check: bool = True,
    plain_build: bool = False,
) -> dict[str, Any]:
    """Validate the test project's single mutant with 20 generated inputs."""
    return validate_problem(
        "tiny",
        trials=20,
        seed=seed,
        data_dir=data_dir,
        timeout=timeout,
        workers=workers,
        stage_a=stage_a,
        no_two_stage=no_two_stage,
        stability_check=stability_check,
        plain_build=plain_build,
    )[0]


def test_tests_mode_uses_saved_outputs_and_first_ten_tests(
    tmp_path: Path,
) -> None:
    """Use expected outputs directly and cap Stage A at ten saved tests."""
    mutant = _REFERENCE_SOURCE.replace(
        "std::cout << value", "std::cout << value + 1"
    )
    tests = [
        {"input": f"{index}\n", "output": f"{index}\n"}
        for index in range(12)
    ]
    data_dir = _create_tests_mode_project(tmp_path, mutant, tests)

    result = validate_problem(
        "tiny",
        trials=200,
        data_dir=data_dir,
        workers=1,
        stage_a=1,
        stability_check=False,
    )[0]

    assert result["outcome"] == "killed_wrong_output"
    assert result["stage_a"] == 10
    assert result["n_total"] == 12
    assert result["trials_run"] == 10
    assert result["failures"] == 10


@pytest.mark.parametrize(
    ("mutant", "expected_outcome", "timeout"),
    [
        (
            "#include <iostream>\nint main() { return 1; }\n",
            "killed_runtime_error",
            5.0,
        ),
        (
            "int main() { while (true) {} }\n",
            "killed_timeout",
            0.2,
        ),
    ],
)
def test_tests_mode_treats_crash_and_timeout_as_kills(
    tmp_path: Path,
    mutant: str,
    expected_outcome: str,
    timeout: float,
) -> None:
    """Classify abnormal executions against saved expected output as kills."""
    tests = [{"input": "1\n", "output": "1\n"}]
    data_dir = _create_tests_mode_project(tmp_path, mutant, tests)

    result = validate_problem(
        "tiny",
        trials=0,
        data_dir=data_dir,
        workers=1,
        timeout=timeout,
        stability_check=False,
    )[0]

    assert result["outcome"] == expected_outcome
    assert result["failures"] == 1


def test_tests_mode_arbitrary_output_byte_is_wrong_output_not_infra_error(
    tmp_path: Path,
) -> None:
    """Replace undecodable stdout bytes and classify the output mismatch."""
    mutant = """#include <iostream>
int main() {
    std::cout.put(static_cast<char>(0x90));
    std::cout << '\\n';
}
"""
    data_dir = _create_tests_mode_project(
        tmp_path,
        mutant,
        [{"input": "", "output": "expected output\\n"}],
    )

    result = validate_problem(
        "tiny",
        trials=0,
        data_dir=data_dir,
        workers=1,
        stability_check=False,
    )[0]

    assert result["outcome"] == "killed_wrong_output"
    assert result["outcome"] != "infra_error"
    assert result["failures"] == 1


def test_behaviorally_identical_mutant_survives(tmp_path: Path) -> None:
    """Classify a mutant matching the reference output as survived."""
    data_dir = _create_project(tmp_path, _REFERENCE_SOURCE)

    result = _validate(data_dir)

    assert result["outcome"] == "survived"
    assert result["validated"] is False
    written = (data_dir / "mutants" / "tiny" / "validated.jsonl").read_text(
        encoding="utf-8"
    )
    assert json.loads(written)["seed"] == 0


def test_wrong_output_mutant_is_killed(tmp_path: Path) -> None:
    """Detect output differences while ignoring whitespace."""
    mutant = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << value + 1")
    data_dir = _create_project(tmp_path, mutant)

    result = _validate(data_dir)

    assert result["outcome"] == "killed_wrong_output"
    assert result["failure_rate"] > 0
    assert result["fail_indices"] == list(range(5))
    assert result["stable"] is True
    assert result["unstable_reason"] is None
    assert result["stability_statuses"] == ["ok"] * 20


def test_checked_build_catches_vector_out_of_bounds(tmp_path: Path) -> None:
    """Turn an out-of-range vector access into a stable runtime failure."""
    if not probe_bounds_checking(tmp_path):
        pytest.skip("compiler does not implement _GLIBCXX_DEBUG")
    generator = """def generate() -> str:
    \"\"\"Return a vector and its values.\"\"\"
    return "3\\n1 2 3\\n"
"""
    reference = """#include <bits/stdc++.h>
using namespace std;
int main() {
    int n;
    cin >> n;
    vector<int> v(n);
    for (int i = 0; i < n; ++i) cin >> v[i];
    cout << v[0] << '\\n';
}
"""
    mutant = reference.replace("cout << v[0]", "cout << v[n]")
    data_dir = _create_project(
        tmp_path,
        mutant,
        generator,
        reference_source=reference,
    )

    result = _validate(data_dir)

    assert result["outcome"] == "killed_runtime_error"
    assert result["stable"] is True
    assert "-D_GLIBCXX_DEBUG" in result["build_flags"]


def test_plain_build_omits_debug_flag(tmp_path: Path) -> None:
    """Record the traditional compiler flags when plain mode is selected."""
    mutant = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << 9999")
    data_dir = _create_project(tmp_path, mutant)

    result = _validate(data_dir, plain_build=True)

    assert result["outcome"] == "killed_wrong_output"
    assert "-D_GLIBCXX_DEBUG" not in result["build_flags"]
    assert result["build_flags"] == "-O2 -std=c++17"


def test_validate_cli_plain_build_flag(
    monkeypatch: Any,
) -> None:
    """Forward plain-build mode and skip its checked-build probe."""
    captured: dict[str, Any] = {}
    probe_calls: list[Path | None] = []

    def fake_validate(problem_name: str, **options: Any) -> list[dict[str, Any]]:
        """Capture validation arguments instead of running a project."""
        captured.update(options)
        return []

    def fake_probe(temp_root: Path | None = None) -> bool:
        """Record checked-build probe invocations."""
        probe_calls.append(temp_root)
        return True

    monkeypatch.setattr(validate_module, "validate_problem", fake_validate)
    monkeypatch.setattr(validate_module, "probe_bounds_checking", fake_probe)

    assert validate_module.main(["tiny", "--plain-build"]) == 0
    assert captured["plain_build"] is True
    assert probe_calls == []

    assert validate_module.main(["tiny"]) == 0
    assert captured["plain_build"] is False
    assert probe_calls == [None]


def test_syntax_error_mutant_is_compile_error(tmp_path: Path) -> None:
    """Drop mutants that do not compile."""
    data_dir = _create_project(tmp_path, "int main( {\n")

    result = _validate(data_dir)

    assert result["outcome"] == "compile_error"
    assert result["validated"] is False
    assert "-D_GLIBCXX_DEBUG" in result["build_flags"]


def test_infinite_loop_mutant_is_killed_by_timeout(tmp_path: Path) -> None:
    """Keep a genuine infinite loop stable after the ten-second re-check."""
    generator = """counter = 0

def generate() -> str:
    \"\"\"Return one timeout-triggering input followed by safe inputs.\"\"\"
    global counter
    counter += 1
    return "1\\n" if counter == 1 else "0\\n"
"""
    mutant = """#include <iostream>
int main() {
    int value;
    std::cin >> value;
    if (value == 1) while (true) {}
    std::cout << value << '\\n';
}
"""
    data_dir = _create_project(tmp_path, mutant, generator)

    result = _validate(data_dir, timeout=1.0)

    assert result["outcome"] == "killed_timeout"
    assert result["trials_run"] == 5
    assert result["failure_rate"] > 0
    assert result["stable"] is True
    assert result["stability_statuses"] == ["timeout"] * 5


def test_sleep_timeout_depends_on_load(tmp_path: Path) -> None:
    """Reject a short sleep that finishes during the longer timeout re-check."""
    generator = """counter = 0

def generate() -> str:
    \"\"\"Return one slow input followed by safe inputs.\"\"\"
    global counter
    counter += 1
    return "1\\n" if counter == 1 else "0\\n"
"""
    mutant = """#include <chrono>
#include <iostream>
int main() {
    int value;
    std::cin >> value;
    if (value == 1) {
        const auto until = std::chrono::steady_clock::now()
            + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < until) {}
    }
    std::cout << value << '\\n';
}
"""
    data_dir = _create_project(tmp_path, mutant, generator)

    result = _validate(data_dir, timeout=1.0)

    assert result["outcome"] == "killed_timeout"
    assert result["stable"] is False
    assert result["unstable_reason"] == "completes normally on some runs"
    assert result["stability_statuses"] == [
        "timeout",
        "timeout",
        "timeout",
        "timeout",
        "ok",
    ]


def test_time_dependent_output_is_unstable(tmp_path: Path) -> None:
    """Reject a wrong result that changes across repeated executions."""
    mutant = """#include <chrono>
#include <iostream>
int main() {
    int value;
    std::cin >> value;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::cout
        << (now % 1000) << ' ' << now
        << '\\n';
}
"""
    data_dir = _create_project(tmp_path, mutant)

    result = _validate(data_dir)

    assert result["outcome"] == "killed_wrong_output"
    assert result["stable"] is False
    assert result["unstable_reason"] == "output differs between repeated runs"
    assert result["stability_statuses"] == ["ok"] * 4


def test_reference_differing_at_o0_is_reference_unstable(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Do not judge a mutant when its reference changes at -O0."""
    mutant = _REFERENCE_SOURCE.replace(
        "std::cout << value", "std::cout << 9999"
    )
    data_dir = _create_project(tmp_path, mutant)
    original_run_exe = validate_module.run_exe

    def run_with_unstable_reference(
        executable: Path, input_text: str, timeout: float = 2.0
    ) -> tuple[str, str]:
        """Return a changed output only for the -O0 reference executable."""
        if executable.name.startswith("O0_reference_"):
            return "ok", "different reference output\\n"
        return original_run_exe(executable, input_text, timeout=timeout)

    monkeypatch.setattr(validate_module, "run_exe", run_with_unstable_reference)

    result = _validate(data_dir)

    assert result["stable"] is False
    assert result["unstable_reason"] == "reference differs at -O0"


def test_no_stability_check_leaves_killed_record_unchecked(tmp_path: Path) -> None:
    """Allow the CLI option to skip stability evaluation."""
    mutant = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << 9999")
    data_dir = _create_project(tmp_path, mutant)

    result = _validate(data_dir, stability_check=False)

    assert result["outcome"] == "killed_wrong_output"
    assert result["stable"] is None
    assert result["unstable_reason"] is None
    assert result["stability_statuses"] == []


def test_recheck_unstable_only_updates_target_rows(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    problem_dir = data_dir / "mutants" / "tiny"
    problem_dir.mkdir(parents=True)
    validated_path = problem_dir / "validated.jsonl"
    target = {
        "file": "mutant.cpp",
        "outcome": "killed_timeout",
        "stable": False,
        "unstable_reason": "old reason",
        "operator": "test_operator",
    }
    untouched_raw = '{ "outcome": "survived", "stable": null }\n'
    validated_path.write_text(
        json.dumps(target) + "\n" + untouched_raw,
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_recheck(
        record: dict[str, Any],
        problem_name: str,
        selected_data_dir: Path,
    ) -> tuple[bool, str | None, list[str]]:
        calls.append(str(record["file"]))
        return True, None, ["runtime_error", "timeout", "runtime_error"]

    monkeypatch.setattr(
        validate_module, "_recheck_record_stability", fake_recheck
    )

    newly_stable = validate_module.recheck_unstable("tiny", data_dir)

    updated_target = json.loads(
        validated_path.read_text(encoding="utf-8").splitlines()[0]
    )
    rewritten_lines = validated_path.read_text(encoding="utf-8").splitlines(
        keepends=True
    )
    assert calls == ["mutant.cpp"]
    assert newly_stable == Counter({("killed_timeout", "test_operator"): 1})
    assert updated_target["stable"] is True
    assert updated_target["unstable_reason"] is None
    assert updated_target["stability_statuses"] == [
        "runtime_error",
        "timeout",
        "runtime_error",
    ]
    assert rewritten_lines[1] == untouched_raw


def test_recheck_unstable_cli_option(
    monkeypatch: Any,
) -> None:
    problems: list[str] = []
    monkeypatch.setattr(
        validate_module,
        "recheck_unstable",
        lambda problem: problems.append(problem) or Counter(),
    )

    assert validate_module.main(["--recheck-unstable", "tiny"]) == 0
    assert problems == ["tiny"]


def test_mutant_infrastructure_error_does_not_stop_other_mutants(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """Keep validating other mutants after one executable cannot launch."""
    data_dir = _create_project(
        tmp_path,
        mutants=[
            ("faulty.cpp", _REFERENCE_SOURCE),
            ("survivor.cpp", _REFERENCE_SOURCE),
        ],
    )
    original_run_exe = validate_module.run_exe

    def run_with_locked_mutant(
        executable: Path, input_text: str, timeout: float = 2.0
    ) -> tuple[str, str]:
        """Raise an I/O error only when launching the named mutant."""
        if executable.name.startswith("faulty_"):
            raise PermissionError("temporarily locked")
        return original_run_exe(executable, input_text, timeout=timeout)

    monkeypatch.setattr(validate_module, "run_exe", run_with_locked_mutant)

    records = validate_problem(
        "tiny",
        trials=5,
        data_dir=data_dir,
        workers=1,
        stability_check=False,
    )
    by_name = {Path(record["file"]).name: record for record in records}

    assert by_name["faulty.cpp"]["outcome"] == "infra_error"
    assert by_name["faulty.cpp"]["validated"] is False
    assert "PermissionError: temporarily locked" in by_name["faulty.cpp"]["error"]
    assert by_name["survivor.cpp"]["outcome"] == "survived"
    assert "Warning: mutant" in capsys.readouterr().out


def test_crashing_mutant_is_killed(tmp_path: Path) -> None:
    """Classify a nonzero process exit as a runtime error."""
    mutant = """#include <iostream>
int main() {
    std::cout << 0;
    return 1;
}
"""
    data_dir = _create_project(tmp_path, mutant)

    result = _validate(data_dir)

    assert result["outcome"] == "killed_runtime_error"
    assert result["failure_rate"] == 1.0


def test_same_seed_repeats_failure_counts(tmp_path: Path) -> None:
    """Reproduce outcomes and failure totals across worker counts."""
    mutant = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << value + 1")
    survivor = _REFERENCE_SOURCE
    data_dir = _create_project(
        tmp_path,
        mutants=[("z_wrong.cpp", mutant), ("a_survivor.cpp", survivor)],
    )

    first = validate_problem(
        "tiny", trials=20, seed=47, data_dir=data_dir, workers=1, stage_a=5
    )
    first_json = (data_dir / "mutants" / "tiny" / "validated.jsonl").read_text(
        encoding="utf-8"
    )
    second = validate_problem(
        "tiny", trials=20, seed=47, data_dir=data_dir, workers=4, stage_a=5
    )
    second_json = (data_dir / "mutants" / "tiny" / "validated.jsonl").read_text(
        encoding="utf-8"
    )
    third = validate_problem(
        "tiny", trials=20, seed=47, data_dir=data_dir, workers=4, stage_a=5
    )

    assert [
        (record["outcome"], record["failures"]) for record in first
    ] == [
        (record["outcome"], record["failures"]) for record in second
    ] == [
        (record["outcome"], record["failures"]) for record in third
    ]
    assert first_json == second_json
    assert [Path(record["file"]).name for record in second] == [
        "a_survivor.cpp",
        "z_wrong.cpp",
    ]


def test_staged_trials_and_cached_reference_launches(tmp_path: Path) -> None:
    """Stop failed mutants at stage A and cache references once per input."""
    wrong = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << value + 1")
    data_dir = _create_project(
        tmp_path,
        mutants=[("wrong.cpp", wrong), ("survivor.cpp", _REFERENCE_SOURCE)],
    )
    timings: dict[str, float | int] = {}

    records = validate_problem(
        "tiny",
        trials=20,
        seed=7,
        data_dir=data_dir,
        workers=4,
        stage_a=5,
        timings=timings,
    )
    by_name = {Path(record["file"]).name: record for record in records}

    assert by_name["wrong.cpp"]["trials_run"] == 5
    assert by_name["survivor.cpp"]["trials_run"] == 20
    assert by_name["wrong.cpp"]["stage_a"] == 5
    assert by_name["survivor.cpp"]["n_total"] == 20
    assert timings["reference_launches"] == 20
    assert timings["program_launches"] == 20 + 5 + 20


def test_no_two_stage_keeps_outcomes(tmp_path: Path) -> None:
    """Run all trials when requested without changing mutant verdicts."""
    wrong = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << value + 1")
    data_dir = _create_project(
        tmp_path,
        mutants=[("wrong.cpp", wrong), ("survivor.cpp", _REFERENCE_SOURCE)],
    )

    staged = validate_problem(
        "tiny", trials=20, seed=13, data_dir=data_dir, workers=2, stage_a=5
    )
    full = validate_problem(
        "tiny",
        trials=20,
        seed=13,
        data_dir=data_dir,
        workers=2,
        stage_a=5,
        no_two_stage=True,
    )

    staged_by_name = {Path(record["file"]).name: record for record in staged}
    full_by_name = {Path(record["file"]).name: record for record in full}
    for name in staged_by_name:
        assert staged_by_name[name]["outcome"] == full_by_name[name]["outcome"]
