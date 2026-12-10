"""Tests for mutant validation."""

import json
from pathlib import Path
from typing import Any

from src.validate import validate_problem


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
) -> Path:
    """Create isolated data files and mutant metadata records."""
    data_dir = root / "data"
    problem_dir = data_dir / "mutants" / "tiny"
    generator_dir = data_dir / "generators"
    problem_dir.mkdir(parents=True)
    generator_dir.mkdir(parents=True)

    parent_path = root / "accepted.cpp"
    parent_path.write_text(_REFERENCE_SOURCE, encoding="utf-8")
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


def _validate(
    data_dir: Path,
    timeout: float = 2.0,
    seed: int = 0,
    workers: int = 1,
    stage_a: int = 5,
    no_two_stage: bool = False,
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
    )[0]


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


def test_syntax_error_mutant_is_compile_error(tmp_path: Path) -> None:
    """Drop mutants that do not compile."""
    data_dir = _create_project(tmp_path, "int main( {\n")

    result = _validate(data_dir)

    assert result["outcome"] == "compile_error"
    assert result["validated"] is False


def test_infinite_loop_mutant_is_killed_by_timeout(tmp_path: Path) -> None:
    """Detect a mutant that hangs on the first generated input."""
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
