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
    mutant_source: str,
    generator_source: str = _RANDOM_GENERATOR,
) -> Path:
    """Create isolated data files and one mutant metadata record."""
    data_dir = root / "data"
    problem_dir = data_dir / "mutants" / "tiny"
    generator_dir = data_dir / "generators"
    problem_dir.mkdir(parents=True)
    generator_dir.mkdir(parents=True)

    parent_path = root / "accepted.cpp"
    mutant_path = problem_dir / "mutant.cpp"
    parent_path.write_text(_REFERENCE_SOURCE, encoding="utf-8")
    mutant_path.write_text(mutant_source, encoding="utf-8")
    (generator_dir / "tiny.py").write_text(generator_source, encoding="utf-8")

    metadata: dict[str, Any] = {
        "file": mutant_path.as_posix(),
        "category": "integer_overflow",
        "operator": "test",
        "line": 1,
        "original_snippet": "",
        "mutated_snippet": "",
        "parent": parent_path.as_posix(),
    }
    (problem_dir / "meta.jsonl").write_text(
        json.dumps(metadata) + "\n", encoding="utf-8"
    )
    return data_dir


def _validate(
    data_dir: Path,
    timeout: float = 2.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Validate the test project's single mutant with 20 generated inputs."""
    return validate_problem(
        "tiny",
        trials=20,
        seed=seed,
        data_dir=data_dir,
        timeout=timeout,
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
    assert result["trials_run"] == 20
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
    """Reproduce trial inputs and failure totals for the same seed."""
    mutant = _REFERENCE_SOURCE.replace("std::cout << value", "std::cout << value + 1")
    data_dir = _create_project(tmp_path, mutant)

    first = _validate(data_dir, seed=47)
    second = _validate(data_dir, seed=47)

    assert first["failures"] == second["failures"]
    assert first["failure_rate"] == second["failure_rate"]
