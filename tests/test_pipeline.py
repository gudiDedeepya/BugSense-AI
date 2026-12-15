"""Tests for the end-to-end dataset pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import src.pipeline as pipeline
from src.mutators.base import Mutant
from src.pipeline import check_reference, main, run_pipeline
from src.runner import probe_bounds_checking
from src.stress import load_generator


_GENERATOR_SOURCE = """def generate() -> str:
    \"\"\"Return a small input for the test program.\"\"\"
    return "1\\n"
"""
_VALID_SOLUTION = """#include <iostream>
int main() {
    long long value;
    std::cin >> value;
    std::cout << value << '\\n';
}
"""


def _fake_mutators(
    candidate_counts: list[int],
) -> list[tuple[str, Any, str]]:
    """Create mutators whose candidates have unique source and line values."""
    mutators = []
    for index, count in enumerate(candidate_counts):
        category = f"category_{index}"
        candidates = [
            Mutant(
                source=f"{category}:{line}",
                category=category,
                operator="fake",
                line=line,
                original_snippet="old",
                mutated_snippet="new",
            )
            for line in range(1, count + 1)
        ]
        module = SimpleNamespace(
            generate_mutants=lambda source, candidates=candidates: candidates
        )
        mutators.append((category, module, category))
    return mutators


def test_mutant_selection_round_robins_equal_candidate_lists() -> None:
    selected, summary = pipeline._select_mutants_for_solution(
        "fake_problem",
        Path("sol_01.cpp"),
        "source",
        _fake_mutators([30] * 5),
        40,
    )

    assert len(selected) == 40
    assert [count for _category, _candidates, count in summary] == [8] * 5


def test_mutant_selection_lets_short_list_exhaust_before_sharing_rest() -> None:
    selected, summary = pipeline._select_mutants_for_solution(
        "fake_problem",
        Path("sol_01.cpp"),
        "source",
        _fake_mutators([3, 30, 30, 30, 30]),
        40,
    )

    selected_counts = [count for _category, _candidates, count in summary]
    assert len(selected) == 40
    assert selected_counts[0] == 3
    assert selected_counts[1:] == [10, 9, 9, 9]


def test_mutant_selection_is_deterministic() -> None:
    mutators = _fake_mutators([30] * 5)

    first, _first_summary = pipeline._select_mutants_for_solution(
        "fake_problem", Path("sol_01.cpp"), "source", mutators, 17
    )
    second, _second_summary = pipeline._select_mutants_for_solution(
        "fake_problem", Path("sol_01.cpp"), "source", mutators, 17
    )

    assert [(mutant.category, mutant.line) for mutant in first] == [
        (mutant.category, mutant.line) for mutant in second
    ]


def test_mutant_selection_spreads_across_candidate_line_range() -> None:
    selected, _summary = pipeline._select_mutants_for_solution(
        "fake_problem",
        Path("sol_01.cpp"),
        "source",
        _fake_mutators([100]),
        10,
    )
    selected_lines = [mutant.line for mutant in selected]

    assert len(selected_lines) == 10
    assert min(selected_lines) <= 20
    assert max(selected_lines) >= 80
    assert max(selected_lines) - min(selected_lines) >= 70


def test_solution_selection_covers_reset_and_overflow_candidates() -> None:
    selected = pipeline._choose_solution_indices(
        [
            {"array_indexing": 80},
            {"missing_reset": 2},
            {"integer_overflow": 3},
            {"array_indexing": 50},
        ]
    )

    assert selected == [0, 1, 2]


def test_one_solution_can_cover_both_required_mutator_categories() -> None:
    selected = pipeline._choose_solution_indices(
        [
            {"missing_reset": 1, "integer_overflow": 1},
            {"array_indexing": 100},
            {"off_by_one": 50},
            {"array_indexing": 20},
        ]
    )

    assert selected == [0, 1, 2]


def test_generation_selects_three_solutions_with_required_class_coverage(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Apply class coverage and candidate-count ranking during generation."""
    problem_dir = tmp_path / "data" / "correct" / "coverage"
    problem_dir.mkdir(parents=True)
    sources = {
        "sol_01.cpp": "general",
        "sol_02.cpp": "reset",
        "sol_03.cpp": "overflow",
        "sol_04.cpp": "other",
    }
    solutions = []
    for filename, tag in sources.items():
        solution = problem_dir / filename
        solution.write_text(tag, encoding="utf-8")
        solutions.append(solution)

    def fake_mutator(
        category: str, counts: dict[str, int]
    ) -> tuple[str, Any, str]:
        def generate(source: str) -> list[Mutant]:
            return [
                Mutant(
                    source=f"{category}-{source}-{line}",
                    category=category,
                    operator="fake",
                    line=line,
                    original_snippet="old",
                    mutated_snippet="new",
                )
                for line in range(1, counts.get(source, 0) + 1)
            ]

        return category, SimpleNamespace(generate_mutants=generate), category

    monkeypatch.setattr(
        pipeline,
        "_discover_mutators",
        lambda: [
            fake_mutator("array_indexing", {"general": 30, "other": 20}),
            fake_mutator("missing_reset", {"reset": 1}),
            fake_mutator("integer_overflow", {"overflow": 1}),
        ],
    )

    _generated, counts, selected = pipeline.generate_for_problem(
        "coverage", solutions, tmp_path, max_per_file=40
    )

    assert [path.name for path in selected] == [
        "sol_01.cpp",
        "sol_02.cpp",
        "sol_03.cpp",
    ]
    assert counts["missing_reset"] == 1
    assert counts["integer_overflow"] == 1


def test_pipeline_skips_generator_reference_check_for_saved_tests(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Run test-file-backed problems without a brute/generator self-check."""
    problem = "cc_saved"
    correct_dir = tmp_path / "data" / "correct" / problem
    correct_dir.mkdir(parents=True)
    solution = correct_dir / "sol_01.cpp"
    solution.write_text(_VALID_SOLUTION, encoding="utf-8")
    tests_dir = tmp_path / "data" / "tests"
    tests_dir.mkdir()
    (tests_dir / f"{problem}.json").write_text(
        '[{"input":"1\\n","output":"1\\n"}]\n',
        encoding="utf-8",
    )

    def reject_reference_check(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("saved-test problems must skip generator checks")

    monkeypatch.setattr(pipeline, "probe_bounds_checking", lambda *_args: True)
    monkeypatch.setattr(pipeline, "check_reference", reject_reference_check)
    monkeypatch.setattr(
        pipeline,
        "generate_for_problem",
        lambda _problem, solutions, _base_dir, max_per_file=40: (
            0,
            pipeline.Counter(),
            list(solutions),
        ),
    )
    monkeypatch.setattr(pipeline, "validate_problem", lambda *_args, **_kwargs: [])

    result = run_pipeline(
        tmp_path, problems=[problem], trials=1, skip_build=True
    )

    assert result["problems"][0].solutions_used == 1


def _create_problem(
    base_dir: Path,
    name: str,
    solution: str = _VALID_SOLUTION,
    generator: str = _GENERATOR_SOURCE,
) -> None:
    """Create one fake problem's solution and generator files."""
    solution_dir = base_dir / "data" / "correct" / name
    generator_dir = base_dir / "data" / "generators"
    solution_dir.mkdir(parents=True, exist_ok=True)
    generator_dir.mkdir(parents=True, exist_ok=True)
    (solution_dir / "sol_01.cpp").write_text(solution, encoding="utf-8")
    if generator is not None:
        (generator_dir / f"{name}.py").write_text(generator, encoding="utf-8")


def _write_solution(base_dir: Path, problem: str, filename: str, source: str) -> Path:
    """Write an additional solution for a test problem."""
    solution_path = base_dir / "data" / "correct" / problem / filename
    solution_path.write_text(source, encoding="utf-8")
    return solution_path


def _solution_with_result(expression: str) -> str:
    """Return a C++ solution that prints an expression based on its input."""
    return f"""#include <iostream>
int main() {{
    int value;
    std::cin >> value;
    std::cout << {expression} << '\\n';
}}
"""


def test_missing_generator_is_skipped_with_warning(
    tmp_path: Path, capsys: Any
) -> None:
    """Skip a problem without a matching generator."""
    _create_problem(tmp_path, "missing", generator=None)

    result = run_pipeline(
        tmp_path, problems=["missing"], trials=2, seed=0, skip_build=True
    )

    assert result["problems"][0].solutions_used == 0
    assert "generator not found" in capsys.readouterr().out


def test_nondeterministic_solution_fails_self_check(tmp_path: Path) -> None:
    """Reject a solution whose output changes between repeated runs."""
    nondeterministic = """#include <cstdlib>
#include <ctime>
#include <iostream>
    #include <sys/time.h>
int main() {
        timeval now{};
        gettimeofday(&now, nullptr);
        std::srand(static_cast<unsigned int>(std::time(nullptr) ^ now.tv_usec));
    std::cout << std::rand() << '\\n';
}
"""
    _create_problem(tmp_path, "randomized", solution=nondeterministic)
    generate = load_generator(tmp_path / "data" / "generators" / "randomized.py")

    usable, excluded = check_reference(
        "randomized", tmp_path, generate, trials=1, timeout=3.0
    )

    assert usable == []
    assert excluded == [tmp_path / "data" / "correct" / "randomized" / "sol_01.cpp"]


def test_reference_out_of_bounds_is_rejected_by_checked_self_check(
    tmp_path: Path, capsys: Any
) -> None:
    """Reject a solution whose vector access trips checked-build debug mode."""
    if not probe_bounds_checking(tmp_path):
        pytest.skip("compiler does not implement _GLIBCXX_DEBUG")
    out_of_bounds_solution = """#include <bits/stdc++.h>
using namespace std;
int main() {
    int n;
    cin >> n;
    vector<int> values(n);
    for (int i = 0; i < n; ++i) cin >> values[i];
    cout << values[n] << '\\n';
}
"""
    generator = """def generate() -> str:
    \"\"\"Return a non-empty vector input.\"\"\"
    return "3\\n1 2 3\\n"
"""
    _create_problem(
        tmp_path,
        "bounds",
        solution=out_of_bounds_solution,
        generator=generator,
    )

    result = run_pipeline(
        tmp_path, problems=["bounds"], trials=1, seed=0, skip_build=True
    )

    assert result["problems"][0].solutions_used == 0
    output = capsys.readouterr().out
    assert "reference aborts under bounds checking" in output
    assert "Skipping" in output


def test_three_solutions_exclude_only_the_minority_solution(
    tmp_path: Path, capsys: Any
) -> None:
    """Use per-input majority outputs and reject only the dissenting solution."""
    _create_problem(tmp_path, "three")
    second = _write_solution(
        tmp_path, "three", "sol_02.cpp", _solution_with_result("value")
    )
    third = _write_solution(
        tmp_path, "three", "sol_03.cpp", _solution_with_result("value + 1")
    )
    generate = load_generator(tmp_path / "data" / "generators" / "three.py")

    accepted, excluded = check_reference(
        "three", tmp_path, generate, trials=1
    )

    assert [path.name for path in accepted] == ["sol_01.cpp", "sol_02.cpp"]
    assert excluded == [third]
    output = capsys.readouterr().out
    assert "excluding sol_03.cpp" in output
    assert "input='1\\n'" in output
    assert "majority='1'" in output
    assert second in accepted


def test_two_disagreeing_solutions_are_both_excluded(
    tmp_path: Path, capsys: Any
) -> None:
    """Reject both programs when two valid solutions cannot arbitrate."""
    _create_problem(tmp_path, "two")
    second = _write_solution(
        tmp_path, "two", "sol_02.cpp", _solution_with_result("value + 1")
    )
    generate = load_generator(tmp_path / "data" / "generators" / "two.py")

    accepted, excluded = check_reference(
        "two", tmp_path, generate, trials=1
    )

    assert accepted == []
    assert [path.name for path in excluded] == ["sol_01.cpp", "sol_02.cpp"]
    output = capsys.readouterr().out
    assert "problem two: solutions disagree and cannot be arbitrated; fix or remove one" in output
    assert "input='1\\n'" in output
    assert "sol_01.cpp='1\\n'" in output
    assert "sol_02.cpp='2\\n'" in output
    assert second in excluded


def test_keep_disagreeing_preserves_both_solutions_and_cli_flag(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """Keep disagreements with the override and ensure the CLI forwards it."""
    _create_problem(tmp_path, "keep")
    second = _write_solution(
        tmp_path, "keep", "sol_02.cpp", _solution_with_result("value + 1")
    )
    generate = load_generator(tmp_path / "data" / "generators" / "keep.py")

    accepted, excluded = check_reference(
        "keep", tmp_path, generate, trials=1, keep_disagreeing=True
    )

    assert [path.name for path in accepted] == ["sol_01.cpp", "sol_02.cpp"]
    assert excluded == []
    assert "kept by --keep-disagreeing" in capsys.readouterr().out

    captured: dict[str, Any] = {}

    def fake_run_pipeline(base_dir: Path, **options: Any) -> dict[str, Any]:
        """Capture CLI options without running the repository pipeline."""
        captured.update(options)
        return {}

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)
    assert main(["--problems", "keep", "--keep-disagreeing"]) == 0
    assert captured["keep_disagreeing"] is True
    assert second.exists()


def test_valid_problem_generates_and_validates_mutants(
    tmp_path: Path, capsys: Any
) -> None:
    """Run a valid problem through mutant generation and validation."""
    _create_problem(tmp_path, "tiny")

    result = run_pipeline(
        tmp_path, problems=["tiny"], trials=2, seed=0, skip_build=True
    )

    mutant_dir = tmp_path / "data" / "mutants" / "tiny"
    assert result["problems"][0].mutants_generated > 0
    problem_result = result["problems"][0]
    assert problem_result.compile_calls == 3
    assert problem_result.program_launches == 104
    assert problem_result.launches_saved == (
        problem_result.mutants_generated * 2 * 2 - 4
    )
    assert problem_result.input_generation_seconds > 0
    summary = capsys.readouterr().out
    assert "(3 compiles)" in summary
    assert "(104 launches)" in summary
    assert "input gen" in summary
    assert "stability:" in summary
    assert (mutant_dir / "meta.jsonl").is_file()
    assert (mutant_dir / "validated.jsonl").is_file()
    records = [
        json.loads(line)
        for line in (mutant_dir / "validated.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert records


def test_no_stability_check_cli_records_null_stability(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Run a tiny problem through the CLI without checking mutant stability."""
    generator = """def generate() -> str:
    \"\"\"Return inputs that expose a swapped addition operator.\"\"\"
    return "7 2\\n"
"""
    solution = """#include <iostream>
int main() {
    long long a, b;
    std::cin >> a >> b;
    std::cout << a + b << '\\n';
}
"""
    _create_problem(
        tmp_path, "no_stability", solution=solution, generator=generator
    )

    original_pipeline_file = pipeline.__file__
    original_run_pipeline = run_pipeline

    def run_in_fake_project(base_dir: Path, **options: Any) -> dict[str, Any]:
        """Use real mutator discovery while running in the fake project."""
        with monkeypatch.context() as context:
            context.setattr(pipeline, "__file__", original_pipeline_file)
            return original_run_pipeline(base_dir, **options)

    monkeypatch.setattr(
        pipeline, "__file__", str(tmp_path / "src" / "pipeline.py")
    )
    monkeypatch.setattr(pipeline, "run_pipeline", run_in_fake_project)

    assert main(
        [
            "--problems",
            "no_stability",
            "--trials",
            "1",
            "--workers",
            "1",
            "--stage-a",
            "1",
            "--skip-build",
            "--no-stability-check",
        ]
    ) == 0

    validated_path = (
        tmp_path / "data" / "mutants" / "no_stability" / "validated.jsonl"
    )
    records = [
        json.loads(line)
        for line in validated_path.read_text(encoding="utf-8").splitlines()
    ]
    killed_records = [record for record in records if record["validated"]]

    assert killed_records
    assert all(
        "stable" in record and record["stable"] is None
        for record in killed_records
    )


def test_error_in_one_problem_does_not_stop_the_next(tmp_path: Path) -> None:
    """Continue processing after a generator raises for one problem."""
    broken_generator = """def generate() -> str:
    \"\"\"Raise to simulate a broken problem generator.\"\"\"
    raise RuntimeError("generator failed")
"""
    _create_problem(tmp_path, "broken", generator=broken_generator)
    _create_problem(tmp_path, "healthy")

    result = run_pipeline(
        tmp_path,
        problems=["broken", "healthy"],
        trials=2,
        seed=0,
        skip_build=True,
    )

    assert result["problems"][0].error is not None
    assert result["problems"][1].error is None
    assert result["problems"][1].mutants_generated > 0
    assert (tmp_path / "data" / "mutants" / "healthy" / "validated.jsonl").exists()
