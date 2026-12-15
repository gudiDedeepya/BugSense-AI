import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import src.external.import_cc as importer
from src.mutators.base import Mutant


def _fake_mutator(
    category: str, counts: dict[str, int]
) -> tuple[str, Any, str]:
    """Create a category mutator whose candidate count depends on source text."""
    def generate(source: str) -> list[Mutant]:
        return [
            Mutant(
                source=f"{category}-{source}-{index}",
                category=category,
                operator="fake",
                line=index,
                original_snippet="old",
                mutated_snippet="new",
            )
            for index in range(counts.get(source, 0))
        ]

    return category, SimpleNamespace(generate_mutants=generate), category


def test_import_cc_skips_leaks_selects_solutions_and_filters_large_tests(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Import only non-leaking problems, using coverage-aware selection."""
    cc_root = tmp_path / "data" / "external" / "cc"
    keep_dir = cc_root / "safe-problem"
    leak_dir = cc_root / "p01234-leaked-problem"
    low_dir = cc_root / "too-few-candidates"
    for problem_dir in (keep_dir, leak_dir, low_dir):
        problem_dir.mkdir(parents=True)

    sources = {
        "correct_01.cpp": "general",
        "correct_02.cpp": "reset",
        "correct_03.cpp": "overflow",
        "correct_04.cpp": "other",
    }
    for filename, tag in sources.items():
        (keep_dir / filename).write_text(tag, encoding="utf-8")
    (leak_dir / "correct_01.cpp").write_text("leaked", encoding="utf-8")
    (low_dir / "correct_01.cpp").write_text("small", encoding="utf-8")

    tests = [
        {"input": "x" * (20 * 1024 + 1), "output": "too large"},
        *[
            {"input": f"case-{index}\n", "output": f"answer-{index}\n"}
            for index in range(31)
        ],
    ]
    (keep_dir / "tests.json").write_text(
        json.dumps(tests), encoding="utf-8"
    )
    (leak_dir / "tests.json").write_text("[]", encoding="utf-8")
    (low_dir / "tests.json").write_text("[]", encoding="utf-8")

    real_test_dir = tmp_path / "data" / "real_test"
    real_test_dir.mkdir(parents=True)
    (real_test_dir / "real_test_v1.csv").write_text(
        "problem_id,label\np01234,off_by_one\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        importer,
        "_discover_mutators",
        lambda: [
            _fake_mutator("array_indexing", {"general": 16}),
            _fake_mutator("missing_reset", {"reset": 1}),
            _fake_mutator("integer_overflow", {"overflow": 1}),
            _fake_mutator("off_by_one", {"other": 3, "small": 2, "leaked": 30}),
        ],
    )

    imported, skipped = importer.import_cc(tmp_path, cc_root)

    assert skipped == 1
    assert imported == [
        {
            "problem": "cc_safe-problem",
            "solutions_copied": 3,
            "tests_written": 30,
        }
    ]
    output_dir = tmp_path / "data" / "correct" / "cc_safe-problem"
    assert [path.name for path in sorted(output_dir.glob("sol_*.cpp"))] == [
        "sol_01.cpp",
        "sol_02.cpp",
        "sol_03.cpp",
    ]
    assert [
        (output_dir / f"sol_{index:02d}.cpp").read_text(encoding="utf-8")
        for index in range(1, 4)
    ] == ["general", "reset", "overflow"]
    written_tests = json.loads(
        (tmp_path / "data" / "tests" / "cc_safe-problem.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(written_tests) == 30
    assert written_tests[0]["input"] == "case-0\n"
    assert not (tmp_path / "data" / "correct" / "cc_p01234-leaked-problem").exists()
    assert not (tmp_path / "data" / "correct" / "cc_too-few-candidates").exists()
