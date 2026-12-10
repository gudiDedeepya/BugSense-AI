"""Tests for tree-sitter based off-by-one mutations and shared output writing."""

import json
from pathlib import Path

import pytest

from src.mutators import off_by_one
from src.mutators.base import has_syntax_errors, write_mutants
from src.mutators.off_by_one import generate_mutants


def test_flip_boundary_changes_operator_on_its_line() -> None:
    """Flip a for-condition boundary and record its one-based line."""
    source = "int main() {\n    for (int i = 0; i < n; i++) {}\n}\n"

    mutants = generate_mutants(source)

    mutant = next(item for item in mutants if item.operator == "flip_boundary")
    assert "i <= n" in mutant.source
    assert mutant.line == 2


def test_shift_operators_and_stream_insertion_are_not_mutated() -> None:
    """Ignore shift operators, stream operators, and non-condition expressions."""
    source = """int main() {
    int x = 1;
    if (x << 1) { std::cout << x; }
}
"""

    assert generate_mutants(source) == []


def test_shift_loop_start_changes_declared_literal() -> None:
    """Change a declared for-loop start value from zero to one."""
    source = "int main() { for (int i = 0; i < n; ++i) {} }\n"

    mutants = generate_mutants(source)

    assert any(
        mutant.operator == "shift_loop_start"
        and "for (int i = 1;" in mutant.source
        for mutant in mutants
    )


def test_shift_loop_bound_adds_both_offsets_and_removes_existing_offset() -> None:
    """Perturb a simple bound and remove an existing one-unit offset."""
    source = (
        "void f(int i, int n) {\n"
        "    while (i < n) {}\n"
        "    while (i < n - 1) {}\n"
        "}\n"
    )

    mutants = [
        mutant
        for mutant in generate_mutants(source)
        if mutant.operator == "shift_loop_bound"
    ]

    assert any("i < (n - 1)" in mutant.source for mutant in mutants)
    assert any("i < (n + 1)" in mutant.source for mutant in mutants)
    assert any("i < n)" in mutant.source for mutant in mutants)


def test_shift_index_changes_accesses_but_not_comments() -> None:
    """Shift a subscript index while preserving comment text."""
    source = """int main() {
    // a[j] must remain untouched
    int x = a[i];
}
"""

    mutants = [
        mutant
        for mutant in generate_mutants(source)
        if mutant.operator == "shift_index"
    ]

    assert any("a[i + 1]" in mutant.source for mutant in mutants)
    assert any("a[i - 1]" in mutant.source for mutant in mutants)
    assert all("// a[j] must remain untouched" in mutant.source for mutant in mutants)


def test_loop_macro_definition_skips_source() -> None:
    """Skip macro-expanded loop source whose bounds are not visible."""
    source = "#define rep(i, n) for (int i = 0; i < n; ++i)\nint main() {}\n"

    assert generate_mutants(source) == []


def test_identical_mutated_sources_are_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep only one mutant if duplicate sites produce the same source."""
    source = "int main() { if (i < n) {} }\n"
    site = off_by_one.find_sites(source)[0]
    monkeypatch.setattr(off_by_one, "find_sites", lambda _source: [site, site])

    mutants = generate_mutants(source)

    assert len(mutants) == 1


def test_mutants_are_valid_and_differ_from_source() -> None:
    """Ensure every generated mutant remains parseable and changes the program."""
    source = "int main() { for (int i = 0; i < n; ++i) { a[i]; } }\n"

    mutants = generate_mutants(source)

    assert mutants
    assert all(mutant.source != source for mutant in mutants)
    assert all(not has_syntax_errors(mutant.source) for mutant in mutants)


def test_max_per_file_selection_is_deterministic_and_keeps_each_operator() -> None:
    """Cap a large mutant set consistently while retaining available operators."""
    source = "int main() { for (int i=0; i<n; ++i) { a[i]; } }\n"
    mutants = generate_mutants(source)

    first = off_by_one._limit_mutants(mutants, 4)
    second = off_by_one._limit_mutants(mutants, 4)

    assert len(first) == 4
    assert first == second
    assert {mutant.operator for mutant in first} == {
        "flip_boundary",
        "shift_loop_start",
        "shift_loop_bound",
        "shift_index",
    }


def test_shared_writer_is_idempotent_per_source_and_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replace earlier source/category output instead of duplicating metadata."""
    monkeypatch.chdir(tmp_path)
    source_path = tmp_path / "data" / "correct" / "example" / "sol.cpp"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("int main() { for (int i=0; i<n; ++i) {} }\n")
    mutants = generate_mutants(source_path.read_text(encoding="utf-8"))

    first_paths = write_mutants(source_path, mutants, "off_by_one")
    second_paths = write_mutants(source_path, mutants, "off_by_one")
    output_dir = tmp_path / "data" / "mutants" / "example"
    records = [
        json.loads(line)
        for line in (output_dir / "meta.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert first_paths == second_paths
    assert len(list(output_dir.glob("sol__off_by_one__*.cpp"))) == len(mutants)
    assert len(records) == len(mutants)
    assert all("\\" not in record["file"] for record in records)
    assert all("\\" not in record["parent"] for record in records)
    assert all(Path(record["file"]).as_posix() == record["file"] for record in records)
