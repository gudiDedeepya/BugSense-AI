"""Tests for tree-sitter based incorrect-operator mutations."""

import json
from pathlib import Path

import pytest

from src.mutators import incorrect_operator
from src.mutators.base import Mutant, has_syntax_errors, write_mutants
from src.mutators.incorrect_operator import generate_mutants


def _mutants_for(source: str, operator: str) -> list[Mutant]:
    """Return generated mutants for one incorrect-operator class."""
    return [
        mutant
        for mutant in generate_mutants(source)
        if mutant.operator == operator
    ]


def test_logical_and_equality_swaps_report_one_based_line() -> None:
    """Swap logical and equality operators on their source lines."""
    source = (
        "bool f(bool a, bool b, int x, int y) {\n"
        "    if (a && b) return x == y;\n"
        "    return false;\n"
        "}\n"
    )

    logical = _mutants_for(source, "swap_logical")
    equality = _mutants_for(source, "swap_equality")

    assert len(logical) == 1
    assert "a || b" in logical[0].source
    assert logical[0].line == 2
    assert len(equality) == 1
    assert "x != y" in equality[0].source
    assert equality[0].line == 2


def test_relational_direction_swaps_do_not_change_inclusivity() -> None:
    """Reverse relational direction while retaining strict/inclusive forms."""
    strict = "bool f(int a, int b) { return a < b; }\n"
    inclusive = "bool f(int a, int b) { return a <= b; }\n"

    strict_mutants = _mutants_for(strict, "swap_relational_direction")
    inclusive_mutants = _mutants_for(inclusive, "swap_relational_direction")

    assert len(strict_mutants) == 1
    assert "a > b" in strict_mutants[0].source
    assert "a <= b" not in strict_mutants[0].source
    assert len(inclusive_mutants) == 1
    assert "a >= b" in inclusive_mutants[0].source
    assert "a < b" not in inclusive_mutants[0].source


def test_reverse_operator_pairs_are_supported() -> None:
    """Apply the reverse mapping for each supported operator pair."""
    source = """int f(int a, int b, bool left, bool right) {
    int difference = a - b;
    int quotient = a / b;
    quotient -= b;
    quotient /= a;
    bool either = left || right;
    bool different = a != b;
    bool greater = a > b;
    bool at_least = a >= b;
    return difference + quotient + int(either) + int(different)
        + int(greater) + int(at_least);
}
"""

    mutants = generate_mutants(source)

    assert any("a + b" in mutant.source for mutant in mutants)
    assert any("a * b" in mutant.source for mutant in mutants)
    assert any("quotient += b" in mutant.source for mutant in mutants)
    assert any("quotient *= a" in mutant.source for mutant in mutants)
    assert any("left && right" in mutant.source for mutant in mutants)
    assert any("a == b" in mutant.source for mutant in mutants)
    assert any("a < b" in mutant.source for mutant in mutants)
    assert any("a <= b" in mutant.source for mutant in mutants)


def test_add_sub_swaps_exclude_one_index_and_loop_expressions() -> None:
    """Mutate ordinary addition but skip off-by-one and loop/index cases."""
    ordinary = "int f(int s, int x) { return s + x; }\n"
    one_literal = "int f(int i) { return i + (1); }\n"
    subscript_index = "int f(int* a, int i, int k) { return a[i + k]; }\n"
    loop_condition = (
        "void f(int n, int m) {\n"
        "    for (int i = 0; i < n + m; i++) {}\n"
        "}\n"
    )
    loop_update = "void f(int n, int m) { for (int i = 0; i < n; i += m) {} }\n"

    ordinary_mutants = _mutants_for(ordinary, "swap_arithmetic_add_sub")

    assert len(ordinary_mutants) == 1
    assert "s - x" in ordinary_mutants[0].source
    assert _mutants_for(one_literal, "swap_arithmetic_add_sub") == []
    assert _mutants_for(subscript_index, "swap_arithmetic_add_sub") == []
    assert _mutants_for(loop_condition, "swap_arithmetic_add_sub") == []
    assert _mutants_for(loop_update, "swap_compound_assign") == []


def test_shifts_pointer_declarations_and_dereference_are_ignored() -> None:
    """Do not treat stream shifts or pointer syntax as binary operators."""
    source = """void f(int x, int y) {
    std::cout << x << y;
    int* p = &x;
    *p;
}
"""

    assert generate_mutants(source) == []


def test_compound_assignment_swaps() -> None:
    """Swap supported compound-assignment operators."""
    source = "int f(int s, int x) { s += x; return s; }\n"

    mutants = _mutants_for(source, "swap_compound_assign")

    assert len(mutants) == 1
    assert "s -= x" in mutants[0].source


def test_min_max_swaps_unqualified_and_std_qualified_calls() -> None:
    """Swap two-argument max/min calls while preserving qualification."""
    source = (
        "int f(int a, int b) {\n"
        "    int first = max(a, b);\n"
        "    int ignored = max(a, b, 0);\n"
        "    return std::max(a, b) + first;\n"
        "}\n"
    )

    mutants = _mutants_for(source, "swap_min_max")

    assert len(mutants) == 2
    assert any("min(a, b)" in mutant.source for mutant in mutants)
    assert any("std::min(a, b)" in mutant.source for mutant in mutants)


def test_comments_strings_and_preprocessor_definitions_are_ignored() -> None:
    """Leave operator-looking text in comments, strings, and defines untouched."""
    source = """#define COMBINE(a, b) ((a) + (b))
#define PICK(a, b) std::max(a, b)
int f() {
    // a && b, x + y, max(a, b)
    const char* text = "a == b, x * y, min(a, b)";
    return 0;
}
"""

    assert generate_mutants(source) == []


def test_division_by_zero_mutants_are_not_generated() -> None:
    """Do not turn multiplication by a numeric zero into division by zero."""
    source = "int f(int a) { a *= (0); return a * (0); }\n"

    assert _mutants_for(source, "swap_compound_assign") == []
    assert _mutants_for(source, "swap_arithmetic_mul_div") == []


def test_mutants_are_syntax_valid_and_differ_from_original() -> None:
    """Every generated result is parseable and contains a source change."""
    source = """int f(int a, int b, bool left, bool right) {
    int product = a * b;
    int sum = product + a;
    sum += b;
    bool same = a == b;
    bool ordered = a < b;
    bool both = left && right;
    int bound = std::max(sum, product);
    return bound + int(same) + int(ordered) + int(both);
}
"""

    mutants = generate_mutants(source)

    assert mutants
    assert all(mutant.category == incorrect_operator.CATEGORY for mutant in mutants)
    assert all(mutant.source != source for mutant in mutants)
    assert all(not has_syntax_errors(mutant.source) for mutant in mutants)


def test_max_per_file_selection_is_deterministic_and_preserves_operators() -> None:
    """Cap a mutant set deterministically while keeping every operator class."""
    source = """int f(int a, int b, int x, bool left, bool right) {
    int product = a * b;
    int sum = a + b;
    sum += x;
    bool both = left && right;
    bool same = a == b;
    bool ordered = a < b;
    int bound = std::max(sum, product);
    return bound + int(both) + int(same) + int(ordered);
}
"""
    mutants = generate_mutants(source)

    first = incorrect_operator._limit_mutants(mutants, 7)
    second = incorrect_operator._limit_mutants(mutants, 7)

    assert len(first) == 7
    assert first == second
    assert {mutant.operator for mutant in first} == {
        "swap_arithmetic_add_sub",
        "swap_arithmetic_mul_div",
        "swap_compound_assign",
        "swap_equality",
        "swap_logical",
        "swap_min_max",
        "swap_relational_direction",
    }


def test_shared_writer_is_idempotent_per_source_and_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated writes replace this category's files and metadata."""
    monkeypatch.chdir(tmp_path)
    source_path = tmp_path / "data" / "correct" / "example" / "sol.cpp"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        "int f(int a, int b, bool x, bool y) { return (a + b) * (x && y); }\n",
        encoding="utf-8",
    )
    mutants = generate_mutants(source_path.read_text(encoding="utf-8"))

    first_paths = write_mutants(source_path, mutants, incorrect_operator.CATEGORY)
    second_paths = write_mutants(source_path, mutants, incorrect_operator.CATEGORY)
    output_dir = tmp_path / "data" / "mutants" / "example"
    records = [
        json.loads(line)
        for line in (output_dir / "meta.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert first_paths == second_paths
    assert len(list(output_dir.glob("sol__incorrect_operator__*.cpp"))) == len(
        mutants
    )
    assert len(records) == len(mutants)
    assert all(record["category"] == incorrect_operator.CATEGORY for record in records)


def test_pipeline_discovers_category_from_module_constant() -> None:
    """Ensure automatic discovery picks up this mutator and its CATEGORY."""
    from src.pipeline import _discover_mutators

    discovered = _discover_mutators()
    entry = next(item for item in discovered if item[0] == "incorrect_operator")

    assert entry[1] is incorrect_operator
    assert entry[2] == "incorrect_operator"
