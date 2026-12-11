"""Tests for tree-sitter based array-indexing mutations and shared output writing."""

import json
from pathlib import Path

import pytest

from src.mutators import array_indexing
from src.mutators.array_indexing import generate_mutants
from src.mutators.base import has_syntax_errors, write_mutants
from src.pipeline import _discover_mutators


def _operator_mutants(source: str, operator: str):
    """Return generated mutants for one operator."""
    return [
        mutant
        for mutant in generate_mutants(source)
        if mutant.operator == operator
    ]


def test_shrink_container_size_handles_n_plus_one_and_plain_n() -> None:
    """Shrink the two documented vector-size expression forms."""
    source = """#include <vector>
using namespace std;
void f(int n, int m) {
    vector<int> a(n + 1);
    vector<int> b(m);
}
"""

    mutants = _operator_mutants(source, "shrink_container_size")

    assert len(mutants) == 2
    assert any("vector<int> a(n);" in mutant.source for mutant in mutants)
    assert any("vector<int> b(m / 2);" in mutant.source for mutant in mutants)


def test_change_index_variable_requires_an_in_scope_integer_of_same_type() -> None:
    """Replace an index only when another same-type integer is in scope."""
    source = """#include <vector>
int f(std::vector<int>& a, int i, int j) { return a[i]; }
"""

    mutants = _operator_mutants(source, "change_index_variable")

    assert len(mutants) == 1
    assert "a[j]" in mutants[0].source

    one_index = """#include <vector>
int f(std::vector<int>& a, int i) { return a[i]; }
"""
    wrong_type = """#include <vector>
int f(std::vector<int>& a, int i, long j) { return a[i]; }
"""
    assert _operator_mutants(one_index, "change_index_variable") == []
    assert _operator_mutants(wrong_type, "change_index_variable") == []


def test_swap_dimensions_swaps_two_identifier_indexes() -> None:
    """Swap the indexes of a two-dimensional vector access."""
    source = """#include <vector>
int f(std::vector<std::vector<int>>& g, int i, int j) {
    return g[i][j];
}
"""

    mutants = _operator_mutants(source, "swap_dimensions")

    assert len(mutants) == 1
    assert "g[j][i]" in mutants[0].source


def test_scale_index_adds_two_times_and_divides_by_two() -> None:
    """Generate the two scale-index alternatives without off-by-one edits."""
    source = """#include <vector>
int f(std::vector<int>& a, int i) { return a[i]; }
"""

    mutants = _operator_mutants(source, "scale_index")

    assert len(mutants) == 2
    assert any("a[2 * i]" in mutant.source for mutant in mutants)
    assert any("a[i / 2]" in mutant.source for mutant in mutants)
    assert all("a[i + 1]" not in mutant.source for mutant in mutants)
    assert all("a[i - 1]" not in mutant.source for mutant in mutants)


def test_constant_index_requires_a_same_function_size_variable() -> None:
    """Use zero and n - 1 only when an integer n is visible in the function."""
    source = """#include <vector>
int f(std::vector<int>& a, int n, int i) { return a[i]; }
"""

    mutants = _operator_mutants(source, "constant_index")

    assert len(mutants) == 2
    assert any("a[0]" in mutant.source for mutant in mutants)
    assert any("a[n - 1]" in mutant.source for mutant in mutants)

    no_size = """#include <vector>
int f(std::vector<int>& a, int i) { return a[i]; }
"""
    assert _operator_mutants(no_size, "constant_index") == []


def test_index_expressions_and_non_array_subscripts_are_skipped() -> None:
    """Do not edit offset indexes, loop conditions, maps, or unrelated syntax."""
    source = """#include <map>
#include <vector>
#include <iostream>
int f(std::vector<int>& a, int i, int k, int n, int m) {
    int total = a[i + 1] + a[i - 1] + a[i + k];
    for (int j = 0; j < n + m; ++j) { total += j; }
    return total;
}
int g() {
    std::map<int, int> values;
    int key = 0;
    return values[key];
}
int h() {
    int x = 0;
    int* p = &x;
    std::cout << x << x;
    return *p;
}
"""

    assert generate_mutants(source) == []


def test_raw_arrays_and_std_array_are_eligible_containers() -> None:
    """Recognize raw arrays and std::array in addition to vectors."""
    source = """#include <array>
int f(int i, int j) {
    int raw[4]{};
    std::array<int, 4> fixed{};
    return raw[i] + fixed[j];
}
"""

    mutants = _operator_mutants(source, "scale_index")

    assert any("raw[2 * i]" in mutant.source for mutant in mutants)
    assert any("fixed[2 * j]" in mutant.source for mutant in mutants)


def test_nested_map_subscripts_are_not_treated_as_array_indexes() -> None:
    """Do not mutate a map operator[] reached through a vector or raw array."""
    source = """#include <map>
#include <vector>
int f(std::vector<std::map<int, int>>& values, int i, int key) {
    return values[i][key];
}
int g(int i, int key) {
    std::map<int, int> values[2];
    return values[i][key];
}
"""

    sites = array_indexing.find_sites(source)

    assert sites
    assert all(site.snippet != "key" for site in sites)


def test_comments_strings_and_define_lines_are_unchanged() -> None:
    """Keep protected source regions intact while mutating real code."""
    source = """#include <vector>
#define ACCESS(a, i) ((a)[i])
#define VECTOR(n) std::vector<int> hidden(n + 1)
int f(std::vector<int>& a, int n, int i) {
    // a[i] must remain untouched
    const char* text = "a[i]";
    std::vector<int> actual(n + 1);
    return a[i];
}
"""

    mutants = generate_mutants(source)

    assert mutants
    for mutant in mutants:
        assert "#define ACCESS(a, i) ((a)[i])" in mutant.source
        assert "#define VECTOR(n) std::vector<int> hidden(n + 1)" in mutant.source
        assert "// a[i] must remain untouched" in mutant.source
        assert 'const char* text = "a[i]";' in mutant.source


def test_mutants_are_valid_and_differ_from_source() -> None:
    """Ensure every generated mutant parses and changes the original source."""
    source = """#include <vector>
int f(std::vector<std::vector<int>>& g, std::vector<int>& a, int n, int i, int j) {
    std::vector<int> sized(n + 1);
    return g[i][j] + a[i];
}
"""

    mutants = generate_mutants(source)

    assert mutants
    assert all(mutant.source != source for mutant in mutants)
    assert all(not has_syntax_errors(mutant.source) for mutant in mutants)


def test_max_per_file_selection_is_deterministic_and_preserves_operators() -> None:
    """Keep a deterministic sample with each available operator when possible."""
    source = """#include <vector>
int f(std::vector<std::vector<int>>& g, std::vector<int>& a, int n, int i, int j) {
    std::vector<int> sized(n + 1);
    return g[i][j] + a[i];
}
"""
    mutants = generate_mutants(source)

    first = array_indexing._limit_mutants(mutants, 5)
    second = array_indexing._limit_mutants(mutants, 5)

    assert len(first) == 5
    assert first == second
    assert {mutant.operator for mutant in first} == {
        "change_index_variable",
        "constant_index",
        "scale_index",
        "shrink_container_size",
        "swap_dimensions",
    }


def test_shared_writer_is_idempotent_per_source_and_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replace earlier source/category output instead of duplicating metadata."""
    monkeypatch.chdir(tmp_path)
    source_path = tmp_path / "data" / "correct" / "example" / "sol.cpp"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        "#include <vector>\n"
        "int f(std::vector<int>& a, int n, int i) {\n"
        "    std::vector<int> v(n + 1);\n"
        "    return a[i];\n"
        "}\n",
        encoding="utf-8",
    )
    mutants = generate_mutants(source_path.read_text(encoding="utf-8"))

    first_paths = write_mutants(source_path, mutants, "array_indexing")
    second_paths = write_mutants(source_path, mutants, "array_indexing")
    output_dir = tmp_path / "data" / "mutants" / "example"
    records = [
        json.loads(line)
        for line in (output_dir / "meta.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert first_paths == second_paths
    assert len(list(output_dir.glob("sol__array_indexing__*.cpp"))) == len(mutants)
    assert len(records) == len(mutants)


def test_pipeline_discovers_array_indexing_by_category() -> None:
    """Confirm pipeline auto-discovery uses this module's CATEGORY value."""
    discovered = _discover_mutators()

    assert any(
        module is array_indexing and category == "array_indexing"
        for _name, module, category in discovered
    )
