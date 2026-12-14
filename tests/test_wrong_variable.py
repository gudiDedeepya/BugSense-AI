from src.mutators.wrong_variable import generate_mutants


def test_replaces_rhs_use_with_same_type_variable() -> None:
    source = (
        "int main() {\n"
        "    int source = 3;\n"
        "    int destination = 0;\n"
        "    destination = source;\n"
        "    return destination;\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert "destination = destination;" in mutants[0].source
    assert mutants[0].operator == "swap_variable"
    assert mutants[0].original_snippet == "source"
    assert mutants[0].mutated_snippet == "destination"


def test_supports_vector_types_and_other_allowed_value_contexts() -> None:
    source = (
        "#include <bits/stdc++.h>\n"
        "using namespace std;\n"
        "int main() {\n"
        "    vector<int> first(1), second(1);\n"
        "    int left = 1;\n"
        "    int right = 2;\n"
        "    first = second;\n"
        "    if (left < right) {\n"
        "        cout << max(left, right);\n"
        "    }\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert any("first = first;" in mutant.source for mutant in mutants)
    assert any("if (right < right)" in mutant.source for mutant in mutants)
    assert any("cout << max(right, right);" in mutant.source for mutant in mutants)


def test_array_subscript_index_is_never_swapped() -> None:
    source = (
        "#include <vector>\n"
        "int main() {\n"
        "    std::vector<int> values(3);\n"
        "    int index = 0;\n"
        "    int other = 1;\n"
        "    int result = 0;\n"
        "    result = values[index];\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert mutants == []


def test_for_loop_header_is_never_swapped() -> None:
    source = (
        "int main() {\n"
        "    int n = 3;\n"
        "    int i = 0;\n"
        "    int j = 1;\n"
        "    for (i = 0; i < n; i++) {\n"
        "    }\n"
        "}\n"
    )

    assert generate_mutants(source) == []


def test_different_declared_types_are_not_swapped() -> None:
    source = (
        "int main() {\n"
        "    int narrow = 1;\n"
        "    long long wide = 2;\n"
        "    narrow = wide;\n"
        "}\n"
    )

    assert generate_mutants(source) == []


def test_single_variable_of_a_type_produces_no_mutants() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        "    int value = 1;\n"
        "    std::cout << value;\n"
        "}\n"
    )

    assert generate_mutants(source) == []
