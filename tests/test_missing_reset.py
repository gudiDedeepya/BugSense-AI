from src.mutators.base import has_syntax_errors
from src.mutators.missing_reset import generate_mutants


def test_removes_scalar_reset_from_input_loop() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        "    int t, count = 0, value;\n"
        "    std::cin >> t;\n"
        "    while (t--) {\n"
        "        count = 0;\n"
        "        std::cin >> value;\n"
        "        std::cout << count;\n"
        "    }\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert "count = 0;" not in mutants[0].source
    assert mutants[0].operator == "remove_reset"
    assert mutants[0].original_snippet == "count = 0;"
    assert not has_syntax_errors(mutants[0].source)


def test_removes_clear_call_from_input_loop() -> None:
    source = (
        "#include <iostream>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    int t;\n"
        "    std::vector<int> values;\n"
        "    std::cin >> t;\n"
        "    while (t--) {\n"
        "        values.clear();\n"
        "        int n;\n"
        "        std::cin >> n;\n"
        "    }\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert "values.clear();" not in mutants[0].source
    assert not has_syntax_errors(mutants[0].source)


def test_removes_fill_call_from_input_loop() -> None:
    source = (
        "#include <bits/stdc++.h>\n"
        "using namespace std;\n"
        "int main() {\n"
        "    int t;\n"
        "    vector<int> values(5);\n"
        "    cin >> t;\n"
        "    while (t--) {\n"
        "        fill(values.begin(), values.end(), 0);\n"
        "        int n;\n"
        "        cin >> n;\n"
        "    }\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert "fill(values.begin(), values.end(), 0);" not in mutants[0].source
    assert not has_syntax_errors(mutants[0].source)


def test_removes_whole_array_reset_loop() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        "    int t, values[5];\n"
        "    std::cin >> t;\n"
        "    while (t--) {\n"
        "        for (int i = 0; i < 5; i++) {\n"
        "            values[i] = 0;\n"
        "        }\n"
        "        std::cin >> values[0];\n"
        "    }\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert "for (int i = 0; i < 5; i++)" not in mutants[0].source
    assert "values[i] = 0;" not in mutants[0].source
    assert mutants[0].original_snippet.startswith("for (int i")
    assert not has_syntax_errors(mutants[0].source)


def test_variable_declared_inside_input_loop_is_not_reset_candidate() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        "    int t;\n"
        "    std::cin >> t;\n"
        "    while (t--) {\n"
        "        int count = 0;\n"
        "        count = 0;\n"
        "        std::cin >> count;\n"
        "    }\n"
        "}\n"
    )

    assert generate_mutants(source) == []


def test_file_without_input_driven_test_case_loop_has_no_mutants() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        "    int count = 0;\n"
        "    count = 0;\n"
        "    std::cin >> count;\n"
        "}\n"
    )

    assert generate_mutants(source) == []
