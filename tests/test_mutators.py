"""Tests for the integer-overflow mutator."""

from src.mutators.base import has_syntax_errors
from src.mutators.integer_overflow import generate_mutants


def test_narrow_decl_type_mutant_has_correct_line() -> None:
    """Narrow a declared sum and report the declaration's line."""
    source = "int main() {\n    long long s = 0;\n    return 0;\n}\n"

    mutants = generate_mutants(source)

    mutant = next(item for item in mutants if item.operator == "narrow_decl_type")
    assert "int s = 0;" in mutant.source
    assert mutant.line == 2


def test_parameter_type_is_mutated_but_function_return_type_is_not() -> None:
    """Narrow function parameters without editing function return types."""
    source = "long long total(long long value);\n"

    mutants = generate_mutants(source)

    assert len(mutants) == 1
    assert mutants[0].source == "long long total(int value);\n"


def test_drop_long_long_cast_mutant() -> None:
    """Remove an explicit long-long cast from an expression."""
    source = "int main() { long long a = 1, b = 2; return (long long)a * b; }\n"

    mutants = generate_mutants(source)

    assert any(
        item.operator == "drop_ll_cast" and "return a * b;" in item.source
        for item in mutants
    )


def test_drop_leading_long_long_literal_mutant() -> None:
    """Remove a leading 1LL multiplication from a product."""
    source = "int main() { long long factor = 3; return 1LL * factor; }\n"

    mutants = generate_mutants(source)

    assert any(
        item.operator == "drop_ll_cast" and "return factor;" in item.source
        for item in mutants
    )


def test_printf_source_is_skipped() -> None:
    """Skip sources whose printf format handling is unsupported."""
    source = '#include <cstdio>\nint main() { printf("%d", 1); }\n'

    assert generate_mutants(source) == []


def test_comment_and_string_type_text_is_not_mutated() -> None:
    """Do not treat comment or string contents as declaration types."""
    source = '// long long fake\nconst char* text = "long long";\nint main() {}\n'

    assert generate_mutants(source) == []


def test_all_mutants_are_syntax_valid_and_change_the_source() -> None:
    """Return only changed mutants that still parse successfully."""
    source = (
        "int main() {\n"
        "    long long value = 2;\n"
        "    return (long long)value * 1LL;\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert mutants
    assert all(item.source != source for item in mutants)
    assert all(not has_syntax_errors(item.source) for item in mutants)
