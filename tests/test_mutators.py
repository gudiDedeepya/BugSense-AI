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


def test_narrow_template_argument_has_correct_line() -> None:
    """Narrow a wide type in a template argument and report its line."""
    source = "int main() {\n    vector<long long> a(n + 1);\n}\n"

    mutants = generate_mutants(source)

    mutant = next(
        item for item in mutants if item.operator == "narrow_template_arg"
    )
    assert "vector<int> a(n + 1);" in mutant.source
    assert mutant.line == 2


def test_each_wide_map_template_argument_is_narrowed_separately() -> None:
    """Produce one mutant for each wide type argument in a map."""
    source = "map<long long, long long> m;\n"

    mutants = [
        item
        for item in generate_mutants(source)
        if item.operator == "narrow_template_arg"
    ]

    assert len(mutants) == 2
    assert sum("map<int, long long> m;" in item.source for item in mutants) == 1
    assert sum("map<long long, int> m;" in item.source for item in mutants) == 1


def test_narrow_nested_template_argument() -> None:
    """Narrow wide types nested inside an inner template type."""
    source = "vector<vector<long long>> g;\n"

    mutants = [
        item
        for item in generate_mutants(source)
        if item.operator == "narrow_template_arg"
    ]

    assert len(mutants) == 1
    assert "vector<vector<int>> g;" in mutants[0].source


def test_template_type_text_in_comments_and_strings_is_not_mutated() -> None:
    """Ignore template-like text in comments and string literals."""
    source = '// vector<long long> x\nstring s = "long long";\n'

    assert generate_mutants(source) == []


def test_narrow_static_and_c_style_cast_types() -> None:
    """Narrow wide types in static_cast and C-style casts."""
    source = (
        "int main() {\n"
        "    auto x = static_cast<long long>(a) * b;\n"
        "    auto y = (long long)a * b;\n"
        "}\n"
    )

    mutants = [
        item for item in generate_mutants(source)
        if item.operator == "narrow_cast_type"
    ]

    assert any("static_cast<int>(a) * b" in item.source for item in mutants)
    assert any("(int)a * b" in item.source for item in mutants)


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
        item.operator == "drop_ll_literal" and "return factor;" in item.source
        for item in mutants
    )


def test_typedef_alias_is_narrowed_without_editing_alias_line() -> None:
    """Treat a typedef alias as wide while leaving its definition untouched."""
    source = (
        "typedef long long ll;\n"
        "int main() {\n"
        "    ll value = 2;\n"
        "    return value;\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert any("int value = 2;" in item.source for item in mutants)
    assert all(item.source.splitlines()[0] == "typedef long long ll;" for item in mutants)
    assert all(item.line != 1 for item in mutants)


def test_using_alias_is_supported_for_types_and_casts() -> None:
    """Support aliases in declarations, template arguments, and casts."""
    source = (
        "using wide = long long;\n"
        "int main() {\n"
        "    wide value = 2;\n"
        "    vector<wide> values;\n"
        "    return (wide)value;\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert any(
        item.operator == "narrow_decl_type"
        and "int value = 2;" in item.source
        for item in mutants
    )
    assert any(
        item.operator == "narrow_template_arg"
        and "vector<int> values;" in item.source
        for item in mutants
    )
    assert any(
        item.operator == "narrow_cast_type"
        and "return (int)value;" in item.source
        for item in mutants
    )
    assert any(
        item.operator == "drop_ll_cast"
        and "return value;" in item.source
        for item in mutants
    )


def test_int64_t_aliases_are_supported() -> None:
    """Recognize typedef and using aliases based on int64_t."""
    source = (
        "typedef int64_t old_wide;\n"
        "using new_wide = int64_t;\n"
        "int main() {\n"
        "    old_wide first = 1;\n"
        "    new_wide second = 2;\n"
        "    return first + second;\n"
        "}\n"
    )

    mutants = generate_mutants(source)

    assert any("int first = 1;" in item.source for item in mutants)
    assert any("int second = 2;" in item.source for item in mutants)


def test_long_long_literal_prefix_uses_own_operator() -> None:
    """Remove only the 1ll multiplication prefix and use its dedicated label."""
    source = "int main() { int value = 3; return 1ll * value; }\n"

    mutants = generate_mutants(source)

    assert any(
        item.operator == "drop_ll_literal" and "return value;" in item.source
        for item in mutants
    )


def test_int_long_long_macro_source_is_skipped() -> None:
    """Skip global int rewrites that invalidate type-narrowing assumptions."""
    source = (
        "#define int long long\n"
        "int main() { int value = 2; return value; }\n"
    )

    assert generate_mutants(source) == []


def test_scanf_source_is_skipped() -> None:
    """Skip C formatted input calls."""
    source = '#include <cstdio>\nint main() { long long value; scanf("%lld", &value); }\n'

    assert generate_mutants(source) == []


def test_long_long_format_string_is_skipped_without_scanf() -> None:
    """Skip a long-long format string even when no formatted call is present."""
    source = 'const char* format = "%lld";\nlong long value;\n'

    assert generate_mutants(source) == []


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
