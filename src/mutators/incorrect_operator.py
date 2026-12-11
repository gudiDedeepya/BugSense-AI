"""Generate single-edit incorrect-operator C++ mutants using Tree-sitter.

The mutator swaps logical, equality, relational-direction, arithmetic,
compound-assignment, and two-argument min/max operators. It does not mutate
comments, strings, or preprocessor directives. It excludes ``<<``, ``>>``,
``->``, ``++``, ``--``, unary ``+``/``-``, declaration/pointer/reference/
dereference uses of ``*`` and ``&``, and template angle brackets. It also
excludes add/subtract expressions involving the integer literal 1, and
add/subtract operators in subscript indexes or for/while conditions and
updates. It avoids creating division by a numeric literal zero.
"""

import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from tree_sitter import Node

from src.mutators.base import (
    Mutant,
    has_syntax_errors,
    parse_cpp,
    replace_range,
    write_mutants,
)


CATEGORY = "incorrect_operator"
_BINARY_REPLACEMENTS = {
    "&&": ("swap_logical", "||"),
    "||": ("swap_logical", "&&"),
    "==": ("swap_equality", "!="),
    "!=": ("swap_equality", "=="),
    "<": ("swap_relational_direction", ">"),
    ">": ("swap_relational_direction", "<"),
    "<=": ("swap_relational_direction", ">="),
    ">=": ("swap_relational_direction", "<="),
    "+": ("swap_arithmetic_add_sub", "-"),
    "-": ("swap_arithmetic_add_sub", "+"),
    "*": ("swap_arithmetic_mul_div", "/"),
    "/": ("swap_arithmetic_mul_div", "*"),
}
_ASSIGNMENT_REPLACEMENTS = {
    "+=": ("swap_compound_assign", "-="),
    "-=": ("swap_compound_assign", "+="),
    "*=": ("swap_compound_assign", "/="),
    "/=": ("swap_compound_assign", "*="),
}
_ARITHMETIC_ADD_SUB = {"+", "-", "+=", "-="}
_INTEGER_SUFFIX = re.compile(r"(?i)(?:ull|llu|ul|lu|ll|u|l)$")


@dataclass(frozen=True)
class Site:
    """A byte range and replacement for one source mutation."""

    start_byte: int
    end_byte: int
    operator: str
    snippet: str
    replacement: str


def _walk(node: Node) -> Iterator[Node]:
    """Yield a node and each named descendant in source order."""
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _site(
    source_bytes: bytes,
    node: Node,
    operator: str,
    replacement: str,
) -> Site:
    """Build a site whose snippet and byte offsets come from a syntax node."""
    return Site(
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        operator=operator,
        snippet=source_bytes[node.start_byte : node.end_byte].decode("utf-8"),
        replacement=replacement,
    )


def _protected_ranges(root: Node) -> list[tuple[int, int]]:
    """Return comments, literals, and preprocessor ranges that cannot mutate."""
    return [
        (node.start_byte, node.end_byte)
        for node in _walk(root)
        if node.type == "comment"
        or "string" in node.type
        or node.type == "char_literal"
        or node.type.startswith("preproc_")
    ]


def _excluded_add_sub_ranges(root: Node) -> list[tuple[int, int]]:
    """Return subscript indexes and for/while condition and update ranges."""
    ranges: list[tuple[int, int]] = []
    for node in _walk(root):
        if node.type == "subscript_argument_list":
            ranges.append((node.start_byte, node.end_byte))
        elif node.type in {"for_statement", "while_statement"}:
            for field in ("condition", "update"):
                expression = node.child_by_field_name(field)
                if expression is not None:
                    ranges.append((expression.start_byte, expression.end_byte))
    return ranges


def _overlaps_any(node: Node, ranges: Sequence[tuple[int, int]]) -> bool:
    """Return whether a syntax node overlaps any protected byte range."""
    return any(
        node.start_byte < end and start < node.end_byte
        for start, end in ranges
    )


def _inside_any(node: Node, ranges: Sequence[tuple[int, int]]) -> bool:
    """Return whether a syntax node is fully contained in one of the ranges."""
    return any(
        start <= node.start_byte and node.end_byte <= end
        for start, end in ranges
    )


def _operator_node(node: Node) -> Node | None:
    """Return the operator token of a binary or assignment expression."""
    return node.child_by_field_name("operator")


def _integer_literal_value(
    node: Node | None, source_bytes: bytes
) -> int | None:
    """Parse an integer literal's value when its spelling is supported."""
    if node is None:
        return None
    if node.type == "parenthesized_expression":
        children = node.named_children
        if len(children) == 1:
            return _integer_literal_value(children[0], source_bytes)
    if node.type != "number_literal":
        return None
    literal = source_bytes[node.start_byte : node.end_byte].decode("utf-8")
    literal = literal.replace("'", "")
    literal = _INTEGER_SUFFIX.sub("", literal)
    try:
        if literal.lower().startswith("0x"):
            return int(literal[2:], 16)
        if literal.lower().startswith("0b"):
            return int(literal[2:], 2)
        if len(literal) > 1 and literal.startswith("0"):
            return int(literal[1:], 8)
        return int(literal, 10)
    except ValueError:
        return None


def _has_integer_operand(
    node: Node | None,
    value: int,
    source_bytes: bytes,
) -> bool:
    """Return whether either operand is the requested integer literal value."""
    return node is not None and any(
        _integer_literal_value(operand, source_bytes) == value
        for operand in node.named_children
    )


def _right_operand_is_integer_literal(
    node: Node,
    value: int,
    source_bytes: bytes,
) -> bool:
    """Return whether an expression's right operand is the requested literal."""
    return (
        _integer_literal_value(node.child_by_field_name("right"), source_bytes)
        == value
    )


def _min_max_name(call: Node) -> Node | None:
    """Get an eligible max/min function-name token from a call expression."""
    function = call.child_by_field_name("function")
    if function is None:
        return None
    if function.type == "identifier":
        return function if function.text in {b"max", b"min"} else None
    if function.type == "qualified_identifier":
        scope = function.child_by_field_name("scope")
        name = function.child_by_field_name("name")
        if scope is None or scope.text != b"std" or name is None:
            return None
        function = name
    if function.type == "template_function":
        function = function.child_by_field_name("name")
    if function is not None and function.type == "identifier":
        return function if function.text in {b"max", b"min"} else None
    return None


def _min_max_sites(
    source_bytes: bytes,
    root: Node,
    protected_ranges: Sequence[tuple[int, int]],
) -> list[Site]:
    """Find unqualified or std-qualified max/min calls with two arguments."""
    sites: list[Site] = []
    for node in _walk(root):
        if node.type != "call_expression":
            continue
        arguments = node.child_by_field_name("arguments")
        if arguments is None or len(arguments.named_children) != 2:
            continue
        name = _min_max_name(node)
        if name is None or _overlaps_any(name, protected_ranges):
            continue
        replacement = "min" if name.text == b"max" else "max"
        sites.append(_site(source_bytes, name, "swap_min_max", replacement))
    return sites


def find_sites(source: str) -> list[Site]:
    """Find eligible operator tokens without scanning protected source text."""
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    protected_ranges = _protected_ranges(root)
    excluded_add_sub_ranges = _excluded_add_sub_ranges(root)
    sites: list[Site] = []

    for node in _walk(root):
        if node.type not in {"binary_expression", "assignment_expression"}:
            continue
        operator_node = _operator_node(node)
        if operator_node is None or _overlaps_any(operator_node, protected_ranges):
            continue
        operator = operator_node.text.decode("utf-8")
        if node.type == "binary_expression":
            mutation = _BINARY_REPLACEMENTS.get(operator)
        else:
            mutation = _ASSIGNMENT_REPLACEMENTS.get(operator)
        if mutation is None:
            continue

        category, replacement = mutation
        if operator in _ARITHMETIC_ADD_SUB:
            if _inside_any(operator_node, excluded_add_sub_ranges):
                continue
            if node.type == "binary_expression" and _has_integer_operand(
                node, 1, source_bytes
            ):
                continue
        if replacement in {"/", "/="} and _right_operand_is_integer_literal(
            node, 0, source_bytes
        ):
            continue
        sites.append(_site(source_bytes, operator_node, category, replacement))

    sites.extend(_min_max_sites(source_bytes, root, protected_ranges))
    return sites


def apply_site(source: str, site: Site) -> Mutant:
    """Apply one byte-range edit and return its mutation metadata."""
    source_bytes = source.encode("utf-8")
    mutated_source = replace_range(
        source_bytes, site.start_byte, site.end_byte, site.replacement
    )
    line = source_bytes[: site.start_byte].count(b"\n") + 1
    return Mutant(
        source=mutated_source,
        category=CATEGORY,
        operator=site.operator,
        line=line,
        original_snippet=site.snippet,
        mutated_snippet=site.replacement,
    )


def _deduplicate(mutants: Sequence[Mutant]) -> list[Mutant]:
    """Keep the first mutant for each distinct resulting source."""
    unique: list[Mutant] = []
    seen_sources: set[str] = set()
    for mutant in mutants:
        if mutant.source in seen_sources:
            continue
        seen_sources.add(mutant.source)
        unique.append(mutant)
    return unique


def generate_mutants(source: str) -> list[Mutant]:
    """Generate distinct, syntax-valid mutants with exactly one edit each."""
    mutants: list[Mutant] = []
    for site in find_sites(source):
        mutant = apply_site(source, site)
        if mutant.source != source and not has_syntax_errors(mutant.source):
            mutants.append(mutant)
    return _deduplicate(mutants)


def _limit_mutants(mutants: Sequence[Mutant], max_per_file: int) -> list[Mutant]:
    """Select a deterministic capped subset, preserving operator coverage."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")
    if len(mutants) <= max_per_file:
        return list(mutants)
    if max_per_file == 0:
        return []

    by_operator: dict[str, list[int]] = {}
    for index, mutant in enumerate(mutants):
        by_operator.setdefault(mutant.operator, []).append(index)

    generator = random.Random(0)
    operators = sorted(by_operator)
    if len(operators) > max_per_file:
        selected_operators = generator.sample(operators, max_per_file)
        selected = [
            generator.sample(by_operator[operator], 1)[0]
            for operator in selected_operators
        ]
    else:
        selected = [
            generator.sample(by_operator[operator], 1)[0]
            for operator in operators
        ]
        selected_set = set(selected)
        remaining = [
            index for index in range(len(mutants)) if index not in selected_set
        ]
        selected.extend(
            generator.sample(remaining, max_per_file - len(selected))
        )
    selected_set = set(selected)
    return [mutant for index, mutant in enumerate(mutants) if index in selected_set]


def main(argv: list[str] | None = None) -> int:
    """Generate and write incorrect-operator mutants for a C++ source file."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("source", type=Path, help="path to a C++ source file")
    argument_parser.add_argument("--max-per-file", type=int, default=40)
    args = argument_parser.parse_args(argv)

    source_path: Path = args.source
    source = source_path.read_text(encoding="utf-8")
    mutants = _limit_mutants(generate_mutants(source), args.max_per_file)
    output_paths = write_mutants(source_path, mutants, CATEGORY)

    print(f"Created {len(output_paths)} {CATEGORY} mutant(s)")
    print(f"{'No.':<5} {'Operator':<18} {'Line':<6} File")
    for index, (output_path, mutant) in enumerate(
        zip(output_paths, mutants), start=1
    ):
        print(
            f"{index:<5} {mutant.operator:<18} {mutant.line:<6} "
            f"{output_path.as_posix()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
