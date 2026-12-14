"""Generate same-type wrong-variable C++ mutants using Tree-sitter."""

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


CATEGORY = "wrong_variable"
_OPERATOR = "swap_variable"
_COMPARISON_OPERATORS = {"<", "<=", ">", ">=", "==", "!="}
_SCOPE_TYPES = {
    "class_specifier",
    "compound_statement",
    "for_statement",
    "function_definition",
    "namespace_definition",
    "translation_unit",
}
_PRIMITIVE_TYPES = {
    "bool",
    "char",
    "char16_t",
    "char32_t",
    "double",
    "float",
    "int",
    "long",
    "long double",
    "long int",
    "long long",
    "long long int",
    "short",
    "short int",
    "signed",
    "signed char",
    "signed int",
    "signed long",
    "signed long int",
    "signed long long",
    "signed long long int",
    "signed short",
    "signed short int",
    "unsigned",
    "unsigned char",
    "unsigned int",
    "unsigned long",
    "unsigned long int",
    "unsigned long long",
    "unsigned long long int",
    "unsigned short",
    "unsigned short int",
    "wchar_t",
}
_PRIMITIVE_ALIASES = {
    "signed": "int",
    "signed int": "int",
    "unsigned": "unsigned int",
    "short int": "short",
    "signed short": "short",
    "signed short int": "short",
    "unsigned short int": "unsigned short",
    "long int": "long",
    "signed long": "long",
    "signed long int": "long",
    "unsigned long int": "unsigned long",
    "long long int": "long long",
    "signed long long": "long long",
    "signed long long int": "long long",
    "unsigned long long int": "unsigned long long",
}
_TYPE_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Variable:
    """A supported variable declaration and its lexical visibility range."""

    name: str
    type_name: str | None
    declared_at: int
    scope_start: int
    scope_end: int
    scope_type: str


@dataclass(frozen=True)
class Site:
    """A byte range replacing one variable use with another variable name."""

    start_byte: int
    end_byte: int
    snippet: str
    replacement: str


def _walk(node: Node) -> Iterator[Node]:
    """Yield a node and its named descendants in source order."""
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _ancestors(node: Node) -> Iterator[Node]:
    """Yield a node's ancestors, nearest first."""
    current = node.parent
    while current is not None:
        yield current
        current = current.parent


def _scope_for(node: Node) -> Node | None:
    """Find the nearest lexical scope containing a declaration."""
    return next(
        (ancestor for ancestor in _ancestors(node) if ancestor.type in _SCOPE_TYPES),
        None,
    )


def _type_key(source_bytes: bytes, declaration: Node) -> str | None:
    """Return a canonical supported type for a simple declaration."""
    type_node = declaration.child_by_field_name("type")
    if type_node is None:
        return None

    type_text = _TYPE_WHITESPACE.sub(
        " ", type_node.text.decode("utf-8").strip()
    )
    compact_type = re.sub(r"\s*([<>,])\s*", r"\1", type_text)
    if compact_type.startswith("std::vector<"):
        compact_type = compact_type[len("std::") :]
    elif compact_type == "std::string":
        compact_type = "string"

    prefix = source_bytes[declaration.start_byte : type_node.start_byte].decode(
        "utf-8"
    )
    qualifiers = sorted(set(re.findall(r"\b(?:const|volatile)\b", prefix)))

    if type_node.type in {"primitive_type", "sized_type_specifier"}:
        if type_text not in _PRIMITIVE_TYPES:
            return None
        base_type = _PRIMITIVE_ALIASES.get(type_text, type_text)
    elif type_node.type in {"type_identifier", "qualified_identifier"}:
        if compact_type == "string":
            base_type = "string"
        elif re.fullmatch(r"vector<.+>", compact_type):
            base_type = compact_type
        else:
            return None
    elif type_node.type == "template_type":
        if not re.fullmatch(r"vector<.+>", compact_type):
            return None
        base_type = compact_type
    else:
        return None

    return " ".join([*qualifiers, base_type])


def _declarator_name(declarator: Node | None) -> tuple[Node | None, bool]:
    """Get a declared name and whether its shape has a supported simple type."""
    if declarator is None:
        return None, False
    if declarator.type == "init_declarator":
        declarator = declarator.child_by_field_name("declarator")
    if declarator is None:
        return None, False
    if declarator.type == "identifier":
        return declarator, True
    if declarator.type not in {
        "array_declarator",
        "pointer_declarator",
        "reference_declarator",
    }:
        return None, False
    name, _simple = _declarator_name(
        declarator.child_by_field_name("declarator")
    )
    return name, False


def _variable_from_declaration(
    source_bytes: bytes,
    declaration: Node,
    declarator: Node | None,
) -> Variable | None:
    """Build a variable record from a simple declaration and declarator."""
    name_node, simple_shape = _declarator_name(declarator)
    scope = _scope_for(declaration)
    type_name = _type_key(source_bytes, declaration) if simple_shape else None
    if name_node is None or scope is None:
        return None
    return Variable(
        name=name_node.text.decode("utf-8"),
        type_name=type_name,
        declared_at=name_node.end_byte,
        scope_start=scope.start_byte,
        scope_end=scope.end_byte,
        scope_type=scope.type,
    )


def _collect_variables(source_bytes: bytes, root: Node) -> list[Variable]:
    """Collect supported simple declarations and function parameters."""
    variables: list[Variable] = []
    for node in _walk(root):
        if node.type == "declaration":
            type_node = node.child_by_field_name("type")
            if type_node is None:
                continue
            for child in node.named_children:
                if child == type_node:
                    continue
                variable = _variable_from_declaration(
                    source_bytes, node, child
                )
                if variable is not None:
                    variables.append(variable)
        elif node.type == "parameter_declaration":
            if not any(
                ancestor.type == "function_definition"
                for ancestor in _ancestors(node)
            ):
                continue
            variable = _variable_from_declaration(
                source_bytes,
                node,
                node.child_by_field_name("declarator"),
            )
            if variable is not None:
                variables.append(variable)
    return variables


def _function_name(node: Node) -> str:
    """Return a call's terminal function name when it is syntactically clear."""
    text = node.text.decode("utf-8").strip()
    match = re.search(r"(?:^|::)([A-Za-z_]\w*)\s*(?:<.*>)?$", text)
    return match.group(1) if match is not None else ""


def _call_callee_ranges(root: Node) -> set[tuple[int, int]]:
    """Return identifier ranges that name called functions, not variables."""
    ranges: set[tuple[int, int]] = set()
    for call in _walk(root):
        if call.type != "call_expression":
            continue
        function = call.child_by_field_name("function")
        if function is None:
            continue
        for node in _walk(function):
            if node.type == "identifier":
                ranges.add((node.start_byte, node.end_byte))
    return ranges


def _is_max_min_call(node: Node) -> bool:
    """Check whether a call is to max or min, qualified or unqualified."""
    if node.type != "call_expression":
        return False
    function = node.child_by_field_name("function")
    return function is not None and _function_name(function) in {"max", "min"}


def _is_output_stream(node: Node | None) -> bool:
    """Identify cout/cerr/clog stream chains on the left of insertion operators."""
    if node is None:
        return False
    if node.type == "parenthesized_expression" and node.named_children:
        return _is_output_stream(node.named_children[0])
    if node.type in {"identifier", "qualified_identifier"}:
        return node.text.decode("utf-8") in {
            "cout",
            "cerr",
            "clog",
            "std::cout",
            "std::cerr",
            "std::clog",
        }
    if node.type == "binary_expression":
        operator = node.child_by_field_name("operator")
        return (
            operator is not None
            and operator.type == "<<"
            and _is_output_stream(node.child_by_field_name("left"))
        )
    return False


def _eligible_expression_roots(root: Node) -> list[Node]:
    """Find permitted assignment, max/min, if-comparison, and output values."""
    expressions: list[Node] = []
    for node in _walk(root):
        if node.type == "assignment_expression":
            right = node.child_by_field_name("right")
            if right is not None:
                expressions.append(right)
        elif _is_max_min_call(node):
            arguments = node.child_by_field_name("arguments")
            if arguments is not None:
                expressions.extend(arguments.named_children)
        elif node.type == "if_statement":
            condition = node.child_by_field_name("condition")
            if condition is None:
                continue
            if condition.type == "condition_clause":
                condition = condition.child_by_field_name("value")
            if condition is None:
                continue
            for comparison in _walk(condition):
                if comparison.type != "binary_expression":
                    continue
                operator = comparison.child_by_field_name("operator")
                if operator is None or operator.type not in _COMPARISON_OPERATORS:
                    continue
                for field in ("left", "right"):
                    operand = comparison.child_by_field_name(field)
                    if operand is not None:
                        expressions.append(operand)
        elif node.type == "binary_expression":
            operator = node.child_by_field_name("operator")
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if (
                operator is not None
                and operator.type == "<<"
                and right is not None
                and _is_output_stream(left)
            ):
                expressions.append(right)
    return expressions


def _protected_ranges(root: Node) -> list[tuple[int, int]]:
    """Return array-index, for-header, and preprocessor ranges to skip."""
    ranges: list[tuple[int, int]] = []
    for node in _walk(root):
        if node.type == "subscript_argument_list" or node.type.startswith("preproc_"):
            ranges.append((node.start_byte, node.end_byte))
        elif node.type == "for_statement":
            for field in ("initializer", "condition", "update"):
                header_part = node.child_by_field_name(field)
                if header_part is not None:
                    ranges.append((header_part.start_byte, header_part.end_byte))
    return ranges


def _inside_ranges(node: Node, ranges: Sequence[tuple[int, int]]) -> bool:
    """Return whether a node is contained in any protected source range."""
    return any(
        start <= node.start_byte and node.end_byte <= end
        for start, end in ranges
    )


def _eligible_identifiers(
    expression: Node,
    protected_ranges: Sequence[tuple[int, int]],
    callee_ranges: set[tuple[int, int]],
) -> Iterator[Node]:
    """Yield variable-like identifiers from an eligible expression subtree."""
    if _inside_ranges(expression, protected_ranges):
        return
    if expression.type in {
        "subscript_argument_list",
        "declaration",
        "parameter_declaration",
    }:
        return
    if expression.type == "assignment_expression":
        right = expression.child_by_field_name("right")
        if right is not None:
            yield from _eligible_identifiers(
                right, protected_ranges, callee_ranges
            )
        return
    if expression.type == "identifier":
        key = (expression.start_byte, expression.end_byte)
        if key not in callee_ranges:
            yield expression
        return
    for child in expression.named_children:
        yield from _eligible_identifiers(child, protected_ranges, callee_ranges)


def _visible_variable(
    name: str,
    use: Node,
    variables: Sequence[Variable],
) -> Variable | None:
    """Resolve a name to its nearest declaration visible before this use."""
    matching = [
        variable
        for variable in variables
        if variable.name == name
        and variable.declared_at < use.start_byte
        and variable.scope_start <= use.start_byte < variable.scope_end
    ]
    if not matching:
        return None
    return min(
        matching,
        key=lambda variable: (
            variable.scope_end - variable.scope_start,
            -variable.declared_at,
        ),
    )


def _site(source_bytes: bytes, use: Node, replacement: str) -> Site:
    """Create one byte-range variable replacement site."""
    return Site(
        start_byte=use.start_byte,
        end_byte=use.end_byte,
        snippet=source_bytes[use.start_byte : use.end_byte].decode("utf-8"),
        replacement=replacement,
    )


def find_sites(source: str) -> list[Site]:
    """Find uses that can be replaced by a visible variable of the same type."""
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    variables = _collect_variables(source_bytes, root)
    if not variables:
        return []

    protected_ranges = _protected_ranges(root)
    callee_ranges = _call_callee_ranges(root)
    uses: dict[tuple[int, int], Node] = {}
    for expression in _eligible_expression_roots(root):
        for use in _eligible_identifiers(
            expression, protected_ranges, callee_ranges
        ):
            uses[(use.start_byte, use.end_byte)] = use

    sites: list[Site] = []
    for use in uses.values():
        name = use.text.decode("utf-8")
        original = _visible_variable(name, use, variables)
        if original is None or original.type_name is None:
            continue
        visible_by_name: dict[str, Variable] = {}
        for variable in variables:
            if variable.name in visible_by_name:
                continue
            visible = _visible_variable(variable.name, use, variables)
            if visible is not None:
                visible_by_name[variable.name] = visible
        for candidate in sorted(visible_by_name.values(), key=lambda item: item.name):
            if (
                candidate.name == original.name
                or candidate.type_name is None
                or candidate.type_name != original.type_name
            ):
                continue
            sites.append(_site(source_bytes, use, candidate.name))
    return sites


def apply_site(source: str, site: Site) -> Mutant:
    """Apply one identifier edit and return its mutation metadata."""
    source_bytes = source.encode("utf-8")
    mutated_source = replace_range(
        source_bytes, site.start_byte, site.end_byte, site.replacement
    )
    line = source_bytes[: site.start_byte].count(b"\n") + 1
    return Mutant(
        source=mutated_source,
        category=CATEGORY,
        operator=_OPERATOR,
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
    """Generate distinct, syntax-valid mutants with exactly one identifier edit."""
    mutants: list[Mutant] = []
    for site in find_sites(source):
        mutant = apply_site(source, site)
        if mutant.source != source and not has_syntax_errors(mutant.source):
            mutants.append(mutant)
    return _deduplicate(mutants)


def _limit_mutants(mutants: Sequence[Mutant], max_per_file: int) -> list[Mutant]:
    """Select a deterministic capped subset."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")
    if len(mutants) <= max_per_file:
        return list(mutants)
    generator = random.Random(0)
    selected = set(generator.sample(range(len(mutants)), max_per_file))
    return [mutant for index, mutant in enumerate(mutants) if index in selected]


def print_summary(output_paths: Sequence[Path], mutants: Sequence[Mutant]) -> None:
    """Print the mutation count and per-mutant output paths."""
    print(f"Created {len(output_paths)} {CATEGORY} mutant(s)")
    print(f"{'No.':<5} {'Operator':<18} {'Line':<6} File")
    for index, (output_path, mutant) in enumerate(
        zip(output_paths, mutants), start=1
    ):
        print(
            f"{index:<5} {mutant.operator:<18} {mutant.line:<6} "
            f"{output_path.as_posix()}"
        )


def main(argv: list[str] | None = None) -> int:
    """Generate and write wrong-variable mutants for a C++ source file."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("source", type=Path, help="path to a C++ source file")
    argument_parser.add_argument("--max-per-file", type=int, default=40)
    args = argument_parser.parse_args(argv)

    source_path: Path = args.source
    source = source_path.read_text(encoding="utf-8")
    mutants = _limit_mutants(generate_mutants(source), args.max_per_file)
    output_paths = write_mutants(source_path, mutants, CATEGORY)
    print_summary(output_paths, mutants)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
