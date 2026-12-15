"""Generate C++ mutants by removing resets from input-driven test-case loops."""

import argparse
import random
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


CATEGORY = "missing_reset"
_OPERATOR = "remove_reset"
_LOOP_TYPES = {"for_statement", "while_statement"}
_SCOPE_TYPES = {
    "class_specifier",
    "compound_statement",
    "for_statement",
    "function_definition",
    "namespace_definition",
    "translation_unit",
    "while_statement",
}
_RESET_CONSTANTS = {
    "0",
    "false",
    "-1",
    "1",
    "INT_MAX",
    "INT_MIN",
    "LLONG_MAX",
    "LLONG_MIN",
    '""',
}
_RESET_METHODS = {"assign", "clear", "resize"}
_RESET_FUNCTIONS = {"fill", "memset"}
_RESET_PREFIX_STATEMENTS = 5


@dataclass(frozen=True)
class Variable:
    """A declaration and the lexical scope in which its name is visible."""

    name: str
    declared_at: int
    scope_start: int
    scope_end: int


@dataclass(frozen=True)
class Site:
    """A source range containing one reset statement to remove."""

    start_byte: int
    end_byte: int
    snippet: str


def _walk(node: Node) -> Iterator[Node]:
    """Yield a node and all named descendants in source order."""
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _scope_for(node: Node) -> Node | None:
    """Find the nearest lexical scope containing a declaration."""
    current = node.parent
    while current is not None:
        if current.type in _SCOPE_TYPES:
            return current
        current = current.parent
    return None


def _declared_name(declarator: Node | None) -> Node | None:
    """Find a simple declared identifier through supported declarator shapes."""
    if declarator is None:
        return None
    if declarator.type == "init_declarator":
        return _declared_name(declarator.child_by_field_name("declarator"))
    if declarator.type == "identifier":
        return declarator
    if declarator.type in {
        "array_declarator",
        "parenthesized_declarator",
        "pointer_declarator",
        "reference_declarator",
    }:
        return _declared_name(declarator.child_by_field_name("declarator"))
    return None


def _collect_variables(root: Node) -> list[Variable]:
    """Collect declared identifiers and their lexical visibility ranges."""
    variables: list[Variable] = []
    for node in _walk(root):
        if node.type not in {"declaration", "parameter_declaration"}:
            continue
        scope = _scope_for(node)
        if scope is None:
            continue
        if node.type == "parameter_declaration":
            declarators = [node.child_by_field_name("declarator")]
        else:
            type_node = node.child_by_field_name("type")
            declarators = [
                child
                for child in node.named_children
                if child != type_node
            ]
        for declarator in declarators:
            name_node = _declared_name(declarator)
            if name_node is None:
                continue
            variables.append(
                Variable(
                    name=name_node.text.decode("utf-8"),
                    declared_at=name_node.end_byte,
                    scope_start=scope.start_byte,
                    scope_end=scope.end_byte,
                )
            )
    return variables


def _base_identifier(node: Node | None) -> Node | None:
    """Return a simple variable identifier behind element/member expressions."""
    if node is None:
        return None
    if node.type == "identifier":
        return node
    if node.type in {
        "field_expression",
        "parenthesized_expression",
        "pointer_expression",
        "subscript_expression",
    }:
        return _base_identifier(node.named_children[0] if node.named_children else None)
    if node.type == "call_expression":
        function = node.child_by_field_name("function")
        if function is not None and function.type == "field_expression":
            return _base_identifier(function.child_by_field_name("argument"))
    return None


def _visible_declaration(
    identifier: Node, variables: Sequence[Variable]
) -> Variable | None:
    """Resolve the nearest preceding declaration visible at an identifier."""
    name = identifier.text.decode("utf-8")
    candidates = [
        variable
        for variable in variables
        if variable.name == name
        and variable.declared_at <= identifier.start_byte
        and variable.scope_start <= identifier.start_byte < variable.scope_end
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda variable: (
            variable.scope_end - variable.scope_start,
            -variable.declared_at,
        ),
    )


def _is_outer_variable(
    identifier: Node | None,
    loop: Node,
    variables: Sequence[Variable],
) -> bool:
    """Check that the resolved variable was declared before and scopes over loop."""
    if identifier is None:
        return False
    variable = _visible_declaration(identifier, variables)
    return (
        variable is not None
        and variable.declared_at < loop.start_byte
        and variable.scope_start <= loop.start_byte < variable.scope_end
    )


def _constant_value(node: Node | None) -> bool:
    """Check for one of the explicitly supported reset constants."""
    while node is not None and node.type == "parenthesized_expression":
        node = node.named_children[0] if node.named_children else None
    return (
        node is not None
        and "".join(node.text.decode("utf-8").split()) in _RESET_CONSTANTS
    )


def _assignment(node: Node | None) -> tuple[Node, Node] | None:
    """Return the left and right sides of a plain assignment expression."""
    if node is None or node.type != "assignment_expression":
        return None
    operator = node.child_by_field_name("operator")
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    if (
        operator is None
        or operator.type != "="
        or left is None
        or right is None
    ):
        return None
    return left, right


def _statement_expression(statement: Node) -> Node | None:
    """Get the expression of a standalone expression statement."""
    if statement.type != "expression_statement" or not statement.named_children:
        return None
    return statement.named_children[0]


def _reset_assignment(
    statement: Node,
    loop: Node,
    variables: Sequence[Variable],
) -> bool:
    """Check for a constant assignment to an outer scalar variable."""
    parts = _assignment(_statement_expression(statement))
    if parts is None:
        return False
    left, right = parts
    return (
        left.type == "identifier"
        and _constant_value(right)
        and _is_outer_variable(left, loop, variables)
    )


def _call_name(function: Node | None) -> str:
    """Return a call's unqualified name."""
    if function is None:
        return ""
    if function.type == "field_expression":
        field = function.child_by_field_name("field")
        return field.text.decode("utf-8") if field is not None else ""
    return function.text.decode("utf-8").strip().split("::")[-1]


def _reset_call(
    statement: Node,
    loop: Node,
    variables: Sequence[Variable],
) -> bool:
    """Check for a reset method or fill/memset call on an outer variable."""
    expression = _statement_expression(statement)
    if expression is None or expression.type != "call_expression":
        return False
    function = expression.child_by_field_name("function")
    name = _call_name(function)
    if name in _RESET_METHODS and function is not None:
        if function.type != "field_expression":
            return False
        receiver = function.child_by_field_name("argument")
        return _is_outer_variable(
            _base_identifier(receiver), loop, variables
        )
    if name not in _RESET_FUNCTIONS:
        return False
    arguments = expression.child_by_field_name("arguments")
    if arguments is None or not arguments.named_children:
        return False
    return _is_outer_variable(
        _base_identifier(arguments.named_children[0]), loop, variables
    )


def _reset_loop(
    statement: Node,
    loop: Node,
    variables: Sequence[Variable],
) -> bool:
    """Check for a for-loop whose sole statement resets an outer array element."""
    if statement.type != "for_statement":
        return False
    body = statement.child_by_field_name("body")
    if body is None:
        return False
    if body.type == "compound_statement":
        body_statements = body.named_children
        if len(body_statements) != 1:
            return False
        body_statement = body_statements[0]
    else:
        body_statement = body
    parts = _assignment(_statement_expression(body_statement))
    if parts is None:
        return False
    left, right = parts
    if left.type != "subscript_expression" or not _constant_value(right):
        return False
    return _is_outer_variable(
        _base_identifier(left), loop, variables
    )


def _is_input_stream(node: Node | None) -> bool:
    """Check whether an expression is a cin stream or a chained extraction."""
    if node is None:
        return False
    if node.type in {"identifier", "qualified_identifier"}:
        return node.text.decode("utf-8") in {"cin", "std::cin"}
    if node.type == "parenthesized_expression" and node.named_children:
        return _is_input_stream(node.named_children[0])
    if node.type == "binary_expression":
        operator = node.child_by_field_name("operator")
        return (
            operator is not None
            and operator.type == ">>"
            and _is_input_stream(node.child_by_field_name("left"))
        )
    return False


def _reads_input(body: Node) -> bool:
    """Check whether a loop body contains cin extraction or a getline call."""
    for node in _walk(body):
        if node.type == "binary_expression":
            operator = node.child_by_field_name("operator")
            if (
                operator is not None
                and operator.type == ">>"
                and _is_input_stream(node.child_by_field_name("left"))
            ):
                return True
        elif node.type == "call_expression":
            function = node.child_by_field_name("function")
            if _call_name(function) == "getline":
                return True
    return False


def _site(source_bytes: bytes, statement: Node) -> Site:
    """Create a deletion site for one reset statement."""
    return Site(
        start_byte=statement.start_byte,
        end_byte=statement.end_byte,
        snippet=source_bytes[statement.start_byte : statement.end_byte].decode(
            "utf-8"
        ),
    )


def find_sites(source: str) -> list[Site]:
    """Find reset statements near the top of input-driven test-case loops."""
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    variables = _collect_variables(root)
    sites: list[Site] = []
    for loop in _walk(root):
        if loop.type not in _LOOP_TYPES:
            continue
        body = loop.child_by_field_name("body")
        if body is None or not _reads_input(body):
            continue
        statements = (
            body.named_children
            if body.type == "compound_statement"
            else [body]
        )
        for statement in statements[:_RESET_PREFIX_STATEMENTS]:
            if (
                _reset_assignment(statement, loop, variables)
                or _reset_call(statement, loop, variables)
                or _reset_loop(statement, loop, variables)
            ):
                sites.append(_site(source_bytes, statement))
    return sites


def _apply_site(source: str, site: Site) -> Mutant:
    """Delete one reset statement using its Tree-sitter byte range."""
    source_bytes = source.encode("utf-8")
    mutated_source = replace_range(
        source_bytes, site.start_byte, site.end_byte, ""
    )
    line = source_bytes[:site.start_byte].count(b"\n") + 1
    return Mutant(
        source=mutated_source,
        category=CATEGORY,
        operator=_OPERATOR,
        line=line,
        original_snippet=site.snippet,
        mutated_snippet="",
    )


def _limit_mutants(
    mutants: Sequence[Mutant], max_per_file: int
) -> list[Mutant]:
    """Select a deterministic capped subset."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")
    if len(mutants) <= max_per_file:
        return list(mutants)
    generator = random.Random(0)
    selected = set(generator.sample(range(len(mutants)), max_per_file))
    return [
        mutant
        for index, mutant in enumerate(mutants)
        if index in selected
    ]


def generate_mutants(source: str) -> list[Mutant]:
    """Generate syntax-valid mutants, each removing exactly one reset."""
    mutants: list[Mutant] = []
    seen_sources: set[str] = set()
    for site in find_sites(source):
        mutant = _apply_site(source, site)
        if (
            mutant.source != source
            and mutant.source not in seen_sources
            and not has_syntax_errors(mutant.source)
        ):
            mutants.append(mutant)
            seen_sources.add(mutant.source)
    return mutants


def main(argv: list[str] | None = None) -> int:
    """Generate and write missing-reset mutants for a C++ source file."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "source", type=Path, help="path to a C++ source file"
    )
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
