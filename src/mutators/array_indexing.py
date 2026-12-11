"""Generate single-edit C++ array-indexing mutants with Tree-sitter.

Only vector declarations and subscripts of std::vector, std::array, or raw
array variables are considered. Comments, strings, and preprocessor lines
(including #define) are excluded. Index expressions containing + or -, including
one-unit offsets, and loop condition/update expressions are not mutated.
Operators such as <<, >>, ->, ++, --, unary +/-, template brackets, and * or &
in declarations, pointer/reference types, or dereferences are not targets.
Map/unordered_map subscripts and non-identifier indexes are excluded.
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


CATEGORY = "array_indexing"
_SCOPE_TYPES = {
    "compound_statement",
    "for_statement",
    "while_statement",
    "if_statement",
    "switch_statement",
    "catch_clause",
}
_DECLARATOR_WRAPPERS = {
    "array_declarator",
    "attributed_declarator",
    "function_declarator",
    "init_declarator",
    "parenthesized_declarator",
    "pointer_declarator",
    "reference_declarator",
}
_TYPE_ALIASES = {
    "signed": "int",
    "signed int": "int",
    "unsigned": "unsigned int",
    "short": "short int",
    "signed short": "short int",
    "signed short int": "short int",
    "unsigned short": "unsigned short int",
    "long": "long int",
    "signed long": "long int",
    "signed long int": "long int",
    "unsigned long": "unsigned long int",
    "long long": "long long int",
    "signed long long": "long long int",
    "signed long long int": "long long int",
    "unsigned long long": "unsigned long long int",
}
_INTEGER_TYPES = {
    "bool",
    "char",
    "signed char",
    "unsigned char",
    "short int",
    "unsigned short int",
    "int",
    "unsigned int",
    "long int",
    "unsigned long int",
    "long long int",
    "unsigned long long int",
    "wchar_t",
    "char8_t",
    "char16_t",
    "char32_t",
    "size_t",
    "ptrdiff_t",
    "intmax_t",
    "uintmax_t",
}


@dataclass(frozen=True)
class Site:
    """A byte range and replacement for one source mutation."""

    start_byte: int
    end_byte: int
    operator: str
    snippet: str
    replacement: str


@dataclass(frozen=True)
class _ContainerShape:
    """A subscriptable container type and its element container, if any."""

    kind: str
    element: "_ContainerShape | None"


@dataclass(frozen=True)
class _Variable:
    """A declared variable and its lexical/function visibility ranges."""

    name: str
    type_key: str
    is_integer: bool
    container_shape: _ContainerShape | None
    function_key: tuple[int, int] | None
    scope_start: int
    scope_end: int
    declared_at: int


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
    """Build a site from a syntax node and replacement text."""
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


def _overlaps_any(node: Node, ranges: Sequence[tuple[int, int]]) -> bool:
    """Return whether a node overlaps a protected source range."""
    return any(
        node.start_byte < end and start < node.end_byte
        for start, end in ranges
    )


def _declarator_name(node: Node) -> Node | None:
    """Return the identifier declared by a declarator tree."""
    if node.type in {"identifier", "field_identifier"}:
        return node
    if node.type not in _DECLARATOR_WRAPPERS:
        return None
    declarator = node.child_by_field_name("declarator")
    if declarator is None:
        declarator = next(iter(node.named_children), None)
    return _declarator_name(declarator) if declarator is not None else None


def _contains_type(node: Node, types: set[str]) -> bool:
    """Return whether a declarator tree contains one of the requested nodes."""
    return any(descendant.type in types for descendant in _walk(node))


def _is_scalar_declarator(node: Node) -> bool:
    """Return whether a declarator names a non-pointer, non-array scalar."""
    while node.type in {
        "attributed_declarator",
        "init_declarator",
        "parenthesized_declarator",
        "reference_declarator",
    }:
        declarator = node.child_by_field_name("declarator")
        if declarator is None:
            declarator = next(iter(node.named_children), None)
        if declarator is None:
            return False
        node = declarator
    return node.type == "identifier"


def _integer_type_key(
    declaration: Node,
    type_node: Node,
    source_bytes: bytes,
) -> tuple[str, bool]:
    """Return a normalized type key and whether it is an integer type."""
    type_text = source_bytes[type_node.start_byte : type_node.end_byte].decode(
        "utf-8"
    )
    qualifiers = [
        child.text.decode("utf-8")
        for child in declaration.named_children
        if child.type == "type_qualifier"
    ]
    qualifier_text = " ".join(qualifiers)
    type_text = type_text.replace("std::", "")
    type_text = " ".join(type_text.split())
    canonical_type = _TYPE_ALIASES.get(type_text, type_text)
    type_key = " ".join(part for part in (qualifier_text, canonical_type) if part)

    integer = canonical_type in _INTEGER_TYPES or re.fullmatch(
        r"u?int(?:8|16|32|64)_t", canonical_type
    ) is not None
    return type_key, integer


def _template_base_name(type_node: Node) -> tuple[str | None, str] | None:
    """Return the optional namespace and base name of a template type."""
    template = type_node
    scope_name: str | None = None
    if type_node.type == "qualified_identifier":
        scope = type_node.child_by_field_name("scope")
        template = type_node.child_by_field_name("name")
        if scope is None or template is None:
            return None
        scope_name = scope.text.decode("utf-8")
    if template.type != "template_type":
        return None
    name = template.child_by_field_name("name")
    if name is None:
        return None
    return scope_name, name.text.decode("utf-8")


def _template_node(type_node: Node) -> Node | None:
    """Return the template-type node, unwrapping a qualified identifier."""
    if type_node.type == "qualified_identifier":
        type_node = type_node.child_by_field_name("name")
    return (
        type_node
        if type_node is not None and type_node.type == "template_type"
        else None
    )


def _template_argument_type(type_node: Node) -> Node | None:
    """Return the first type argument of a vector or array template."""
    template = _template_node(type_node)
    if template is None:
        return None
    arguments = template.child_by_field_name("arguments")
    if arguments is None or not arguments.named_children:
        return None
    argument = arguments.named_children[0]
    return (
        argument.child_by_field_name("type")
        if argument.type == "type_descriptor"
        else None
    )


def _class_container_shape(type_node: Node) -> _ContainerShape | None:
    """Describe nested std::vector and std::array element types."""
    template_name = _template_base_name(type_node)
    if template_name not in {
        (None, "vector"),
        ("std", "vector"),
        (None, "array"),
        ("std", "array"),
    }:
        return None
    element_type = _template_argument_type(type_node)
    return _ContainerShape(
        kind=template_name[1],
        element=(
            _class_container_shape(element_type)
            if element_type is not None
            else None
        ),
    )


def _array_declarator_depth(declarator: Node) -> int:
    """Count outer raw-array dimensions in a variable declarator."""
    while declarator.type == "init_declarator":
        inner = declarator.child_by_field_name("declarator")
        if inner is None:
            return 0
        declarator = inner
    depth = 0
    while declarator.type == "array_declarator":
        depth += 1
        inner = declarator.child_by_field_name("declarator")
        if inner is None:
            break
        declarator = inner
    return depth


def _container_shape(
    type_node: Node, declarator: Node
) -> _ContainerShape | None:
    """Describe the declared container and its nested subscriptable elements."""
    shape = _class_container_shape(type_node)
    array_depth = _array_declarator_depth(declarator)
    if array_depth:
        for _ in range(array_depth):
            shape = _ContainerShape(kind="raw_array", element=shape)
        return shape
    if _contains_type(declarator, {"pointer_declarator"}):
        return None
    return shape


def _function_for(node: Node) -> Node | None:
    """Return the enclosing function unless the node is inside a lambda."""
    current = node.parent
    while current is not None:
        if current.type == "lambda_expression":
            return None
        if current.type == "function_definition":
            return current
        current = current.parent
    return None


def _scope_for(node: Node, function: Node | None, root: Node) -> Node:
    """Return the nearest lexical scope containing a declaration."""
    if node.type == "parameter_declaration" and function is not None:
        return function
    current = node.parent
    while current is not None:
        if current.type in _SCOPE_TYPES:
            return current
        if current.type == "namespace_definition" and function is None:
            return current
        if current.type == "function_definition":
            return current
        current = current.parent
    return root


def _declarators(node: Node, type_node: Node) -> list[Node]:
    """List variable declarators directly owned by a declaration."""
    if node.type == "parameter_declaration":
        declarator = node.child_by_field_name("declarator")
        return [declarator] if declarator is not None else []
    return [
        child
        for child in node.named_children
        if child.start_byte != type_node.start_byte
        and _declarator_name(child) is not None
    ]


def _variables(root: Node, source_bytes: bytes) -> list[_Variable]:
    """Collect declared variables, their types, and visibility ranges."""
    variables: list[_Variable] = []
    for declaration in _walk(root):
        if declaration.type not in {"declaration", "parameter_declaration"}:
            continue
        function = _function_for(declaration)
        if declaration.type == "parameter_declaration" and function is None:
            continue
        type_node = declaration.child_by_field_name("type")
        if type_node is None:
            continue
        scope = _scope_for(declaration, function, root)
        function_key = (
            (function.start_byte, function.end_byte)
            if function is not None
            else None
        )
        type_key, type_is_integer = _integer_type_key(
            declaration, type_node, source_bytes
        )

        for declarator in _declarators(declaration, type_node):
            name_node = _declarator_name(declarator)
            if name_node is None:
                continue
            variables.append(
                _Variable(
                    name=name_node.text.decode("utf-8"),
                    type_key=type_key,
                    is_integer=(
                        type_is_integer and _is_scalar_declarator(declarator)
                    ),
                    container_shape=_container_shape(type_node, declarator),
                    function_key=function_key,
                    scope_start=scope.start_byte,
                    scope_end=scope.end_byte,
                    declared_at=(
                        function.start_byte
                        if declaration.type == "parameter_declaration"
                        and function is not None
                        else name_node.start_byte
                    ),
                )
            )
    return variables


def _function_key(node: Node) -> tuple[int, int] | None:
    """Return a stable byte-range key for the node's enclosing function."""
    function = _function_for(node)
    if function is None:
        return None
    return function.start_byte, function.end_byte


def _is_visible(variable: _Variable, use: Node) -> bool:
    """Return whether a variable's lexical scope contains this use."""
    return (
        variable.scope_start <= use.start_byte
        and use.end_byte <= variable.scope_end
        and variable.declared_at <= use.start_byte
    )


def _resolve_variable(
    name: str,
    use: Node,
    variables: Sequence[_Variable],
    function_key: tuple[int, int] | None,
    include_globals: bool,
) -> _Variable | None:
    """Resolve the nearest visible variable with the requested name."""
    candidates = [
        variable
        for variable in variables
        if variable.name == name
        and _is_visible(variable, use)
        and (
            variable.function_key == function_key
            or (
                include_globals
                and function_key is not None
                and variable.function_key is None
            )
        )
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda variable: (
            variable.function_key == function_key,
            -(variable.scope_end - variable.scope_start),
            variable.declared_at,
        ),
    )


def _subscript_container(node: Node) -> Node | None:
    """Return the container expression from a subscript expression."""
    return next(
        (
            child
            for child in node.named_children
            if child.type != "subscript_argument_list"
        ),
        None,
    )


def _subscript_index(node: Node) -> Node | None:
    """Return the sole index expression from a subscript expression."""
    arguments = next(
        (
            child
            for child in node.named_children
            if child.type == "subscript_argument_list"
        ),
        None,
    )
    if arguments is None or len(arguments.named_children) != 1:
        return None
    return arguments.named_children[0]


def _container_identifier(node: Node) -> Node | None:
    """Resolve a subscript chain to its underlying variable identifier."""
    if node.type == "identifier":
        return node
    if node.type == "parenthesized_expression" and len(node.named_children) == 1:
        return _container_identifier(node.named_children[0])
    if node.type == "subscript_expression":
        container = _subscript_container(node)
        return _container_identifier(container) if container is not None else None
    return None


def _subscript_depth(node: Node) -> int | None:
    """Count consumed subscripts between an expression and its variable."""
    if node.type == "identifier":
        return 0
    if node.type == "parenthesized_expression" and len(node.named_children) == 1:
        return _subscript_depth(node.named_children[0])
    if node.type == "subscript_expression":
        container = _subscript_container(node)
        if container is None:
            return None
        depth = _subscript_depth(container)
        return depth + 1 if depth is not None else None
    return None


def _is_eligible_subscript(
    node: Node,
    variables: Sequence[_Variable],
    function_key: tuple[int, int] | None,
) -> bool:
    """Return whether a subscript indexes a vector, std::array, or raw array."""
    container = _subscript_container(node)
    if container is None:
        return False
    identifier = _container_identifier(container)
    depth = _subscript_depth(container)
    if identifier is None or depth is None:
        return False
    variable = _resolve_variable(
        identifier.text.decode("utf-8"),
        node,
        variables,
        function_key,
        include_globals=True,
    )
    if variable is None:
        return False
    shape = variable.container_shape
    for _ in range(depth):
        if shape is None:
            return False
        shape = shape.element
    return shape is not None


def _integer_value(node: Node | None, source_bytes: bytes) -> int | None:
    """Parse a plain decimal integer literal."""
    if node is None or node.type != "number_literal":
        return None
    text = source_bytes[node.start_byte : node.end_byte].decode("utf-8")
    try:
        return int(text, 10)
    except ValueError:
        return None


def _shrink_container_sites(
    root: Node,
    source_bytes: bytes,
    protected_ranges: Sequence[tuple[int, int]],
    variables: Sequence[_Variable],
) -> list[Site]:
    """Shrink the recognized size argument in vector declarations."""
    sites: list[Site] = []
    for declaration in _walk(root):
        if declaration.type != "declaration":
            continue
        type_node = declaration.child_by_field_name("type")
        if type_node is None:
            continue
        template_type = _template_base_name(type_node)
        if template_type not in {(None, "vector"), ("std", "vector")}:
            continue
        for declarator in _declarators(declaration, type_node):
            size: Node | None = None
            if declarator.type == "init_declarator":
                arguments = declarator.child_by_field_name("value")
                if (
                    arguments is not None
                    and arguments.type == "argument_list"
                    and len(arguments.named_children) == 1
                ):
                    size = arguments.named_children[0]
            elif declarator.type == "function_declarator":
                parameters = declarator.child_by_field_name("parameters")
                if parameters is not None and len(parameters.named_children) == 1:
                    parameter = parameters.named_children[0]
                    parameter_type = parameter.child_by_field_name("type")
                    function_key = _function_key(declaration)
                    if (
                        parameter.type == "parameter_declaration"
                        and parameter_type is not None
                        and parameter_type.type == "type_identifier"
                        and parameter.child_by_field_name("declarator") is None
                        and _resolve_variable(
                            parameter_type.text.decode("utf-8"),
                            declaration,
                            variables,
                            function_key,
                            include_globals=True,
                        )
                        is not None
                    ):
                        size = parameter_type
            if size is None:
                continue
            replacement: str | None = None
            if size.type == "identifier":
                replacement = f"{size.text.decode('utf-8')} / 2"
            elif size.type == "type_identifier":
                replacement = f"{size.text.decode('utf-8')} / 2"
            elif size.type == "binary_expression":
                left = size.child_by_field_name("left")
                operator = size.child_by_field_name("operator")
                right = size.child_by_field_name("right")
                if (
                    left is not None
                    and left.type == "identifier"
                    and operator is not None
                    and operator.text == b"+"
                    and _integer_value(right, source_bytes) == 1
                ):
                    replacement = left.text.decode("utf-8")
            if (
                replacement is not None
                and not _overlaps_any(size, protected_ranges)
            ):
                sites.append(
                    _site(
                        source_bytes,
                        size,
                        "shrink_container_size",
                        replacement,
                    )
                )
    return sites


def _dimension_site(
    node: Node,
    source_bytes: bytes,
    variables: Sequence[_Variable],
    function_key: tuple[int, int] | None,
) -> Site | None:
    """Swap two identifier indexes in an exact two-dimensional access."""
    inner = _subscript_container(node)
    if inner is None or inner.type != "subscript_expression":
        return None
    inner_container = _subscript_container(inner)
    if inner_container is None or inner_container.type == "subscript_expression":
        return None
    parent = node.parent
    if (
        parent is not None
        and parent.type == "subscript_expression"
        and (parent_container := _subscript_container(parent)) is not None
        and parent_container.start_byte == node.start_byte
        and parent_container.end_byte == node.end_byte
    ):
        return None

    first_index = _subscript_index(inner)
    second_index = _subscript_index(node)
    if (
        first_index is None
        or second_index is None
        or first_index.type != "identifier"
        or second_index.type != "identifier"
        or not _is_eligible_subscript(node, variables, function_key)
    ):
        return None
    root_container = _container_identifier(inner_container)
    if root_container is None:
        return None

    container_text = source_bytes[
        root_container.start_byte : root_container.end_byte
    ].decode("utf-8")
    first_text = source_bytes[
        first_index.start_byte : first_index.end_byte
    ].decode("utf-8")
    second_text = source_bytes[
        second_index.start_byte : second_index.end_byte
    ].decode("utf-8")
    replacement = f"{container_text}[{second_text}][{first_text}]"
    return _site(source_bytes, node, "swap_dimensions", replacement)


def _index_sites(
    node: Node,
    source_bytes: bytes,
    variables: Sequence[_Variable],
    function_key: tuple[int, int] | None,
) -> list[Site]:
    """Build index-variable, scale, and constant-index mutation sites."""
    index = _subscript_index(node)
    if index is None or index.type != "identifier":
        return []
    index_name = index.text.decode("utf-8")
    sites: list[Site] = []

    if function_key is not None:
        index_variable = _resolve_variable(
            index_name,
            node,
            variables,
            function_key,
            include_globals=False,
        )
        if index_variable is not None and index_variable.is_integer:
            alternatives = {
                variable.name
                for variable in variables
                if variable.function_key == function_key
                and variable.name != index_name
                and variable.is_integer
                and variable.type_key == index_variable.type_key
                and _is_visible(variable, node)
            }
            for name in sorted(alternatives):
                sites.append(
                    _site(
                        source_bytes,
                        index,
                        "change_index_variable",
                        name,
                    )
                )

        size_variable = _resolve_variable(
            "n",
            node,
            variables,
            function_key,
            include_globals=False,
        )
        if size_variable is not None and size_variable.is_integer:
            sites.append(_site(source_bytes, index, "constant_index", "0"))
            sites.append(
                _site(
                    source_bytes,
                    index,
                    "constant_index",
                    f"{size_variable.name} - 1",
                )
            )

    sites.append(
        _site(
            source_bytes,
            index,
            "scale_index",
            f"2 * {index_name}",
        )
    )
    sites.append(
        _site(
            source_bytes,
            index,
            "scale_index",
            f"{index_name} / 2",
        )
    )
    return sites


def find_sites(source: str) -> list[Site]:
    """Find eligible vector-size and array-index mutation sites."""
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    protected_ranges = _protected_ranges(root)
    variables = _variables(root, source_bytes)
    sites = _shrink_container_sites(
        root, source_bytes, protected_ranges, variables
    )

    for node in _walk(root):
        if (
            node.type != "subscript_expression"
            or _overlaps_any(node, protected_ranges)
        ):
            continue
        function_key = _function_key(node)
        if not _is_eligible_subscript(node, variables, function_key):
            continue
        dimension_site = _dimension_site(
            node, source_bytes, variables, function_key
        )
        if dimension_site is not None:
            sites.append(dimension_site)
        sites.extend(_index_sites(node, source_bytes, variables, function_key))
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
    """Generate and write array-indexing mutants for a C++ source file."""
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
