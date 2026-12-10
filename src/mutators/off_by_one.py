"""Generate off-by-one C++ mutants using tree-sitter syntax nodes.

Known limitation: files defining loop macros such as ``rep(...)`` or
``FOR(...)`` are skipped because their expanded loop bounds are not visible
as ordinary C++ loop statements in the parsed source.
"""

import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from tree_sitter import Node

from src.mutators.base import Mutant, has_syntax_errors, parse_cpp, replace_range, write_mutants


CATEGORY = "off_by_one"
_RELATIONAL_OPERATORS = {"<", "<=", ">", ">="}
_OPERATOR_FLIPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_LOOP_STATEMENTS = {"for_statement", "while_statement"}
_CONDITION_STATEMENTS = _LOOP_STATEMENTS | {"if_statement"}
_INTEGER_LITERAL = re.compile(r"(?:0|[1-9][0-9]*)\Z")
_FUNCTION_MACRO = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s*\((.*)$")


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


def _has_loop_macro(source: str) -> bool:
    """Return whether a preprocessor definition appears to define a loop macro."""
    for line in source.splitlines():
        match = _FUNCTION_MACRO.match(line)
        if match is None:
            continue
        name = match.group(1).casefold()
        suffix = name[3:] if name.startswith("rep") else (
            name[3:] if name.startswith("for") else ""
        )
        has_loop_name = (
            name in {"rep", "for", "loop"}
            or (name.startswith(("rep", "for")) and (not suffix or suffix.isdigit()))
        )
        if has_loop_name or re.search(r"\bfor\s*\(", match.group(2)):
            return True
    return False


def _operator_node(node: Node) -> Node | None:
    """Return the unnamed operator token of a binary expression."""
    for child in node.children:
        if not child.is_named:
            return child
    return None


def _condition_root(statement: Node) -> Node | None:
    """Return only the expression subtree belonging to a condition statement."""
    condition = statement.child_by_field_name("condition")
    if condition is None:
        return None
    if condition.type == "condition_clause":
        return condition.child_by_field_name("value")
    return condition


def _condition_comparisons(root: Node) -> Iterator[tuple[Node, Node, str]]:
    """Yield relational expressions and operator tokens inside a condition."""
    for node in _walk(root):
        if node.type != "binary_expression":
            continue
        operator = _operator_node(node)
        if operator is not None and operator.type in _RELATIONAL_OPERATORS:
            yield node, operator, operator.type


def _site(
    source_bytes: bytes,
    node: Node,
    operator: str,
    replacement: str,
) -> Site:
    """Build a site whose snippet and offsets come directly from a syntax node."""
    return Site(
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        operator=operator,
        snippet=source_bytes[node.start_byte : node.end_byte].decode("utf-8"),
        replacement=replacement,
    )


def _boundary_sites(source_bytes: bytes, root: Node) -> list[Site]:
    """Find relational operators directly inside for, while, and if conditions."""
    sites: list[Site] = []
    for statement in _walk(root):
        if statement.type not in _CONDITION_STATEMENTS:
            continue
        condition = _condition_root(statement)
        if condition is None:
            continue
        for _comparison, operator_node, operator in _condition_comparisons(condition):
            sites.append(
                _site(
                    source_bytes,
                    operator_node,
                    "flip_boundary",
                    _OPERATOR_FLIPS[operator],
                )
            )
    return sites


def _loop_start_sites(source_bytes: bytes, root: Node) -> list[Site]:
    """Find integer literal initializers declared in for-loop headers."""
    sites: list[Site] = []
    for statement in _walk(root):
        if statement.type != "for_statement":
            continue
        initializer = statement.child_by_field_name("initializer")
        if initializer is None or initializer.type != "declaration":
            continue
        for declarator in initializer.named_children:
            if declarator.type != "init_declarator":
                continue
            value = declarator.child_by_field_name("value")
            if value is None or value.type != "number_literal":
                continue
            literal = source_bytes[value.start_byte : value.end_byte].decode("utf-8")
            if _INTEGER_LITERAL.fullmatch(literal) is None:
                continue
            if literal == "0":
                replacement = "1"
            elif literal == "1":
                replacement = "0"
            else:
                replacement = str(int(literal) + 1)
            sites.append(_site(source_bytes, value, "shift_loop_start", replacement))
    return sites


def _is_simple_value(node: Node) -> bool:
    """Return whether a node is a simple bound or arithmetic index value."""
    if node.type in {"identifier", "field_identifier", "number_literal", "field_expression"}:
        return True
    if node.type == "parenthesized_expression":
        return len(node.named_children) == 1 and _is_simple_value(node.named_children[0])
    if node.type != "binary_expression":
        return False
    operator = _operator_node(node)
    if operator is None or operator.type not in {"+", "-", "*", "/", "%"}:
        return False
    children = node.named_children
    return len(children) == 2 and all(_is_simple_value(child) for child in children)


def _offset_expression(node: Node) -> Node | None:
    """Return X for a simple X-1 or X+1 expression."""
    if node.type == "parenthesized_expression":
        children = node.named_children
        if len(children) != 1:
            return None
        node = children[0]
    if node.type != "binary_expression":
        return None
    operator = _operator_node(node)
    children = node.named_children
    if (
        operator is None
        or operator.type not in {"+", "-"}
        or len(children) != 2
        or children[1].type != "number_literal"
        or children[1].text != b"1"
        or not _is_simple_value(children[0])
    ):
        return None
    return children[0]


def _loop_bound_sites(source_bytes: bytes, root: Node) -> list[Site]:
    """Perturb or remove a one-unit offset from for/while comparison bounds."""
    sites: list[Site] = []
    for statement in _walk(root):
        if statement.type not in _LOOP_STATEMENTS:
            continue
        condition = _condition_root(statement)
        if condition is None:
            continue
        for comparison, _operator, relation in _condition_comparisons(condition):
            operands = comparison.named_children
            if len(operands) != 2:
                continue
            bound = operands[1] if relation in {"<", "<="} else operands[0]
            offset_base = _offset_expression(bound)
            if offset_base is not None:
                replacement = source_bytes[
                    offset_base.start_byte : offset_base.end_byte
                ].decode("utf-8")
                sites.append(
                    _site(source_bytes, bound, "shift_loop_bound", replacement)
                )
                continue
            if not _is_simple_value(bound):
                continue
            bound_text = source_bytes[
                bound.start_byte : bound.end_byte
            ].decode("utf-8")
            sites.append(
                _site(
                    source_bytes,
                    bound,
                    "shift_loop_bound",
                    f"({bound_text} - 1)",
                )
            )
            sites.append(
                _site(
                    source_bytes,
                    bound,
                    "shift_loop_bound",
                    f"({bound_text} + 1)",
                )
            )
    return sites


def _subscript_index(node: Node) -> Node | None:
    """Get the index expression from a subscript expression."""
    arguments = next(
        (child for child in node.named_children if child.type == "subscript_argument_list"),
        None,
    )
    if arguments is None or not arguments.named_children:
        return None
    if len(arguments.named_children) != 1:
        return None
    return arguments.named_children[0]


def _index_sites(source_bytes: bytes, root: Node) -> list[Site]:
    """Shift simple subscript indexes by one or remove an existing unit offset."""
    sites: list[Site] = []
    for node in _walk(root):
        if node.type != "subscript_expression":
            continue
        index = _subscript_index(node)
        if index is None or not _is_simple_value(index):
            continue
        offset_base = _offset_expression(index)
        index_text = source_bytes[index.start_byte : index.end_byte].decode("utf-8")
        if index.type == "binary_expression" and offset_base is None:
            index_text = f"({index_text})"
        sites.append(
            _site(source_bytes, index, "shift_index", f"{index_text} + 1")
        )
        sites.append(
            _site(source_bytes, index, "shift_index", f"{index_text} - 1")
        )
        if offset_base is not None:
            replacement = source_bytes[
                offset_base.start_byte : offset_base.end_byte
            ].decode("utf-8")
            sites.append(_site(source_bytes, index, "shift_index", replacement))
    return sites


def find_sites(source: str) -> list[Site]:
    """Find all eligible off-by-one sites without scanning comments or strings."""
    if _has_loop_macro(source):
        return []
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    sites = (
        _boundary_sites(source_bytes, root)
        + _loop_start_sites(source_bytes, root)
        + _loop_bound_sites(source_bytes, root)
        + _index_sites(source_bytes, root)
    )
    protected_ranges = [
        (node.start_byte, node.end_byte)
        for node in _walk(root)
        if node.type == "comment"
        or "string" in node.type
        or node.type == "char_literal"
    ]
    return [
        site
        for site in sites
        if not any(
            site.start_byte < end and start < site.end_byte
            for start, end in protected_ranges
        )
    ]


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
    """Generate and write off-by-one mutants for a C++ source file."""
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
