"""Generate single-edit integer-overflow mutants for contest-style C++."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from tree_sitter import Node

from src.mutators.base import (
    Mutant,
    has_syntax_errors,
    parse_cpp,
    replace_range,
    write_mutants,
)


CATEGORY = "integer_overflow"
_SKIP_MARKERS = (
    re.compile(r"^\s*#\s*define\s+int\s+long\s+long\b", re.MULTILINE),
)
_WIDE_TYPES = {"long long", "long long int", "int64_t", "long"}
_WIDE_ALIAS_TYPES = {"long long", "long long int", "int64_t"}
_DECLARATION_NODES = {
    "declaration",
    "field_declaration",
    "for_range_declaration",
    "parameter_declaration",
}


@dataclass(frozen=True)
class Site:
    """A byte range and replacement for one mutation site."""

    start_byte: int
    end_byte: int
    operator: str
    snippet: str
    replacement: str


def _walk(node: Node) -> Iterator[Node]:
    """Yield a syntax-tree node and all of its descendants."""
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _contains_function_declarator(node: Node) -> bool:
    """Return whether a declaration declares a function rather than a variable."""
    return any(descendant.type == "function_declarator" for descendant in _walk(node))


def _call_name(function: Node | None) -> str:
    """Return a call's unqualified name."""
    if function is None:
        return ""
    if function.type == "field_expression":
        field = function.child_by_field_name("field")
        return field.text.decode("utf-8") if field is not None else ""
    return function.text.decode("utf-8").strip().split("::")[-1]


def _has_unsupported_io(source: str, root: Node) -> bool:
    """Skip formatted C I/O and long-long format strings."""
    if any(marker.search(source) for marker in _SKIP_MARKERS):
        return True
    for node in _walk(root):
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if _call_name(function) in {"scanf", "printf"}:
                return True
        elif node.type in {"string_literal", "raw_string_literal"}:
            if "%lld" in node.text.decode("utf-8"):
                return True
    return False


def _wide_aliases(root: Node) -> set[str]:
    """Collect aliases directly naming long long or int64_t."""
    aliases: set[str] = set()
    for node in _walk(root):
        if node.type == "type_definition":
            underlying_type = node.child_by_field_name("type")
            alias_name = node.child_by_field_name("declarator")
        elif node.type == "alias_declaration":
            underlying_type = node.child_by_field_name("type")
            alias_name = node.child_by_field_name("name")
        else:
            continue
        if (
            underlying_type is not None
            and alias_name is not None
            and underlying_type.text.decode("utf-8").strip()
            in _WIDE_ALIAS_TYPES
            and alias_name.type == "type_identifier"
        ):
            aliases.add(alias_name.text.decode("utf-8"))
    return aliases


def _is_wide_type(type_text: str, aliases: set[str]) -> bool:
    """Check built-in wide spellings and aliases discovered in this file."""
    return type_text.strip() in _WIDE_TYPES or type_text.strip() in aliases


def _site(
    source_bytes: bytes, node: Node, operator: str, replacement: str
) -> Site:
    """Build a mutation site from a syntax node and replacement text."""
    return Site(
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        operator=operator,
        snippet=source_bytes[node.start_byte : node.end_byte].decode("utf-8"),
        replacement=replacement,
    )


def _declaration_sites(
    source_bytes: bytes, root: Node, aliases: set[str]
) -> list[Site]:
    """Find wide types used in variables and function parameters."""
    sites: list[Site] = []
    for node in _walk(root):
        if node.type not in _DECLARATION_NODES:
            continue
        if node.type != "parameter_declaration" and _contains_function_declarator(node):
            continue
        for child in node.named_children:
            if child.type not in {"primitive_type", "sized_type_specifier", "type_identifier"}:
                continue
            type_text = source_bytes[child.start_byte : child.end_byte].decode("utf-8")
            if _is_wide_type(type_text, aliases):
                sites.append(_site(source_bytes, child, "narrow_decl_type", "int"))
    return sites


def _cast_sites(
    source_bytes: bytes, root: Node, aliases: set[str]
) -> list[Site]:
    """Find explicit casts to a supported wide integer type."""
    sites: list[Site] = []
    for node in _walk(root):
        if node.type != "cast_expression":
            continue
        type_node = next(
            (child for child in node.named_children if child.type == "type_descriptor"),
            None,
        )
        operand = next(
            (child for child in node.named_children if child.type != "type_descriptor"),
            None,
        )
        if type_node is None or operand is None:
            continue
        type_text = source_bytes[type_node.start_byte : type_node.end_byte].decode("utf-8")
        if not _is_wide_type(type_text, aliases):
            continue
        replacement = source_bytes[operand.start_byte : operand.end_byte].decode("utf-8")
        sites.append(_site(source_bytes, node, "drop_ll_cast", replacement))
    return sites


def _template_argument_sites(
    source_bytes: bytes, root: Node, aliases: set[str]
) -> list[Site]:
    """Find supported wide integer types inside template type arguments."""
    sites: list[Site] = []
    seen_ranges: set[tuple[int, int]] = set()
    for node in _walk(root):
        if node.type != "template_type":
            continue
        argument_list = next(
            (
                child
                for child in node.named_children
                if child.type == "template_argument_list"
            ),
            None,
        )
        if argument_list is None:
            continue
        for argument in _walk(argument_list):
            if argument.type != "type_descriptor":
                continue
            type_text = source_bytes[
                argument.start_byte : argument.end_byte
            ].decode("utf-8")
            edit_range = (argument.start_byte, argument.end_byte)
            if _is_wide_type(type_text, aliases) and edit_range not in seen_ranges:
                sites.append(
                    _site(source_bytes, argument, "narrow_template_arg", "int")
                )
                seen_ranges.add(edit_range)
    return sites


def _narrow_cast_sites(
    source_bytes: bytes, root: Node, aliases: set[str]
) -> list[Site]:
    """Find C-style and static_cast targets with supported wide integer types."""
    sites: list[Site] = []
    for node in _walk(root):
        type_nodes: list[Node] = []
        if node.type == "cast_expression":
            type_nodes = [
                child
                for child in node.named_children
                if child.type == "type_descriptor"
            ]
        elif node.type == "template_function":
            function_name = next(
                (
                    child
                    for child in node.named_children
                    if child.type == "identifier"
                ),
                None,
            )
            if function_name is None:
                continue
            name_text = source_bytes[
                function_name.start_byte : function_name.end_byte
            ]
            if name_text != b"static_cast":
                continue
            argument_list = next(
                (
                    child
                    for child in node.named_children
                    if child.type == "template_argument_list"
                ),
                None,
            )
            if argument_list is not None:
                type_nodes = [
                    child
                    for child in argument_list.named_children
                    if child.type == "type_descriptor"
                ]

        for type_node in type_nodes:
            type_text = source_bytes[
                type_node.start_byte : type_node.end_byte
            ].decode("utf-8")
            if _is_wide_type(type_text, aliases):
                sites.append(
                    _site(source_bytes, type_node, "narrow_cast_type", "int")
                )
    return sites


def _leading_literal_sites(source_bytes: bytes, root: Node) -> list[Site]:
    """Find products whose left operand is the widening literal 1LL or 1ll."""
    sites: list[Site] = []
    for node in _walk(root):
        if node.type != "binary_expression":
            continue
        if not any(child.type == "*" for child in node.children):
            continue
        named_children = node.named_children
        if len(named_children) < 2 or named_children[0].type != "number_literal":
            continue
        literal = source_bytes[
            named_children[0].start_byte : named_children[0].end_byte
        ]
        if literal not in {b"1LL", b"1ll"}:
            continue
        replacement = source_bytes[
            named_children[1].start_byte : named_children[1].end_byte
        ].decode("utf-8")
        sites.append(_site(source_bytes, node, "drop_ll_literal", replacement))
    return sites


def find_sites(source: str) -> list[Site]:
    """Find eligible one-edit integer-overflow mutation sites."""
    source_bytes = source.encode("utf-8")
    root = parse_cpp(source).root_node
    if _has_unsupported_io(source, root):
        return []
    aliases = _wide_aliases(root)
    return (
        _declaration_sites(source_bytes, root, aliases)
        + _template_argument_sites(source_bytes, root, aliases)
        + _cast_sites(source_bytes, root, aliases)
        + _narrow_cast_sites(source_bytes, root, aliases)
        + _leading_literal_sites(source_bytes, root)
    )


def apply_site(source: str, site: Site) -> Mutant:
    """Apply one mutation site and return its source and edit metadata."""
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


def generate_mutants(source: str) -> list[Mutant]:
    """Generate syntax-valid mutants with exactly one edit each."""
    mutants: list[Mutant] = []
    seen_sources: set[str] = set()
    for site in find_sites(source):
        mutant = apply_site(source, site)
        if (
            mutant.source != source
            and mutant.source not in seen_sources
            and not has_syntax_errors(mutant.source)
        ):
            mutants.append(mutant)
            seen_sources.add(mutant.source)
    return mutants


def main() -> int:
    """Generate mutant files and append their metadata for a C++ input file."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("source", type=Path, help="path to a C++ source file")
    args = argument_parser.parse_args()

    source_path: Path = args.source
    source = source_path.read_text(encoding="utf-8")
    mutants = generate_mutants(source)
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
