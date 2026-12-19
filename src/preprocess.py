"""C++ source normalization with source-line tracking."""

from __future__ import annotations

import tree_sitter_cpp
from tree_sitter import Language, Node, Parser


_STRING_NODE_TYPES = {
    "char_literal",
    "raw_string_literal",
    "string_literal",
    "system_lib_string",
}
_WHITESPACE = b" \t\v\f\r"


def _parse(source: bytes):
    """Parse source bytes with the repository's C++ tree-sitter grammar."""
    parser = Parser(Language(tree_sitter_cpp.language()))
    return parser.parse(source)


def _nodes_of_types(root: Node, node_types: set[str]) -> list[Node]:
    """Return all descendant nodes whose type belongs to a requested set."""
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in node_types:
            found.append(node)
        stack.extend(reversed(node.children))
    return found


def _included_rows(root: Node) -> set[int]:
    """Find source rows occupied by preprocessor include directives."""
    rows: set[int] = set()
    for node in _nodes_of_types(root, {"preproc_include"}):
        first_row = node.start_point.row
        last_row = node.end_point.row
        if last_row > first_row and node.end_point.column == 0:
            last_row -= 1
        rows.update(range(first_row, last_row + 1))
    return rows


def _mask_comments(source: bytes, root: Node) -> bytes:
    """Replace comments with whitespace while retaining all line endings."""
    masked = bytearray(source)
    for node in _nodes_of_types(root, {"comment"}):
        for index in range(node.start_byte, node.end_byte):
            if masked[index] not in (ord("\n"), ord("\r")):
                masked[index] = ord(" ")
    return bytes(masked)


def _inside_span(position: int, spans: list[tuple[int, int]]) -> bool:
    """Return whether a byte position belongs to a literal span."""
    return any(start <= position < end for start, end in spans)


def _collapse_line(
    line: bytes,
    line_start: int,
    literal_spans: list[tuple[int, int]],
) -> bytes:
    """Remove indentation and collapse non-literal horizontal whitespace."""
    ending = b""
    content = line
    if content.endswith(b"\r\n"):
        content, ending = content[:-2], b"\r\n"
    elif content.endswith((b"\n", b"\r")):
        ending = content[-1:]
        content = content[:-1]

    left = 0
    while (
        left < len(content)
        and content[left] in _WHITESPACE
        and not _inside_span(line_start + left, literal_spans)
    ):
        left += 1
    right = len(content)
    while (
        right > left
        and content[right - 1] in _WHITESPACE
        and not _inside_span(line_start + right - 1, literal_spans)
    ):
        right -= 1

    result = bytearray()
    index = left
    while index < right:
        absolute_index = line_start + index
        if _inside_span(absolute_index, literal_spans):
            result.append(content[index])
            index += 1
        elif content[index] in _WHITESPACE:
            result.append(ord(" "))
            index += 1
            while (
                index < right
                and content[index] in _WHITESPACE
                and not _inside_span(line_start + index, literal_spans)
            ):
                index += 1
        else:
            result.append(content[index])
            index += 1
    return bytes(result) + ending


def normalize_code(code: str) -> tuple[str, list[int]]:
    """Remove comments, includes, blank lines, and redundant spaces.

    The returned line map maps each output line's 1-based position to its
    original 1-based source line.
    """
    source = code.encode("utf-8")
    original_tree = _parse(source)
    include_rows = _included_rows(original_tree.root_node)
    uncommented = _mask_comments(source, original_tree.root_node)
    source_lines = uncommented.splitlines(keepends=True)

    retained_lines: list[tuple[bytes, int]] = [
        (line, row + 1)
        for row, line in enumerate(source_lines)
        if row not in include_rows
    ]
    intermediate = b"".join(line for line, _original_row in retained_lines)
    normalized_tree = _parse(intermediate)
    literal_spans = [
        (node.start_byte, node.end_byte)
        for node in _nodes_of_types(
            normalized_tree.root_node, _STRING_NODE_TYPES
        )
    ]

    output_lines: list[bytes] = []
    line_map: list[int] = []
    byte_offset = 0
    for line, original_row in retained_lines:
        normalized_line = _collapse_line(line, byte_offset, literal_spans)
        content = normalized_line.rstrip(b"\r\n")
        has_literal = any(
            start < byte_offset + len(line)
            and end > byte_offset
            for start, end in literal_spans
        )
        if content.strip(_WHITESPACE) or has_literal:
            output_lines.append(normalized_line)
            line_map.append(original_row)
        byte_offset += len(line)

    normalized = b"".join(output_lines).decode("utf-8")
    return normalized, line_map
