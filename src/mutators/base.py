"""Shared data types and parsing helpers for C++ mutators."""

from dataclasses import dataclass

import tree_sitter_cpp
from tree_sitter import Language, Parser, Tree


@dataclass
class Mutant:
    """A single source edit and its metadata."""

    source: str
    category: str
    operator: str
    line: int
    original_snippet: str
    mutated_snippet: str


def parse_cpp(source: str) -> Tree:
    """Parse C++ source using the installed tree-sitter C++ grammar."""
    language = Language(tree_sitter_cpp.language())
    parser = Parser(language)
    return parser.parse(source.encode("utf-8"))


def has_syntax_errors(source: str) -> bool:
    """Return whether tree-sitter reports syntax errors in C++ source."""
    return parse_cpp(source).root_node.has_error


def replace_range(source_bytes: bytes, start: int, end: int, new_text: str) -> str:
    """Replace a byte range in source and decode the resulting UTF-8 text."""
    replacement = new_text.encode("utf-8")
    return (source_bytes[:start] + replacement + source_bytes[end:]).decode("utf-8")
