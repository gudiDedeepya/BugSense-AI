"""Shared data types and parsing helpers for C++ mutators."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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


def write_mutants(
    mutants: Sequence[Mutant],
    source_path: Path,
    output_dir: Path,
    project_root: Path,
) -> list[dict[str, object]]:
    """Write mutant sources and append metadata records using project-relative paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "meta.jsonl"

    def relative_path(path: Path) -> str:
        """Return a project-relative POSIX path when possible."""
        try:
            return path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    entries: list[dict[str, object]] = []
    with metadata_path.open("a", encoding="utf-8") as metadata_file:
        for mutant in mutants:
            index = 1
            while True:
                filename = (
                    f"{source_path.stem}__{mutant.category}__{index}.cpp"
                )
                output_path = output_dir / filename
                if not output_path.exists():
                    break
                index += 1

            output_path.write_text(mutant.source, encoding="utf-8")
            entry: dict[str, object] = {
                "file": relative_path(output_path),
                "category": mutant.category,
                "operator": mutant.operator,
                "line": mutant.line,
                "original_snippet": mutant.original_snippet,
                "mutated_snippet": mutant.mutated_snippet,
                "parent": relative_path(source_path),
            }
            metadata_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            entries.append(entry)
    return entries
