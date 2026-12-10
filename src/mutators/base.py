"""Shared data types and parsing helpers for C++ mutators."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, overload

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


def _normalized_path(path: str | Path, project_root: Path) -> str:
    """Resolve a path to a canonical comparison string."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return str(candidate.resolve()).casefold()


def _relative_posix(path: Path, project_root: Path) -> str:
    """Return a project-relative POSIX path when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _write_category(
    source_path: Path,
    mutants: Sequence[Mutant],
    category: str,
    output_dir: Path,
    project_root: Path,
) -> tuple[list[Path], list[dict[str, object]]]:
    """Replace one parent's category output with a fresh mutant set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "meta.jsonl"
    parent_key = _normalized_path(source_path, project_root)
    retained_lines: list[str] = []
    if metadata_path.exists():
        for line in metadata_path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not line.strip():
                retained_lines.append(line)
                continue
            record = json.loads(line)
            same_record = (
                record.get("category") == category
                and isinstance(record.get("parent"), str)
                and _normalized_path(record["parent"], project_root) == parent_key
            )
            if same_record:
                old_file_value = record.get("file")
                if isinstance(old_file_value, str):
                    old_file = Path(old_file_value)
                    if not old_file.is_absolute():
                        old_file = project_root / old_file
                    if old_file.resolve().parent == output_dir.resolve():
                        old_file.unlink(missing_ok=True)
            else:
                retained_lines.append(line)
    metadata_path.write_text("".join(retained_lines), encoding="utf-8")

    written_paths: list[Path] = []
    entries: list[dict[str, object]] = []
    with metadata_path.open("a", encoding="utf-8") as metadata_file:
        for index, mutant in enumerate(mutants, start=1):
            output_path = output_dir / (
                f"{source_path.stem}__{category}__{index}.cpp"
            )
            while output_path.exists():
                index += 1
                output_path = output_dir / (
                    f"{source_path.stem}__{category}__{index}.cpp"
                )
            output_path.write_text(mutant.source, encoding="utf-8")
            entry: dict[str, object] = {
                "file": _relative_posix(output_path, project_root),
                "category": category,
                "operator": mutant.operator,
                "line": mutant.line,
                "original_snippet": mutant.original_snippet,
                "mutated_snippet": mutant.mutated_snippet,
                "parent": _relative_posix(source_path, project_root),
            }
            metadata_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            entries.append(entry)
            written_paths.append(output_path)
    return written_paths, entries


@overload
def write_mutants(
    source_path: Path, mutants: list[Mutant], category: str
) -> list[Path]:
    """Write mutants to the standard data/mutants location."""
    ...


@overload
def write_mutants(
    source_path: Sequence[Mutant],
    mutants: Path,
    category: Path,
    project_root: Path,
) -> list[dict[str, object]]:
    """Compatibility overload for the pipeline's existing writer call."""
    ...


def write_mutants(
    source_path: Path | Sequence[Mutant],
    mutants: Sequence[Mutant] | Path,
    category: str | Path,
    project_root: Path | None = None,
) -> list[Path] | list[dict[str, object]]:
    """Write mutants and idempotently replace metadata for each parent/category.

    The three-argument form is the public mutator API. The four-argument form
    preserves the older pipeline call convention.
    """
    if isinstance(source_path, Path):
        if not isinstance(mutants, Sequence) or not isinstance(category, str):
            raise TypeError("expected write_mutants(source_path, mutants, category)")
        root = Path.cwd()
        problem_dir = Path("data") / "mutants" / source_path.parent.name
        paths, _entries = _write_category(
            source_path, mutants, category, problem_dir, root
        )
        return paths

    if (
        isinstance(mutants, Path)
        and isinstance(category, Path)
        and project_root is not None
    ):
        entries: list[dict[str, object]] = []
        grouped_mutants: dict[str, list[Mutant]] = {}
        for mutant in source_path:
            grouped_mutants.setdefault(mutant.category, []).append(mutant)
        for mutant_category, category_mutants in grouped_mutants.items():
            _paths, category_entries = _write_category(
                mutants,
                category_mutants,
                mutant_category,
                category,
                project_root,
            )
            entries.extend(category_entries)
        if not grouped_mutants:
            category.mkdir(parents=True, exist_ok=True)
            (category / "meta.jsonl").touch(exist_ok=True)
        return entries

    raise TypeError(
        "expected write_mutants(source_path, mutants, category) or "
        "write_mutants(mutants, source_path, output_dir, project_root)"
    )
