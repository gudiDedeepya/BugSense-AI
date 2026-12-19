"""Tests for C++ preprocessing and line mapping."""

from pathlib import Path
import subprocess

from src.preprocess import normalize_code


def test_normalized_code_compiles_for_twenty_correct_solutions(
    tmp_path: Path,
) -> None:
    """Compile normalized examples with standard declarations force-included."""
    project_root = Path(__file__).resolve().parents[1]
    solutions = sorted((project_root / "data" / "correct").glob("**/sol_*.cpp"))
    assert len(solutions) >= 20

    for index, source_path in enumerate(solutions[:20]):
        normalized, _line_map = normalize_code(
            source_path.read_text(encoding="utf-8")
        )
        normalized_path = tmp_path / f"normalized_{index}.cpp"
        normalized_path.write_text(normalized, encoding="utf-8")
        result = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fsyntax-only",
                "-include",
                "bits/stdc++.h",
                str(normalized_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"normalized {source_path} failed to compile:\n{result.stderr}"
        )


def test_string_literal_comment_markers_and_spacing_are_preserved() -> None:
    source = (
        '#include <string>\n'
        'const char* text = "left  // still text /* still text */"; // remove\n'
    )

    normalized, line_map = normalize_code(source)

    assert normalized == 'const char* text = "left  // still text /* still text */";\n'
    assert line_map == [2]


def test_line_map_tracks_kept_lines_after_comment_include_and_blank_removal() -> None:
    source = (
        "#include <bits/stdc++.h>\n"
        "\n"
        "// comment-only line\n"
        "int main() { // trailing comment\n"
        '    const char* text = "keep  // exactly"; /* block\n'
        "       comment continuation */\n"
        "    return 0;\n"
        "}\n"
    )

    normalized, line_map = normalize_code(source)

    assert normalized == (
        "int main() {\n"
        'const char* text = "keep  // exactly";\n'
        "return 0;\n"
        "}\n"
    )
    assert line_map == [4, 5, 7, 8]


def test_normalization_is_idempotent() -> None:
    source = (
        "#include <iostream>\n"
        "int main() {\n"
        '  std::cout   << "two  spaces"; // comment\n'
        "}\n"
    )
    normalized, _line_map = normalize_code(source)

    normalized_again, line_map_again = normalize_code(normalized)

    assert normalized_again == normalized
    assert line_map_again == list(range(1, len(normalized.splitlines()) + 1))
