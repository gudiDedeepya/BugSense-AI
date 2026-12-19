"""Tests for line-target preparation, heuristics, and localization metrics."""

from src.localization import (
    extract_real_changed_lines,
    evaluate_baselines,
    localization_metrics,
    map_targets_to_normalized,
    normalize_real_pair,
    real_target_subset_indices,
)
from tools.localization_diagnostic import classify_line_type
from src.preprocess import normalize_code
from src.train_localizer import map_offsets_to_lines


def test_target_lines_map_through_normalization() -> None:
    code = (
        "#include <bits/stdc++.h>\n"
        "\n"
        "int main() {\n"
        "  int changed = 1; // note\n"
        "}\n"
    )
    normalized, line_map = normalize_code(code)

    mapped, dropped = map_targets_to_normalized([4], line_map)

    assert normalized.splitlines()[mapped[0] - 1] == "int changed = 1;"
    assert mapped == [2]
    assert dropped == 0
    assert map_targets_to_normalized([2], line_map) == ([], 1)


def test_deleted_statement_accepts_plus_minus_one_localization() -> None:
    metrics = localization_metrics(
        targets=[[8]],
        rankings=[[7, 12, 4]],
        tolerances=[1],
        resamples=100,
        seed=0,
    )

    assert metrics["top1"] == 1.0
    assert metrics["top3"] == 1.0
    assert metrics["top1_ci95"] == [1.0, 1.0]


def test_real_changed_line_extraction_for_replacement_and_fix_insertion() -> None:
    fail = "int a = 1;\nint b = 9;\nreturn a + b;\n"
    accepted = "int a = 1;\nint b = 2;\nreturn a + b;\n"
    assert extract_real_changed_lines(fail, accepted) == [2]

    buggy = "before();\nafter();\n"
    fixed = "before();\ninserted_fix();\nafter();\n"
    assert extract_real_changed_lines(buggy, fixed) == [1, 2]


def test_normalized_real_diff_ignores_comment_and_blank_line_only_changes() -> None:
    fail = (
        "#include <iostream>\n"
        "int main() {\n"
        "  // old explanation\n"
        "\n"
        "  return 0;\n"
        "}\n"
    )
    accepted = (
        "#include <vector>\n"
        "int main() {\n"
        "  // revised explanation\n"
        "  \n"
        "  return 0;\n"
        "}\n"
    )

    normalized_fail, normalized_pass, _line_map = normalize_real_pair(
        fail, accepted
    )

    assert normalized_fail == normalized_pass
    assert extract_real_changed_lines(normalized_fail, normalized_pass) == []


def test_trainer_and_baselines_share_normalized_real_target_subset() -> None:
    rows = [
        {
            "id": "a", "normalized_targets": [2], "n_changed_lines": 12,
            "split": "real", "line_count": 3, "line_map": [1, 2, 3],
            "normalized_code": "int a = 0;\na++;\nreturn a;\n",
            "targets": [2], "tolerance": 0,
        },
        {
            "id": "b", "normalized_targets": [1, 3, 5], "n_changed_lines": 0,
            "split": "real", "line_count": 5, "line_map": [1, 2, 3, 4, 5],
            "normalized_code": "int a = 0;\na++;\na++;\na++;\nreturn a;\n",
            "targets": [1, 3, 5], "tolerance": 0,
        },
        {
            "id": "c", "normalized_targets": [1, 2, 3, 4], "n_changed_lines": 1,
            "split": "real", "line_count": 4, "line_map": [1, 2, 3, 4],
            "normalized_code": "int a = 0;\na++;\na++;\nreturn a;\n",
            "targets": [1, 2, 3, 4], "tolerance": 0,
        },
        {
            "id": "d", "normalized_targets": [], "n_changed_lines": 2,
            "split": "real", "line_count": 1, "line_map": [1],
            "normalized_code": "return 0;\n", "targets": [], "tolerance": 0,
        },
    ]

    selected_indices = real_target_subset_indices(rows)
    baseline_metrics = evaluate_baselines([], rows)["real_1_to_3_targets"]

    assert selected_indices == [0, 1]
    assert baseline_metrics["random_line"]["rows"] == len(selected_indices)


def test_localization_line_type_classifier() -> None:
    assert classify_line_type("int values[capacity];") == "array declaration"
    assert classify_line_type("unionfind groups[200001];") == "array declaration"
    assert classify_line_type("long long n, values[1000];") == "array declaration"
    assert classify_line_type("for (int i = 0; i < n; ++i) values[i]++;") == "loop header"
    assert classify_line_type("return values[index];") == "subscript expression"
    assert classify_line_type("#define LIMIT 100") == "#define or constant"
    assert classify_line_type("const int limit = 10;") == "#define or constant"
    assert classify_line_type("for (int i = 0; i < n; ++i)") == "loop header"
    assert classify_line_type("total += values[index];") == "subscript expression"
    assert classify_line_type("return total;") == "other"


def test_top_k_and_bootstrap_metrics_on_toy_rankings() -> None:
    result = localization_metrics(
        targets=[[2], [5], []],
        rankings=[[2, 1, 3], [1, 5, 3], [1, 2, 3]],
        resamples=200,
        seed=0,
    )

    assert result["rows"] == 3
    assert result["top1"] == 1 / 3
    assert result["top3"] == 2 / 3
    assert len(result["top1_ci95"]) == 2
    assert result["top1_ci95"][0] <= result["top1"] <= result["top1_ci95"][1]


def test_token_offsets_map_to_source_lines() -> None:
    code = "first();\nsecond();\n"
    offsets = [(0, 0), (0, 5), (5, 8), (9, 15), (15, 18)]

    assert map_offsets_to_lines(code, offsets) == [-1, 0, 0, 1, 1]
