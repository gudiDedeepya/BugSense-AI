from src.external.build_bugnet_loc import (
    build_localization_rows,
    collect_localization_rows,
    localization_statistics,
    normalize_problem_id,
)


def _pair(problem_id: str, index: int = 0) -> dict[str, str]:
    """Create a small BugNet-shaped one-line change."""
    return {
        "problem_id": problem_id,
        "fail": (
            "#include <bits/stdc++.h>\n"
            "int main() {\n"
            f"  int value = {index};\n"
            "  return value;\n"
            "}\n"
        ),
        "pass": (
            "#include <bits/stdc++.h>\n"
            "int main() {\n"
            f"  int value = {index + 1};\n"
            "  return value;\n"
            "}\n"
        ),
    }


def test_filters_real_problem_ids_and_exact_real_codes() -> None:
    candidate = _pair("cc_p01234-title")
    same_code_different_problem = _pair("bugnet-2", index=7)
    rows = build_localization_rows(
        [candidate, same_code_different_problem, _pair("p99999")],
        [
            {
                "problem_id": "P01234",
                "fail_code": "real fail",
                "pass_code": "real pass",
            },
            {
                "problem_id": "unrelated",
                "fail_code": same_code_different_problem["fail"],
                "pass_code": "not matching",
            },
        ],
    )

    assert normalize_problem_id("cc_P01234-title") == "p01234"
    assert [row["problem_id"] for row in rows] == ["p99999"]


def test_normalized_diff_targets_and_problem_cap_are_deterministic() -> None:
    pairs = [
        _pair(problem_id, index)
        for problem_id in ("p1", "p2", "p3", "p4")
        for index in range(4)
    ]
    # Comment/include-only changes vanish during normalization and are dropped.
    pairs.append(
        {
            "problem_id": "comment-only",
            "fail": '#include <vector>\nint x = 1; // fail\n',
            "pass": '#include <iostream>\nint x = 1; // fixed comment\n',
        }
    )

    first = build_localization_rows(pairs, [], max_per_problem=2, seed=0)
    second = build_localization_rows(pairs, [], max_per_problem=2, seed=0)

    assert first == second
    assert len(first) == 8
    assert {row["n_targets"] for row in first} == {1}
    assert all(row["target_lines"] == "2" for row in first)
    assert all(
        sum(row["problem_id"] == problem_id for row in first) <= 2
        for problem_id in ("p1", "p2", "p3", "p4", "comment-only")
    )
    assert all("#include" not in row["fail_code"] for row in first)


def test_pairs_with_more_than_three_target_lines_are_rejected() -> None:
    fail = "\n".join(f"int v{i} = 0;" for i in range(5))
    passed = "\n".join(f"int v{i} = 1;" for i in range(5))
    rows = build_localization_rows(
        [{"problem_id": "many-lines", "fail": fail, "pass": passed}],
        [],
    )
    assert rows == []


def test_split_and_statistics_are_problem_based() -> None:
    rows = build_localization_rows(
        [_pair(f"p{index}") for index in range(10)],
        [],
    )
    stats = localization_statistics(rows)
    split_by_problem: dict[str, set[str]] = {}
    for row in rows:
        split_by_problem.setdefault(row["problem_id"], set()).add(row["split"])

    assert all(len(splits) == 1 for splits in split_by_problem.values())
    assert stats["pair_counts"]["train"] + stats["pair_counts"]["val"] == 10
    assert stats["problem_counts"]["train"] == 8
    assert stats["problem_counts"]["val"] == 2
    assert stats["target_counts"] == {1: 10}
    assert stats["average_lines_per_program"] > 0


def test_stream_collector_reports_each_rejection_rule() -> None:
    no_target = {
        "problem_id": "pNoTarget",
        "fail": "int value = 1; // buggy\n",
        "pass": "int value = 1; // fixed\n",
    }
    more_than_three = {
        "problem_id": "pLarge",
        "fail": "\n".join(f"int v{i} = 0;" for i in range(4)),
        "pass": "\n".join(f"int v{i} = 1;" for i in range(4)),
    }
    identical_code = _pair("pIdentical", index=30)
    pairs = [
        _pair("cc_p01234-title"),
        {
            "problem_id": "pIdentical",
            "fail": identical_code["fail"],
            "pass": "int changed = 0;",
        },
        no_target,
        more_than_three,
        *[_pair("pCapped", index=index) for index in range(6)],
    ]

    rows, stats = collect_localization_rows(
        pairs,
        [
            {
                "problem_id": "p01234",
                "fail_code": "real fail",
                "pass_code": "real pass",
            },
            {
                "problem_id": "unrelated",
                "fail_code": identical_code["fail"],
                "pass_code": "not matching",
            },
        ],
    )

    assert len(rows) == 5
    assert stats["rows_scanned"] == 10
    assert stats["problems_seen"] == 5
    assert stats["rejected"] == {
        "leakage": 1,
        "identical_code": 1,
        "no_targets": 1,
        "more_than_3_targets": 1,
        "cap_per_problem": 1,
    }
    assert all(fraction == 0.1 for fraction in stats["rejection_fractions"].values())


def test_stream_collector_honors_pair_and_scan_limits() -> None:
    rows, pair_stats = collect_localization_rows(
        (_pair(f"p{index}") for index in range(10)),
        [],
        max_pairs=2,
    )
    assert len(rows) == 2
    assert pair_stats["rows_scanned"] == 2

    _, scan_stats = collect_localization_rows(
        (_pair(f"p{index}") for index in range(10)),
        [],
        max_pairs=20,
        max_rows_scanned=3,
    )
    assert scan_stats["rows_scanned"] == 3
