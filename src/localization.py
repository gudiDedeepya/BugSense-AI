"""Line-level bug localization data preparation and heuristic baselines.

Validated mutant ``line`` metadata points to the 1-based changed line in the
mutant source. For a removed reset, it is the edit coordinate left blank by
the deletion; if normalization removes a target line, training skips it and
evaluation keeps the row as a miss.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.external.nearest import tokenize_cpp
from src.preprocess import normalize_code


DATASET_PATH = Path("data/dataset.csv")
REAL_TEST_PATH = Path("data/real_test/real_test_v1.csv")
OPERATOR_TOKENS = {
    "+", "-", "*", "/", "%", "++", "--", "=", "+=", "-=", "*=", "/=",
    "%=", "==", "!=", "<", ">", "<=", ">=", "&&", "||", "!", "&", "|",
    "^", "~", "<<", ">>", "<<=", ">>=", "&=", "|=", "^=", "->",
}


def map_targets_to_normalized(
    targets: Sequence[int],
    line_map: Sequence[int],
) -> tuple[list[int], int]:
    """Map original 1-based targets to normalized lines; count dropped targets."""
    reverse = {original: normalized for normalized, original in enumerate(line_map, 1)}
    mapped: list[int] = []
    dropped = 0
    for target in targets:
        normalized = reverse.get(int(target))
        if normalized is None:
            dropped += 1
        elif normalized not in mapped:
            mapped.append(normalized)
    return mapped, dropped


def extract_real_changed_lines(
    fail_code: str,
    pass_code: str,
) -> list[int]:
    """Find changed fail-code lines using the accepted code as the diff target.

    For a pure insertion in the fix, use the fail-code lines immediately before
    and after the insertion point, clamped to existing lines.
    """
    fail_lines = fail_code.splitlines()
    pass_lines = pass_code.splitlines()
    matcher = SequenceMatcher(None, fail_lines, pass_lines, autojunk=False)
    targets: set[int] = set()
    for tag, fail_start, fail_end, _pass_start, _pass_end in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            targets.update(range(fail_start + 1, fail_end + 1))
        elif tag == "insert" and fail_lines:
            insertion_index = fail_start
            preceding = insertion_index
            following = insertion_index + 1
            if preceding >= 1:
                targets.add(preceding)
            if following <= len(fail_lines):
                targets.add(following)
    return sorted(targets)


def normalize_real_pair(
    fail_code: str,
    pass_code: str,
) -> tuple[str, str, list[int]]:
    """Normalize both real sources and return fail-line mapping to original."""
    normalized_fail, fail_line_map = normalize_code(fail_code)
    normalized_pass, _pass_line_map = normalize_code(pass_code)
    return normalized_fail, normalized_pass, fail_line_map


def line_heuristic_scores(code: str) -> dict[str, list[float]]:
    """Score each normalized line with four simple localization heuristics."""
    lines = code.splitlines()
    bracket = [0.0] * len(lines)
    loop = [0.0] * len(lines)
    operators = [0.0] * len(lines)
    for index, line in enumerate(lines):
        if "[" in line or "]" in line:
            bracket[index] = 1.0
        if re.search(r"\b(?:for|while)\s*\(", line):
            loop[index] = 1.0
    for token, line_number in tokenize_cpp(code):
        if token in OPERATOR_TOKENS and 1 <= line_number <= len(lines):
            operators[line_number - 1] += 1.0
    return {
        "first_bracket": bracket,
        "loop_condition": loop,
        "operator_count": operators,
    }


def rank_line_scores(scores: Sequence[float]) -> list[int]:
    """Rank 1-based line numbers by descending score, breaking ties by order."""
    return [
        index + 1
        for index in sorted(range(len(scores)), key=lambda item: (-scores[item], item))
    ]


def random_line_rankings(
    line_counts: Sequence[int],
    seed: int = 0,
) -> list[list[int]]:
    """Generate deterministic random line rankings for each source."""
    rng = random.Random(seed)
    rankings = []
    for line_count in line_counts:
        lines = list(range(1, max(0, line_count) + 1))
        rng.shuffle(lines)
        rankings.append(lines)
    return rankings


def _hit(
    ranking: Sequence[int],
    targets: Sequence[int],
    k: int,
    tolerance: int,
) -> bool:
    """Return whether any of the top-k lines is within target tolerance."""
    if not targets:
        return False
    return any(
        abs(predicted - target) <= tolerance
        for predicted in ranking[:k]
        for target in targets
    )


def localization_metrics(
    targets: Sequence[Sequence[int]],
    rankings: Sequence[Sequence[int]],
    tolerances: Sequence[int] | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Calculate top-1/top-3 hit rates and percentile bootstrap intervals."""
    if len(targets) != len(rankings):
        raise ValueError("targets and rankings must have equal length")
    if tolerances is None:
        tolerances = [0] * len(targets)
    if len(tolerances) != len(targets):
        raise ValueError("tolerances must match targets length")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if not targets:
        return {
            "rows": 0,
            "top1": None,
            "top1_ci95": None,
            "top3": None,
            "top3_ci95": None,
        }

    hits = np.asarray(
        [
            [
                _hit(ranking, target, 1, tolerance),
                _hit(ranking, target, 3, tolerance),
            ]
            for target, ranking, tolerance in zip(targets, rankings, tolerances)
        ],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, 2), dtype=float)
    for index in range(resamples):
        selected = rng.integers(0, len(hits), size=len(hits))
        samples[index] = hits[selected].mean(axis=0)
    intervals = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        "rows": len(hits),
        "top1": float(hits[:, 0].mean()),
        "top1_ci95": [float(value) for value in intervals[:, 0]],
        "top3": float(hits[:, 1].mean()),
        "top3_ci95": [float(value) for value in intervals[:, 1]],
    }


def prepare_synthetic_rows(
    dataset_path: Path = DATASET_PATH,
) -> list[dict[str, Any]]:
    """Load synthetic examples, retaining raw targets and mapped targets."""
    frame = pd.read_csv(dataset_path, keep_default_na=False)
    required = {"id", "problem_id", "category", "line", "code", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing columns: " + ", ".join(sorted(missing)))
    rows = []
    for row in frame.to_dict(orient="records"):
        normalized, line_map = normalize_code(str(row["code"]))
        try:
            target = int(row["line"])
        except (TypeError, ValueError):
            target = -1
        mapped, dropped = map_targets_to_normalized([target], line_map)
        normalized_target = mapped[0] if mapped else None
        prediction_targets = (
            [target] if normalized_target is not None else []
        )
        tolerance = 1 if str(row["category"]) == "missing_reset" else 0
        rows.append(
            {
                "id": str(row["id"]),
                "problem_id": str(row["problem_id"]),
                "category": str(row["category"]),
                "split": str(row["split"]),
                "target_original": target,
                "target_normalized": normalized_target,
                "targets": prediction_targets,
                "dropped_targets": dropped,
                "tolerance": tolerance,
                "normalized_code": normalized,
                "line_map": line_map,
                "line_count": len(line_map),
            }
        )
    return rows


def prepare_real_rows_with_stats(
    real_test_path: Path = REAL_TEST_PATH,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare real rows by normalized diffs and summarize excluded targets."""
    frame = pd.read_csv(real_test_path, keep_default_na=False)
    required = {"fail_code", "pass_code", "problem_id", "n_changed_lines"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("real-test CSV is missing columns: " + ", ".join(sorted(missing)))
    rows = []
    excluded_zero_targets = 0
    target_counts: Counter[str] = Counter()
    for index, row in enumerate(frame.to_dict(orient="records")):
        fail_code = str(row["fail_code"])
        pass_code = str(row["pass_code"])
        normalized_fail, normalized_pass, line_map = normalize_real_pair(
            fail_code, pass_code
        )
        normalized_targets = extract_real_changed_lines(
            normalized_fail, normalized_pass
        )
        if not normalized_targets:
            excluded_zero_targets += 1
            continue
        # Predictions and output records use original fail-code line numbers.
        mapped_original = [
            line_map[line - 1]
            for line in normalized_targets
            if 1 <= line <= len(line_map)
        ]
        if not mapped_original:
            excluded_zero_targets += 1
            continue
        count = len(normalized_targets)
        if count <= 3:
            bucket = str(count)
        elif count <= 5:
            bucket = "4-5"
        else:
            bucket = "6+"
        target_counts[bucket] += 1
        rows.append(
            {
                "id": f"real_{index:04d}",
                "problem_id": str(row["problem_id"]),
                "category": str(row.get("label", "")),
                "split": "real",
                "code": fail_code,
                "targets": mapped_original,
                "raw_targets": mapped_original,
                "normalized_targets": normalized_targets,
                "dropped_targets": 0,
                "tolerance": 0,
                "normalized_code": normalized_fail,
                "line_map": line_map,
                "line_count": len(line_map),
                "n_changed_lines": int(row.get("n_changed_lines") or 0),
            }
        )
    distribution = {
        bucket: target_counts.get(bucket, 0)
        for bucket in ("1", "2", "3", "4-5", "6+")
    }
    return rows, {
        "total_rows": len(frame),
        "included_rows": len(rows),
        "excluded_zero_targets": excluded_zero_targets,
        "target_count_distribution": distribution,
    }


def prepare_real_rows(real_test_path: Path = REAL_TEST_PATH) -> list[dict[str, Any]]:
    """Prepare only real examples with at least one normalized changed line."""
    rows, _stats = prepare_real_rows_with_stats(real_test_path)
    return rows


def real_target_subset_indices(real_rows: Sequence[dict[str, Any]]) -> list[int]:
    """Return real-row indices with 1-3 targets from the normalized source diff."""
    return [
        index
        for index, row in enumerate(real_rows)
        if 1 <= len(row["normalized_targets"]) <= 3
    ]


def heuristic_rankings(rows: Sequence[dict[str, Any]]) -> dict[str, list[list[int]]]:
    """Run all four no-training baselines and map predictions to original lines."""
    random_normalized = random_line_rankings(
        [int(row["line_count"]) for row in rows], seed=0
    )
    result: dict[str, list[list[int]]] = {
        "random_line": [
            [
                row["line_map"][line - 1]
                for line in ranking
                if 1 <= line <= len(row["line_map"])
            ]
            for row, ranking in zip(rows, random_normalized)
        ]
    }
    for baseline in ("first_bracket", "loop_condition", "operator_count"):
        rankings = []
        for row in rows:
            scores = line_heuristic_scores(str(row["normalized_code"]))[baseline]
            normalized_ranking = rank_line_scores(scores)
            original_map = row["line_map"]
            rankings.append(
                [
                    original_map[line - 1]
                    for line in normalized_ranking
                    if 1 <= line <= len(original_map)
                ]
            )
        result[baseline] = rankings
    return result


def evaluate_baselines(
    synthetic_rows: Sequence[dict[str, Any]],
    real_rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate the four heuristic baselines on synthetic and real rows."""
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset_name, rows in (
        ("synthetic_test", [row for row in synthetic_rows if row["split"] == "test"]),
        (
            "real_1_to_3_targets",
            [real_rows[index] for index in real_target_subset_indices(real_rows)],
        ),
        (
            "real_all_with_targets",
            [row for row in real_rows if len(row["targets"]) >= 1],
        ),
    ):
        output[dataset_name] = {}
        rankings_by_baseline = heuristic_rankings(rows)
        targets = [row["targets"] for row in rows]
        tolerances = [int(row["tolerance"]) for row in rows]
        for baseline, rankings in rankings_by_baseline.items():
            output[dataset_name][baseline] = localization_metrics(
                targets,
                rankings,
                tolerances=tolerances,
            )
        if dataset_name == "synthetic_test":
            expected_random = (
                float(np.mean([1 / max(1, int(row["line_count"])) for row in rows]))
                if rows
                else 0.0
            )
            output[dataset_name]["random_line"]["expected_top1"] = expected_random
    return output


def verify_line_metadata(
    dataset_path: Path = DATASET_PATH,
    sample_size: int = 30,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare sampled metadata lines to changed source ranges from parent diffs."""
    project_root = dataset_path.resolve().parents[1]
    frame = pd.read_csv(dataset_path, keep_default_na=False)
    if len(frame) < sample_size:
        sample = frame
    else:
        sample = frame.sample(n=sample_size, random_state=seed)
    checked = 0
    agreements = 0
    missing_reset = 0
    evidence: list[dict[str, Any]] = []
    for row in sample.to_dict(orient="records"):
        problem_dir = project_root / "data" / "mutants" / str(row["problem_id"])
        metadata_path = problem_dir / "validated.jsonl"
        parent_path = Path(str(row["parent"]))
        if not parent_path.is_absolute():
            parent_path = project_root / parent_path
        if not metadata_path.is_file() or not parent_path.is_file():
            continue
        matching = None
        source_text = str(row["code"])
        for text in metadata_path.read_text(encoding="utf-8").splitlines():
            if not text.strip():
                continue
            record = json.loads(text)
            if (
                record.get("category") != row["category"]
                or int(record.get("line", -1)) != int(row["line"])
            ):
                continue
            mutant_path = Path(str(record["file"]))
            if not mutant_path.is_absolute():
                mutant_path = project_root / mutant_path
            if mutant_path.is_file() and mutant_path.read_text(
                encoding="utf-8"
            ) == source_text:
                matching = record
                break
        if matching is None:
            continue
        original_lines = parent_path.read_text(encoding="utf-8").splitlines()
        mutant_lines = source_text.splitlines()
        target = int(row["line"])
        changed_target = False
        opcodes = SequenceMatcher(
            None, original_lines, mutant_lines, autojunk=False
        ).get_opcodes()
        for tag, _parent_start, _parent_end, mutant_start, mutant_end in opcodes:
            if tag == "equal":
                continue
            if mutant_start < target <= mutant_end:
                changed_target = True
                break
            if tag == "delete" and target in {
                max(1, mutant_start),
                max(1, mutant_start + 1),
            }:
                changed_target = True
                break
        checked += 1
        agreements += int(changed_target)
        is_missing_reset = row["category"] == "missing_reset"
        missing_reset += int(is_missing_reset)
        evidence.append(
            {
                "id": row["id"],
                "category": row["category"],
                "line": target,
                "changed_range_match": changed_target,
                "missing_reset": is_missing_reset,
            }
        )
    return {
        "sample_size": sample_size,
        "checked": checked,
        "agreements": agreements,
        "missing_reset_rows": missing_reset,
        "evidence": evidence,
    }


def print_baseline_table(
    results: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Print compact top-1/top-3 baseline results and bootstrap intervals."""
    print("| Dataset | Baseline | Rows | Top-1 (95% CI) | Top-3 (95% CI) |")
    print("|---|---|---:|---:|---:|")
    for dataset_name, baselines in results.items():
        for baseline, metrics in baselines.items():
            if metrics["top1"] is None:
                top1 = top3 = "n/a"
            else:
                top1 = (
                    f"{metrics['top1']:.3f} "
                    f"[{metrics['top1_ci95'][0]:.3f}, "
                    f"{metrics['top1_ci95'][1]:.3f}]"
                )
                top3 = (
                    f"{metrics['top3']:.3f} "
                    f"[{metrics['top3_ci95'][0]:.3f}, "
                    f"{metrics['top3_ci95'][1]:.3f}]"
                )
            print(
                f"| {dataset_name} | {baseline} | {metrics['rows']} | "
                f"{top1} | {top3} |"
            )


def main() -> int:
    """Verify line labels and print no-training baseline results."""
    verification = verify_line_metadata()
    print(
        "Synthetic line-label check: "
        f"{verification['agreements']}/{verification['checked']} matched "
        "changed mutant line ranges; sampled missing_reset rows="
        f"{verification['missing_reset_rows']}."
    )
    synthetic = prepare_synthetic_rows()
    real, real_stats = prepare_real_rows_with_stats()
    dropped_synthetic = sum(
        row["dropped_targets"]
        for row in synthetic
        if row["split"] == "test"
    )
    print(
        f"Targets removed by normalization: synthetic test={dropped_synthetic}, "
        f"real={real_stats['excluded_zero_targets']} rows excluded for zero "
        "normalized targets."
    )
    print(
        "Real normalized target-count distribution: "
        + ", ".join(
            f"{bucket}={count}"
            for bucket, count in real_stats["target_count_distribution"].items()
        )
    )
    results = evaluate_baselines(synthetic, real)
    print_baseline_table(results)
    random_baseline = results["synthetic_test"]["random_line"]
    print(
        "Synthetic random-line expected top-1 (mean 1/num_lines): "
        f"{random_baseline['expected_top1']:.4f}; seeded top-1="
        f"{random_baseline['top1']:.4f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
