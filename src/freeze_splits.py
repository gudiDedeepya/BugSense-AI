"""Create a reproducible, problem-level dataset split and check leakage."""

import argparse
import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from src.build_dataset import build_frame


SEED = 0
SPLITS = ("train", "val", "test")
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
CATEGORIES = (
    "off_by_one",
    "incorrect_operator",
    "array_indexing",
    "integer_overflow",
    "missing_reset",
    "wrong_variable",
)
MIN_CATEGORY_ROWS = 8
TFIDF_THRESHOLD = 0.90


def optimize_problem_splits(
    problem_categories: dict[str, dict[str, int]],
    seed: int = SEED,
    restarts: int = 256,
    iterations: int = 4000,
) -> dict[str, list[str]]:
    """Find a grouped split close to row targets with category and hand-built coverage."""
    if restarts < 1 or iterations < 1:
        raise ValueError("restarts and iterations must be positive")
    problem_ids = sorted(problem_categories)
    if not problem_ids:
        return {split: [] for split in SPLITS}

    unknown_categories = sorted(
        {
            category
            for counts in problem_categories.values()
            for category in counts
            if category not in CATEGORIES
        }
    )
    if unknown_categories:
        raise ValueError("unknown dataset categories: " + ", ".join(unknown_categories))

    category_vectors = [
        [int(problem_categories[problem].get(category, 0)) for category in CATEGORIES]
        for problem in problem_ids
    ]
    row_weights = [sum(vector) for vector in category_vectors]
    total_rows = sum(row_weights)
    targets = [fraction * total_rows for fraction in SPLIT_FRACTIONS]
    handbuilt_groups = [
        "hb_ovf" if problem.startswith("hb_ovf_") else
        "hb_rst" if problem.startswith("hb_rst_") else None
        for problem in problem_ids
    ]
    handbuilt_totals = {
        group: sum(value == group for value in handbuilt_groups)
        for group in ("hb_ovf", "hb_rst")
    }

    def score(
        row_counts: list[int],
        category_counts: list[list[int]],
        handbuilt_counts: dict[str, list[int]],
    ) -> float:
        scale = max(total_rows, 1)
        row_error = sum(
            ((row_counts[index] - targets[index]) / scale) ** 2
            for index in range(len(SPLITS))
        )
        category_deficit = sum(
            max(0, MIN_CATEGORY_ROWS - category_counts[split][category])
            for split in (1, 2)
            for category in range(len(CATEGORIES))
        )
        handbuilt_deficit = sum(
            max(0, 1 - handbuilt_counts[group][split])
            for group, group_total in handbuilt_totals.items()
            if group_total
            for split in range(len(SPLITS))
        )
        return row_error + 10.0 * category_deficit + 20.0 * handbuilt_deficit

    rng = random.Random(seed)
    best_assignment: list[int] | None = None
    best_score = math.inf

    for _restart in range(restarts):
        assignment = [-1] * len(problem_ids)
        row_counts = [0] * len(SPLITS)
        category_counts = [[0] * len(CATEGORIES) for _ in SPLITS]
        handbuilt_counts = {group: [0] * len(SPLITS) for group in handbuilt_totals}
        order = list(range(len(problem_ids)))
        rng.shuffle(order)
        order.sort(key=lambda index: row_weights[index], reverse=True)
        for problem_index in order:
            candidate_splits = list(range(len(SPLITS)))
            rng.shuffle(candidate_splits)
            best_split = candidate_splits[0]
            best_partial_score = math.inf
            for candidate in candidate_splits:
                row_counts[candidate] += row_weights[problem_index]
                for category, count in enumerate(category_vectors[problem_index]):
                    category_counts[candidate][category] += count
                group = handbuilt_groups[problem_index]
                if group is not None:
                    handbuilt_counts[group][candidate] += 1
                candidate_score = score(row_counts, category_counts, handbuilt_counts)
                if candidate_score < best_partial_score:
                    best_partial_score = candidate_score
                    best_split = candidate
                row_counts[candidate] -= row_weights[problem_index]
                for category, count in enumerate(category_vectors[problem_index]):
                    category_counts[candidate][category] -= count
                if group is not None:
                    handbuilt_counts[group][candidate] -= 1

            assignment[problem_index] = best_split
            row_counts[best_split] += row_weights[problem_index]
            for category, count in enumerate(category_vectors[problem_index]):
                category_counts[best_split][category] += count
            group = handbuilt_groups[problem_index]
            if group is not None:
                handbuilt_counts[group][best_split] += 1

        current_score = score(row_counts, category_counts, handbuilt_counts)
        for step in range(iterations):
            problem_index = rng.randrange(len(problem_ids))
            old_split = assignment[problem_index]
            changes = []
            if len(problem_ids) > 1 and rng.random() < 0.5:
                other_index = rng.randrange(len(problem_ids))
                if assignment[other_index] != old_split:
                    changes.append(
                        (problem_index, old_split, assignment[other_index])
                    )
                    changes.append(
                        (other_index, assignment[other_index], old_split)
                    )
            if not changes:
                new_split = rng.randrange(len(SPLITS) - 1)
                if new_split >= old_split:
                    new_split += 1
                changes.append((problem_index, old_split, new_split))

            for index, from_split, to_split in changes:
                row_counts[from_split] -= row_weights[index]
                row_counts[to_split] += row_weights[index]
                for category, count in enumerate(category_vectors[index]):
                    category_counts[from_split][category] -= count
                    category_counts[to_split][category] += count
                group = handbuilt_groups[index]
                if group is not None:
                    handbuilt_counts[group][from_split] -= 1
                    handbuilt_counts[group][to_split] += 1

            proposed_score = score(row_counts, category_counts, handbuilt_counts)
            progress = step / max(iterations - 1, 1)
            temperature = 40.0 * (0.01**progress) + 0.05
            accept = proposed_score <= current_score or rng.random() < math.exp(
                (current_score - proposed_score) / temperature
            )
            if accept:
                for index, _from_split, to_split in changes:
                    assignment[index] = to_split
                current_score = proposed_score
            else:
                for index, from_split, to_split in reversed(changes):
                    row_counts[to_split] -= row_weights[index]
                    row_counts[from_split] += row_weights[index]
                    for category, count in enumerate(category_vectors[index]):
                        category_counts[to_split][category] -= count
                        category_counts[from_split][category] += count
                    group = handbuilt_groups[index]
                    if group is not None:
                        handbuilt_counts[group][to_split] -= 1
                        handbuilt_counts[group][from_split] += 1

        if current_score < best_score:
            best_score = current_score
            best_assignment = assignment.copy()

    assert best_assignment is not None

    def assignment_score(assignment: list[int]) -> float:
        """Recompute an assignment score without mutating optimizer state."""
        row_counts = [0] * len(SPLITS)
        category_counts = [[0] * len(CATEGORIES) for _ in SPLITS]
        handbuilt_counts = {group: [0] * len(SPLITS) for group in handbuilt_totals}
        for index, split in enumerate(assignment):
            row_counts[split] += row_weights[index]
            for category, count in enumerate(category_vectors[index]):
                category_counts[split][category] += count
            group = handbuilt_groups[index]
            if group is not None:
                handbuilt_counts[group][split] += 1
        return score(row_counts, category_counts, handbuilt_counts)

    while True:
        current_score = assignment_score(best_assignment)
        improved_assignment: list[int] | None = None
        improved_score = current_score
        for index, old_split in enumerate(best_assignment):
            for new_split in range(len(SPLITS)):
                if new_split == old_split:
                    continue
                candidate = best_assignment.copy()
                candidate[index] = new_split
                candidate_score = assignment_score(candidate)
                if candidate_score < improved_score - 1e-12:
                    improved_assignment = candidate
                    improved_score = candidate_score
        for first in range(len(problem_ids)):
            for second in range(first + 1, len(problem_ids)):
                if best_assignment[first] == best_assignment[second]:
                    continue
                candidate = best_assignment.copy()
                candidate[first], candidate[second] = (
                    candidate[second],
                    candidate[first],
                )
                candidate_score = assignment_score(candidate)
                if candidate_score < improved_score - 1e-12:
                    improved_assignment = candidate
                    improved_score = candidate_score
        if improved_assignment is None:
            break
        best_assignment = improved_assignment

    result = {split: [] for split in SPLITS}
    for problem, split_index in zip(problem_ids, best_assignment):
        result[SPLITS[split_index]].append(problem)
    return result


def build_problem_category_counts(
    base_dir: Path,
) -> tuple[list[str], dict[str, dict[str, int]], Any]:
    """Load final dataset rows and count rows by problem and category."""
    problem_ids = sorted(
        path.parent.name
        for path in (base_dir / "data" / "mutants").glob("*/validated.jsonl")
    )
    frame, _counters = build_frame(base_dir)
    counts = {
        problem: {category: 0 for category in CATEGORIES}
        for problem in problem_ids
    }
    for row in frame.itertuples(index=False):
        problem = str(row.problem_id)
        category = str(row.category)
        if category not in CATEGORIES:
            raise ValueError(f"unknown dataset category {category!r} in {problem}")
        counts.setdefault(problem, {item: 0 for item in CATEGORIES})[category] += 1
    return problem_ids, counts, frame


def write_frozen_splits(
    path: Path,
    split_problems: dict[str, list[str]],
    force: bool = False,
) -> None:
    """Write the frozen split file, refusing to replace it unless forced."""
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists; pass --force to overwrite frozen splits"
        )
    payload = {"seed": SEED, **{split: sorted(split_problems[split]) for split in SPLITS}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _problem_id_candidates(problem_name: str) -> set[str]:
    """Return canonical IDs represented by a dataset problem folder name."""
    candidates = {problem_name}
    without_prefix = problem_name.removeprefix("cc_")
    candidates.add(without_prefix)
    match = re.match(r"^(p\d+)(?:[-_]|$)", without_prefix)
    if match:
        candidates.add(match.group(1))
    return candidates


def find_problem_id_overlaps(
    problem_ids: list[str],
    real_test_csv: Path,
) -> list[dict[str, str]]:
    """Find exact or canonical problem IDs shared with the real-test CSV."""
    with real_test_csv.open(encoding="utf-8-sig", newline="") as input_file:
        real_test_ids = {
            row["problem_id"].strip()
            for row in csv.DictReader(input_file)
            if row.get("problem_id", "").strip()
        }
    overlaps = []
    for problem in problem_ids:
        matching = sorted(_problem_id_candidates(problem) & real_test_ids)
        overlaps.extend(
            {"problem": problem, "problem_id": problem_id}
            for problem_id in matching
        )
    return overlaps


def find_tfidf_hits(
    base_dir: Path,
    real_test_csv: Path,
    threshold: float = TFIDF_THRESHOLD,
) -> list[dict[str, Any]]:
    """Find real-test code fields with char-TF-IDF cosine above the threshold."""
    test_entries: list[tuple[str, str, str]] = []
    with real_test_csv.open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file):
            problem_id = row.get("problem_id", "")
            for field in ("fail_code", "pass_code"):
                code = row.get(field, "")
                if code:
                    test_entries.append((problem_id, field, code))

    correct_paths = sorted((base_dir / "data" / "correct").glob("**/sol_*.cpp"))
    correct_entries = [
        (path, path.read_text(encoding="utf-8", errors="replace"))
        for path in correct_paths
    ]
    if not test_entries or not correct_entries:
        return []

    test_codes = [entry[2] for entry in test_entries]
    correct_codes = [entry[1] for entry in correct_entries]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    vectors = vectorizer.fit_transform(test_codes + correct_codes)
    similarities = (
        vectors[: len(test_codes)] @ vectors[len(test_codes) :].T
    ).tocoo()

    hits: list[dict[str, Any]] = []
    for test_index, solution_index, value in zip(
        similarities.row, similarities.col, similarities.data
    ):
        similarity = float(value)
        if similarity > threshold:
            test_problem, field, _code = test_entries[int(test_index)]
            solution_path = correct_entries[int(solution_index)][0]
            hits.append(
                {
                    "test_problem_id": test_problem,
                    "test_field": field,
                    "solution": solution_path.relative_to(base_dir).as_posix(),
                    "solution_problem": solution_path.parent.name,
                    "cosine": similarity,
                }
            )
    hits.sort(
        key=lambda hit: (
            hit["test_problem_id"],
            hit["test_field"],
            hit["solution"],
            hit["cosine"],
        )
    )
    return hits


def _print_split_tables(
    split_problems: dict[str, list[str]],
    problem_categories: dict[str, dict[str, int]],
) -> None:
    """Print split-by-category row totals and problem counts."""
    print("Split x category row counts:")
    print("Split | " + " | ".join(CATEGORIES) + " | Total rows | Problems")
    print("------|" + "|".join("-" * (len(category) + 2) for category in CATEGORIES) + "|------------|---------")
    for split in SPLITS:
        rows_by_category = [
            sum(problem_categories[problem][category] for problem in split_problems[split])
            for category in CATEGORIES
        ]
        total_rows = sum(rows_by_category)
        print(
            f"{split} | "
            + " | ".join(map(str, rows_by_category))
            + f" | {total_rows} | {len(split_problems[split])}"
        )


def main(argv: list[str] | None = None) -> int:
    """Generate frozen splits, report support, and check real-test leakage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite the frozen split file")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parents[1]
    output_path = base_dir / "data" / "splits_frozen.json"
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f"{output_path} already exists; pass --force to overwrite frozen splits"
        )

    problem_ids, problem_categories, _frame = build_problem_category_counts(base_dir)
    split_problems = optimize_problem_splits(problem_categories, seed=SEED)
    write_frozen_splits(output_path, split_problems, force=args.force)

    _print_split_tables(split_problems, problem_categories)
    print("\nProblems per split:")
    for split in SPLITS:
        print(f"{split}: {len(split_problems[split])}")

    print("\nCategory support targets (at least 8 rows each in val and test):")
    for category in CATEGORIES:
        val_count = sum(
            problem_categories[problem][category]
            for problem in split_problems["val"]
        )
        test_count = sum(
            problem_categories[problem][category]
            for problem in split_problems["test"]
        )
        if val_count < MIN_CATEGORY_ROWS or test_count < MIN_CATEGORY_ROWS:
            print(
                f"Not reached for {category}: best val={val_count}, "
                f"test={test_count}"
            )

    real_test_csv = base_dir / "data" / "real_test" / "real_test_v1.csv"
    overlaps = find_problem_id_overlaps(problem_ids, real_test_csv)
    print(f"\nProblem-ID leakage check: {'PASS' if not overlaps else 'FAIL'}")
    if overlaps:
        for hit in overlaps:
            print(f"  problem={hit['problem']} real_test_id={hit['problem_id']}")
    else:
        print("  no overlapping problem IDs")

    tfidf_hits = find_tfidf_hits(base_dir, real_test_csv)
    print(
        f"TF-IDF leakage check (cosine > {TFIDF_THRESHOLD:.2f}): "
        f"{'PASS' if not tfidf_hits else 'FAIL'}"
    )
    if tfidf_hits:
        for hit in tfidf_hits:
            print(
                f"  real_test={hit['test_problem_id']}:{hit['test_field']} "
                f"<-> {hit['solution']} cosine={hit['cosine']:.4f}"
            )
    else:
        print("  no code-similarity hits")

    print(f"\nWrote {output_path.relative_to(base_dir).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
