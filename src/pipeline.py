"""Rebuild validated mutants and the training dataset for selected problems."""

import argparse
import importlib
import os
import random
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from pkgutil import iter_modules
from typing import Any, Callable, Sequence

from src.build_dataset import assign_splits, build_frame, write_outputs
from src.mutators.base import Mutant, write_mutants
from src.runner import (
    CHECKED_FLAGS,
    compile_cpp,
    probe_bounds_checking,
    retry_temporary_directory,
    run_exe,
)
from src.stress import load_generator
from src.validate import validate_problem


@dataclass
class ProblemResult:
    """Summary counters and errors collected while processing one problem."""

    problem: str
    solutions_used: int = 0
    excluded_solutions: list[str] = field(default_factory=list)
    mutants_generated: int = 0
    validated: int = 0
    survived: int = 0
    compile_errors: int = 0
    infra_errors: int = 0
    runtime_errors: int = 0
    timeouts: int = 0
    category_counts: Counter[str] = field(default_factory=Counter)
    compile_seconds: float = 0.0
    compile_calls: int = 0
    run_seconds: float = 0.0
    program_launches: int = 0
    input_generation_seconds: float = 0.0
    stability_seconds: float = 0.0
    stability_compiles: int = 0
    stability_launches: int = 0
    launches_saved: int = 0
    error: str | None = None


def _record_timing(
    timings: dict[str, float | int] | None,
    seconds_key: str,
    started: float,
    count_key: str | None = None,
) -> None:
    """Accumulate one measured operation and optionally count the call."""
    if timings is None:
        return
    timings[seconds_key] = (
        float(timings.get(seconds_key, 0.0)) + time.perf_counter() - started
    )
    if count_key is not None:
        timings[count_key] = int(timings.get(count_key, 0)) + 1


def _run_timed(
    executable: Path,
    input_text: str,
    timeout: float,
    timings: dict[str, float | int] | None,
) -> tuple[str, str]:
    """Run one executable and optionally accumulate duration and launch count."""
    if timings is None:
        return run_exe(executable, input_text, timeout=timeout)
    started = time.perf_counter()
    try:
        return run_exe(executable, input_text, timeout=timeout)
    finally:
        _record_timing(timings, "run_seconds", started, "program_launches")


def _ordered_solutions(problem_dir: Path) -> list[Path]:
    """List solution files with sol_01 first when it exists."""
    solutions = sorted(problem_dir.glob("sol_*.cpp"))
    baseline = problem_dir / "sol_01.cpp"
    if baseline in solutions:
        solutions.remove(baseline)
        solutions.insert(0, baseline)
    return solutions


def check_reference(
    problem: str,
    base_dir: Path,
    generate: Callable[[], str],
    trials: int = 50,
    timeout: float | None = None,
    keep_disagreeing: bool = False,
    timings: dict[str, float | int] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Self-check solutions and return accepted and excluded source paths."""
    if timeout is None:
        # MinGW's debug-mode diagnostic can exceed the normal 2-second limit.
        timeout = 5.0 if os.name == "nt" else 2.0
    problem_dir = base_dir / "data" / "correct" / problem
    solutions = _ordered_solutions(problem_dir)
    if not solutions:
        print(f"Warning: {problem}: no sol_*.cpp files found.")
        return [], []

    if timings is None:
        inputs = [generate() for _ in range(trials)]
    else:
        inputs = []
        for _ in range(trials):
            started = time.perf_counter()
            try:
                inputs.append(generate())
            finally:
                _record_timing(timings, "input_generation_seconds", started)

    temporary_root = base_dir / "tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    usable: list[Path] = []
    excluded = []
    captured_outputs: dict[Path, list[str]] = {}

    with retry_temporary_directory(
        prefix=f"pipeline_{problem}_", directory=temporary_root
    ) as temporary_directory:
        executable_dir = Path(temporary_directory)
        for solution in solutions:
            executable = executable_dir / f"{solution.stem}.exe"
            if timings is None:
                compiled, message = compile_cpp(
                    solution, executable, CHECKED_FLAGS
                )
            else:
                started = time.perf_counter()
                try:
                    compiled, message = compile_cpp(
                        solution, executable, CHECKED_FLAGS
                    )
                finally:
                    _record_timing(
                        timings, "compile_seconds", started, "compile_calls"
                    )
            if not compiled:
                print(
                    f"Skipping {solution}: reference compile failed:\n{message}"
                )
                excluded.append(solution)
                continue

            outputs: list[str] = []
            failure: str | None = None
            for trial, input_text in enumerate(inputs):
                first_status, first_output = _run_timed(
                    executable, input_text, timeout, timings
                )
                second_status, second_output = _run_timed(
                    executable, input_text, timeout, timings
                )
                if first_status != "ok" or second_status != "ok":
                    if "runtime_error" in {first_status, second_status}:
                        failure = (
                            "reference aborts under bounds checking "
                            f"(status {first_status}/{second_status}) "
                            f"on self-check trial {trial}"
                        )
                    else:
                        failure = (
                            f"execution status {first_status}/{second_status} "
                            f"on self-check trial {trial}"
                        )
                    break
                if first_output.split() != second_output.split():
                    failure = f"non-deterministic output on self-check trial {trial}"
                    break
                outputs.append(first_output)

            if failure is not None:
                print(f"Skipping {solution}: {failure}.")
                excluded.append(solution)
                continue
            usable.append(solution)
            captured_outputs[solution] = outputs

    if keep_disagreeing:
        _warn_against_baseline(
            problem, problem_dir, usable, captured_outputs, inputs
        )
        return usable, excluded

    if len(usable) == 2:
        first, second = usable
        disagreement = _first_difference(
            captured_outputs[first], captured_outputs[second]
        )
        if disagreement is not None:
            trial, first_output, second_output = disagreement
            print(
                f"problem {problem}: solutions disagree and cannot be "
                "arbitrated; fix or remove one"
            )
            _print_difference(
                inputs[trial],
                first.name,
                first_output,
                second.name,
                second_output,
            )
            return [], excluded + [first, second]

    if len(usable) >= 3:
        majority_outputs: list[str] = []
        no_majority_trial: int | None = None
        for trial in range(trials):
            output_counts = Counter(
                tuple(captured_outputs[solution][trial].split())
                for solution in usable
            )
            majority, count = output_counts.most_common(1)[0]
            if count <= len(usable) // 2:
                no_majority_trial = trial
                break
            majority_outputs.append(" ".join(majority))

        if no_majority_trial is not None:
            outputs = [
                (solution, captured_outputs[solution][no_majority_trial])
                for solution in usable
            ]
            print(
                f"WARNING: problem {problem}: no majority output on input "
                f"{no_majority_trial}; excluding all self-checked solutions."
            )
            print(
                f"  input={_truncate(inputs[no_majority_trial])!r}; "
                + "; ".join(
                    f"{solution.name}={_truncate(output)!r}"
                    for solution, output in outputs
                )
            )
            return [], excluded + usable

        accepted: list[Path] = []
        for solution in usable:
            disagreement = _first_difference(
                captured_outputs[solution], majority_outputs
            )
            if disagreement is None:
                accepted.append(solution)
                continue
            trial, output, majority_output = disagreement
            print(
                f"WARNING: problem {problem}: excluding {solution.name}; "
                f"first disagreement with majority on input {trial}."
            )
            _print_difference(
                inputs[trial],
                solution.name,
                output,
                "majority",
                majority_output,
            )
            excluded.append(solution)
        return accepted, excluded

    return usable, excluded


def _first_difference(
    left_outputs: Sequence[str], right_outputs: Sequence[str]
) -> tuple[int, str, str] | None:
    """Return the first output pair that differs after whitespace splitting."""
    for trial, (left, right) in enumerate(zip(left_outputs, right_outputs)):
        if left.split() != right.split():
            return trial, left, right
    return None


def _truncate(value: str) -> str:
    """Limit displayed self-check data to 200 characters."""
    return value[:200]


def _print_difference(
    input_text: str,
    left_name: str,
    left_output: str,
    right_name: str,
    right_output: str,
) -> None:
    """Print a differing input and its two outputs, with bounded text lengths."""
    print(
        f"  input={_truncate(input_text)!r}; "
        f"{left_name}={_truncate(left_output)!r}; "
        f"{right_name}={_truncate(right_output)!r}"
    )


def _warn_against_baseline(
    problem: str,
    problem_dir: Path,
    usable: Sequence[Path],
    captured_outputs: dict[Path, list[str]],
    inputs: Sequence[str],
) -> None:
    """Preserve warning-only comparison against sol_01 for the override flag."""
    baseline = problem_dir / "sol_01.cpp"
    if len(usable) <= 1:
        return
    if baseline not in captured_outputs:
        print(
            f"Warning: {problem}: cannot compare solutions; "
            "sol_01.cpp is unavailable or failed self-check."
        )
        return
    for solution in usable:
        if solution == baseline:
            continue
        disagreement = _first_difference(
            captured_outputs[baseline], captured_outputs[solution]
        )
        if disagreement is not None:
            trial, baseline_output, output = disagreement
            print(
                f"WARNING: {problem}: {solution.name} disagrees with "
                f"sol_01.cpp on self-check input {trial}; kept by "
                "--keep-disagreeing."
            )
            _print_difference(
                inputs[trial],
                "sol_01.cpp",
                baseline_output,
                solution.name,
                output,
            )


def _discover_mutators() -> list[tuple[str, Any, str]]:
    """Import mutator modules discovered in the project's mutators package."""
    package_dir = Path(__file__).resolve().parent / "mutators"
    discovered: list[tuple[str, Any, str]] = []
    for module_info in sorted(iter_modules([str(package_dir)]), key=lambda item: item.name):
        name = module_info.name
        if name in {"base", "decoys", "__init__"} or name.startswith("_"):
            continue
        module = importlib.import_module(f"src.mutators.{name}")
        generate_mutants = getattr(module, "generate_mutants", None)
        if not callable(generate_mutants):
            print(f"Warning: skipping mutator {name}: no generate_mutants(source).")
            continue
        category = getattr(module, "CATEGORY", name)
        discovered.append((name, module, str(category)))
    return discovered


def _select_mutants_for_solution(
    problem: str,
    solution: Path,
    source: str,
    mutators: Sequence[tuple[str, Any, str]],
    max_per_file: int,
) -> tuple[list[Mutant], list[tuple[str, int, int]]]:
    """Generate full candidate lists, then select a seeded balanced subset."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")
    candidate_lists = [
        (category, list(module.generate_mutants(source)))
        for _module_name, module, category in mutators
    ]
    return _select_mutants_from_candidates(
        problem, solution, candidate_lists, max_per_file
    )


def _select_mutants_from_candidates(
    problem: str,
    solution: Path,
    candidate_lists: Sequence[tuple[str, Sequence[Mutant]]],
    max_per_file: int,
) -> tuple[list[Mutant], list[tuple[str, int, int]]]:
    """Select a deterministic balanced subset from precomputed candidates."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")

    shuffled_lists: list[tuple[str, list[Mutant]]] = []
    for category, candidates in candidate_lists:
        shuffled = list(candidates)
        random.Random(
            f"{problem}:{solution.name}:{category}"
        ).shuffle(shuffled)
        shuffled_lists.append((category, shuffled))

    selected_by_mutator: list[list[Mutant]] = [
        [] for _category, _candidates in shuffled_lists
    ]
    selected_count = 0
    round_index = 0
    while selected_count < max_per_file:
        selected_this_round = False
        for index, (_category, candidates) in enumerate(shuffled_lists):
            if round_index >= len(candidates) or selected_count >= max_per_file:
                continue
            selected_by_mutator[index].append(candidates[round_index])
            selected_count += 1
            selected_this_round = True
        if not selected_this_round:
            break
        round_index += 1

    selected: list[Mutant] = []
    summary: list[tuple[str, int, int]] = []
    for (category, candidates), chosen in zip(
        shuffled_lists, selected_by_mutator
    ):
        chosen.sort(key=lambda mutant: mutant.line)
        summary.append((category, len(candidates), len(chosen)))
        selected.extend(
            Mutant(
                source=mutant.source,
                category=category,
                operator=mutant.operator,
                line=mutant.line,
                original_snippet=mutant.original_snippet,
                mutated_snippet=mutant.mutated_snippet,
            )
            for mutant in chosen
        )
    return selected, summary


def _choose_solution_indices(
    candidate_counts: Sequence[dict[str, int]],
    max_solutions: int = 3,
) -> list[int]:
    """Choose high-yield solutions while covering reset and overflow classes."""
    if max_solutions < 0:
        raise ValueError("max_solutions must be non-negative")
    limit = min(max_solutions, len(candidate_counts))
    if limit == 0:
        return []

    required_categories = {
        category
        for category in ("missing_reset", "integer_overflow")
        if any(counts.get(category, 0) > 0 for counts in candidate_counts)
    }
    chosen: list[int] = []
    uncovered = set(required_categories)
    while uncovered and len(chosen) < limit:
        available = [
            index for index in range(len(candidate_counts)) if index not in chosen
        ]
        if not available:
            break
        best_index = max(
            available,
            key=lambda index: (
                sum(
                    candidate_counts[index].get(category, 0) > 0
                    for category in uncovered
                ),
                sum(candidate_counts[index].values()),
                -index,
            ),
        )
        newly_covered = {
            category
            for category in uncovered
            if candidate_counts[best_index].get(category, 0) > 0
        }
        if not newly_covered:
            break
        chosen.append(best_index)
        uncovered.difference_update(newly_covered)

    remaining = [
        index for index in range(len(candidate_counts)) if index not in chosen
    ]
    remaining.sort(
        key=lambda index: (
            -sum(candidate_counts[index].values()),
            index,
        )
    )
    chosen.extend(remaining[: limit - len(chosen)])
    return sorted(chosen)


def generate_for_problem(
    problem: str,
    solutions: Sequence[Path],
    base_dir: Path,
    max_per_file: int = 40,
) -> tuple[int, Counter[str], list[Path]]:
    """Regenerate one problem's mutants with every discovered mutator."""
    if max_per_file < 0:
        raise ValueError("max_per_file must be non-negative")
    output_dir = base_dir / "data" / "mutants" / problem
    expected_parent = (base_dir / "data" / "mutants").resolve()
    resolved_output = output_dir.resolve()
    if resolved_output.parent != expected_parent:
        raise ValueError(f"unsafe mutant output directory: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "meta.jsonl"
    metadata_path.touch()

    mutators = _discover_mutators()
    prepared_solutions: list[
        tuple[Path, str, list[tuple[str, list[Mutant]]]]
    ] = []
    for solution in solutions:
        source = solution.read_text(encoding="utf-8")
        candidates = [
            (category, list(module.generate_mutants(source)))
            for _module_name, module, category in mutators
        ]
        prepared_solutions.append((solution, source, candidates))

    selected_indices = _choose_solution_indices(
        [
            {
                category: len(candidates)
                for category, candidates in candidate_lists
            }
            for _solution, _source, candidate_lists in prepared_solutions
        ]
    )
    selected_solutions = [
        prepared_solutions[index][0] for index in selected_indices
    ]
    if len(solutions) > len(selected_solutions):
        print(
            f"{problem}: selected {len(selected_solutions)} of "
            f"{len(solutions)} correct solutions for mutation generation"
        )

    generated_count = 0
    category_counts: Counter[str] = Counter()
    for index in selected_indices:
        solution, _source, candidate_lists = prepared_solutions[index]
        generated_for_file, selection_summary = _select_mutants_from_candidates(
            problem,
            solution,
            candidate_lists,
            max_per_file,
        )
        for category, candidate_count, selected_count in selection_summary:
            print(
                f"{problem}/{solution.name} {category}: "
                f"{candidate_count} candidates, {selected_count} selected"
            )
        entries = write_mutants(
            generated_for_file,
            solution,
            output_dir,
            base_dir,
        )
        generated_count += len(entries)
        category_counts.update(str(entry["category"]) for entry in entries)
    return generated_count, category_counts, selected_solutions


def _apply_validation_counts(result: ProblemResult, records: Sequence[dict[str, Any]]) -> None:
    """Summarize validator outcome records into the problem result."""
    for record in records:
        outcome = record.get("outcome")
        if outcome in {"killed_wrong_output", "killed_runtime_error", "killed_timeout"}:
            result.validated += 1
        if outcome == "survived":
            result.survived += 1
        elif outcome == "compile_error":
            result.compile_errors += 1
        elif outcome == "infra_error":
            result.infra_errors += 1
        elif outcome == "killed_runtime_error":
            result.runtime_errors += 1
        elif outcome == "killed_timeout":
            result.timeouts += 1


def run_pipeline(
    base_dir: Path,
    problems: Sequence[str] | None = None,
    trials: int = 300,
    seed: int = 0,
    max_per_file: int = 40,
    skip_build: bool = False,
    keep_disagreeing: bool = False,
    workers: int | None = None,
    stage_a: int = 100,
    no_two_stage: bool = False,
    no_stability_check: bool = False,
) -> dict[str, Any]:
    """Run reference checks, mutant generation, validation, and dataset building."""
    probe_bounds_checking(base_dir / "tmp")
    random.seed(seed)
    correct_dir = base_dir / "data" / "correct"
    selected_problems = (
        list(problems)
        if problems is not None
        else sorted(path.name for path in correct_dir.iterdir() if path.is_dir())
    )
    results: list[ProblemResult] = []
    failures: list[str] = []
    category_totals: Counter[str] = Counter()

    for problem in selected_problems:
        result = ProblemResult(problem=problem)
        results.append(result)
        started = time.perf_counter()
        timings: dict[str, float | int] = {
            "compile_seconds": 0.0,
            "compile_calls": 0,
            "run_seconds": 0.0,
            "program_launches": 0,
            "reference_launches": 0,
            "input_generation_seconds": 0.0,
            "stability_seconds": 0.0,
            "stability_compiles": 0,
            "stability_launches": 0,
        }
        try:
            if Path(problem).name != problem or problem in {".", ".."}:
                raise ValueError(f"invalid problem name: {problem}")
            tests_path = base_dir / "data" / "tests" / f"{problem}.json"
            if tests_path.is_file():
                accepted_solutions = _ordered_solutions(
                    base_dir / "data" / "correct" / problem
                )
                excluded_solutions = []
                if not accepted_solutions:
                    print(
                        f"Warning: skipping {problem}: tests exist but no "
                        "correct solutions were found."
                    )
                    continue
            else:
                generator_path = (
                    base_dir / "data" / "generators" / f"{problem}.py"
                )
                if not generator_path.is_file():
                    print(
                        f"Warning: skipping {problem}: generator not found at "
                        f"{generator_path}."
                    )
                    continue

                generate = load_generator(generator_path)
                accepted_solutions, excluded_solutions = check_reference(
                    problem,
                    base_dir,
                    generate,
                    trials=50,
                    keep_disagreeing=keep_disagreeing,
                    timings=timings,
                )
            result.excluded_solutions = [
                solution.name for solution in excluded_solutions
            ]
            generated_count, category_counts, selected_solutions = generate_for_problem(
                problem,
                accepted_solutions,
                base_dir,
                max_per_file=max_per_file,
            )
            result.solutions_used = len(selected_solutions)
            result.mutants_generated = generated_count
            result.category_counts.update(category_counts)
            category_totals.update(category_counts)

            validation_launches_before = int(timings["program_launches"])
            try:
                validation_records = validate_problem(
                    problem,
                    trials=trials,
                    seed=seed,
                    data_dir=base_dir / "data",
                    timings=timings,
                    workers=workers,
                    stage_a=stage_a,
                    no_two_stage=no_two_stage,
                    stability_check=not no_stability_check,
                )
                _apply_validation_counts(result, validation_records)
            finally:
                validation_launches = (
                    int(timings["program_launches"]) - validation_launches_before
                )
                result.launches_saved = (
                    result.mutants_generated * trials * 2 - validation_launches
                )
        except Exception as error:
            result.error = f"{type(error).__name__}: {error}"
            failures.append(f"{problem}: {result.error}")
            print(f"Error processing {problem}: {result.error}")
        finally:
            elapsed = time.perf_counter() - started
            result.compile_seconds = float(timings["compile_seconds"])
            result.compile_calls = int(timings["compile_calls"])
            result.run_seconds = float(timings["run_seconds"])
            result.program_launches = int(timings["program_launches"])
            result.input_generation_seconds = float(
                timings["input_generation_seconds"]
            )
            result.stability_seconds = float(timings["stability_seconds"])
            result.stability_compiles = int(timings["stability_compiles"])
            result.stability_launches = int(timings["stability_launches"])
            print(
                f"{problem}: elapsed {elapsed:.2f}s | "
                f"compile {result.compile_seconds:.1f}s "
                f"({result.compile_calls} compiles) | "
                f"run {result.run_seconds:.1f}s "
                f"({result.program_launches} launches) | "
                f"input gen {result.input_generation_seconds:.1f}s | "
                f"stability: {result.stability_seconds:.1f}s "
                f"({result.stability_compiles} compiles, "
                f"{result.stability_launches} launches) | "
                f"launches saved {result.launches_saved}"
            )

    if not skip_build:
        try:
            frame, counters = build_frame(base_dir)
            frame, split_problems = assign_splits(
                frame, seed=seed, val_frac=0.15, test_frac=0.15
            )
            write_outputs(frame, split_problems, counters, base_dir, seed)
            print(f"Dataset rebuilt with {len(frame)} rows.")
        except Exception as error:
            message = f"dataset build: {type(error).__name__}: {error}"
            failures.append(message)
            print(f"Error processing {message}")

    _print_pipeline_summary(results, category_totals, failures)
    return {
        "problems": results,
        "category_totals": dict(category_totals),
        "failures": failures,
    }


def _print_pipeline_summary(
    results: Sequence[ProblemResult],
    category_totals: Counter[str],
    failures: Sequence[str],
) -> None:
    """Print per-problem outcome totals, category totals, and errors."""
    headers = (
        "Problem",
        "Solutions used",
        "Excluded solutions",
        "Mutants generated",
        "Validated",
        "Survived",
        "Compile errors",
        "Infra errors",
        "Runtime errors",
        "Timeouts",
        "Launches saved",
    )
    print("\n" + " | ".join(headers))
    print("-" * (len(" | ".join(headers))))
    for result in results:
        print(
            f"{result.problem} | {result.solutions_used} | "
            f"{', '.join(result.excluded_solutions)} | "
            f"{result.mutants_generated} | {result.validated} | "
            f"{result.survived} | {result.compile_errors} | "
            f"{result.infra_errors} | {result.runtime_errors} | "
            f"{result.timeouts} | "
            f"{result.launches_saved}"
        )

    print("\nTotal mutants per category:")
    for category, count in sorted(category_totals.items()):
        print(f"{category}: {count}")
    if failures:
        print("\nProblems with errors:")
        for failure in failures:
            print(f"- {failure}")


def main(argv: list[str] | None = None) -> int:
    """Parse pipeline options and rebuild the dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", nargs="+")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-per-file", type=int, default=40)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--keep-disagreeing", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--stage-a", type=int, default=100)
    parser.add_argument("--no-two-stage", action="store_true")
    parser.add_argument("--no-stability-check", action="store_true")
    args = parser.parse_args(argv)
    base_dir = Path(__file__).resolve().parents[1]
    run_pipeline(
        base_dir,
        problems=args.problems,
        trials=args.trials,
        seed=args.seed,
        max_per_file=args.max_per_file,
        skip_build=args.skip_build,
        keep_disagreeing=args.keep_disagreeing,
        workers=args.workers,
        stage_a=args.stage_a,
        no_two_stage=args.no_two_stage,
        no_stability_check=args.no_stability_check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
