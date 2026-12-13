
import csv
import json
import tempfile
from pathlib import Path

from src.runner import compile_cpp, run_exe


DATASET = Path("data/external/prg_bench/data.jsonl")
OUTPUT = Path("data/external/prg_bench/validated.csv")


def same_output(a: str, b: str) -> bool:
    """Compare outputs while ignoring whitespace differences."""
    return a.split() == b.split()


def validate_record(record: dict, record_id: int) -> dict:
    test_cases = record.get("test_cases", [])

    result = {
        "id": record_id,
        "problem_id": record.get("problem_id", ""),
        "parent": "PRG-Bench original_solution",
        "category": record.get("bug_type", ""),
        "operator": "",
        "line": "",
        "failure_rate": "",
        "code": record.get("buggy_solution", ""),
        "trigger_rate": record.get("trigger_rate", ""),
        "verified": record.get("verified", False),
        "valid_test_cases": 0,
        "failures": 0,
        "validation_status": "",
        "defect_explanation": record.get("defect_explanation", ""),
    }

    if not test_cases:
        result["validation_status"] = "no_test_cases"
        return result

    with tempfile.TemporaryDirectory() as temp:
        temp_dir = Path(temp)

        original_file = temp_dir / "original.cpp"
        buggy_file = temp_dir / "buggy.cpp"

        original_exe = temp_dir / "original.exe"
        buggy_exe = temp_dir / "buggy.exe"

        original_file.write_text(
            record["original_solution"], encoding="utf-8"
        )
        buggy_file.write_text(
            record["buggy_solution"], encoding="utf-8"
        )

        original_ok, original_error = compile_cpp(
            original_file, original_exe
        )
        if not original_ok:
            result["validation_status"] = "original_compile_error"
            return result

        buggy_ok, buggy_error = compile_cpp(
            buggy_file, buggy_exe
        )
        if not buggy_ok:
            result["validation_status"] = "buggy_compile_error"
            return result

        valid_tests = 0
        failures = 0

        for test in test_cases:
            input_text = test["input"]
            dataset_expected = test["output"]

            ref_status, expected = run_exe(
                original_exe, input_text, timeout=2.0
            )

            # Only trust tests where the original solution
            # agrees with the dataset's expected output.
            if ref_status != "ok" or not same_output(
                expected, dataset_expected
            ):
                continue

            valid_tests += 1

            buggy_status, actual = run_exe(
                buggy_exe, input_text, timeout=2.0
            )

            if buggy_status != "ok" or not same_output(
                expected, actual
            ):
                failures += 1

        result["valid_test_cases"] = valid_tests
        result["failures"] = failures

        if valid_tests == 0:
            result["validation_status"] = "no_valid_reference_tests"
        else:
            result["failure_rate"] = failures / valid_tests
            result["validation_status"] = (
                "killed" if failures > 0 else "survived"
            )

    return result


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with DATASET.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    verified_records = [
        record for record in records
        if record.get("verified") is True
    ]

    results = []

    for index, record in enumerate(verified_records, start=1):
        try:
            result = validate_record(record, index)
        except Exception as error:
            result = {
                "id": index,
                "problem_id": record.get("problem_id", ""),
                "validation_status": f"error: {error}",
            }

        results.append(result)

        print(
            f"[{index}/{len(verified_records)}] "
            f"{result.get('problem_id', '')}: "
            f"{result.get('validation_status', '')}"
        )

    if results:
        columns = list(dict.fromkeys(
            key for result in results for key in result
        ))

        with OUTPUT.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=columns, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(results)

    killed = sum(
        r.get("validation_status") == "killed" for r in results
    )
    survived = sum(
        r.get("validation_status") == "survived" for r in results
    )

    print("\nValidation complete!")
    print(f"Verified records: {len(verified_records)}")
    print(f"Killed: {killed}")
    print(f"Survived: {survived}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
