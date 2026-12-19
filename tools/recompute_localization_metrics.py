"""Recompute real localization metrics from saved predictions without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.localization import (  # noqa: E402
    REAL_TEST_PATH,
    evaluate_baselines,
    localization_metrics,
    prepare_real_rows_with_stats,
    real_target_subset_indices,
)


DEFAULT_PREDICTIONS = (
    Path("results") / "runs" / "localizer_len1024_seed0" / "predictions.csv"
)


def _parse_lines(value: Any) -> list[int]:
    """Parse semicolon-separated original line numbers from predictions CSV."""
    if not str(value).strip():
        return []
    return [int(part) for part in str(value).split(";") if part.strip()]


def _metric_row(
    real_rows: list[dict[str, Any]],
    prediction_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Calculate top-k metrics for a selected subset of real examples."""
    rankings = []
    targets = []
    for row in real_rows:
        prediction = prediction_by_id.get(row["id"])
        if prediction is None:
            raise ValueError(f"missing saved prediction for {row['id']}")
        rankings.append(_parse_lines(prediction.get("top-3 predicted lines", "")))
        targets.append(row["targets"])
    return localization_metrics(targets, rankings, resamples=1000, seed=0)


def recompute_metrics(
    predictions_path: Path,
    real_test_path: Path = REAL_TEST_PATH,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Recompute all-real and normalized 1-3-target model and baseline metrics."""
    predictions = pd.read_csv(predictions_path, keep_default_na=False)
    if not {"id", "split", "top-3 predicted lines"}.issubset(predictions.columns):
        raise ValueError(
            "predictions CSV needs id, split, and top-3 predicted lines columns"
        )
    saved_real = predictions.loc[
        predictions["split"].astype(str).isin(("real", "real_test"))
    ]
    prediction_by_id = {
        str(row["id"]): row for row in saved_real.to_dict(orient="records")
    }

    real_rows, row_stats = prepare_real_rows_with_stats(real_test_path)
    missing_predictions = sorted(
        row["id"] for row in real_rows if row["id"] not in prediction_by_id
    )
    if missing_predictions:
        raise ValueError(
            "saved predictions are missing real rows: "
            + ", ".join(missing_predictions[:10])
        )
    subset_indices = real_target_subset_indices(real_rows)
    subset_rows = [real_rows[index] for index in subset_indices]
    model_metrics = {
        "real_all": _metric_row(real_rows, prediction_by_id),
        "real_1_to_3_normalized_targets": _metric_row(
            subset_rows, prediction_by_id
        ),
    }
    baseline_results = evaluate_baselines([], real_rows)
    report = {
        "prediction_file": str(predictions_path),
        "bootstrap_resamples": 1000,
        "bootstrap_seed": 0,
        "real_target_rows": row_stats,
        "model": model_metrics,
        "baselines": {
            "real_1_to_3_normalized_targets": baseline_results[
                "real_1_to_3_targets"
            ],
            "real_all_with_targets": baseline_results[
                "real_all_with_targets"
            ],
        },
    }
    return report, baseline_results


def _format_metric(metrics: dict[str, Any]) -> str:
    """Format top-1/top-3 values and intervals."""
    return (
        f"{metrics['top1']:.3f} "
        f"[{metrics['top1_ci95'][0]:.3f}, {metrics['top1_ci95'][1]:.3f}] / "
        f"{metrics['top3']:.3f} "
        f"[{metrics['top3_ci95'][0]:.3f}, {metrics['top3_ci95'][1]:.3f}]"
    )


def print_real_table(report: dict[str, Any]) -> None:
    """Print model and baseline results over exactly matched real subsets."""
    print("| Real subset | System | Rows | Top-1 (95% CI) | Top-3 (95% CI) |")
    print("|---|---|---:|---:|---:|")
    subset_specs = (
        (
            "1-3 normalized targets",
            "real_1_to_3_normalized_targets",
            "real_1_to_3_normalized_targets",
        ),
        (
            "All rows with targets",
            "real_all",
            "real_all_with_targets",
        ),
    )
    for title, model_key, baseline_key in subset_specs:
        model_metrics = report["model"][model_key]
        print(
            f"| {title} | model | {model_metrics['rows']} | "
            f"{_format_metric(model_metrics)} |"
        )
        baselines = report["baselines"][baseline_key]
        for baseline_name, metrics in baselines.items():
            print(
                f"| {title} | {baseline_name} | {metrics['rows']} | "
                f"{_format_metric(metrics)} |"
            )


def main(argv: list[str] | None = None) -> int:
    """Load predictions, recompute metrics, save JSON next to predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--real-test", type=Path, default=REAL_TEST_PATH)
    args = parser.parse_args(argv)
    report, _baselines = recompute_metrics(args.predictions, args.real_test)
    output_path = args.predictions.with_name("metrics_recomputed.json")
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        "Real rows excluded for zero normalized targets: "
        f"{report['real_target_rows']['excluded_zero_targets']}"
    )
    print_real_table(report)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
