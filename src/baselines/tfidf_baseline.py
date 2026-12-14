"""Evaluate majority and character-TF-IDF baselines on BugSense datasets."""

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline


TRAINING_PATH = Path("data/combined_dataset_resplit.csv")
REAL_TEST_PATH = Path("data/real_test/real_test_v1.csv")
REPORT_PATH = Path("results/baseline_v1.md")
TRAINED_LABELS = (
    "array_indexing",
    "off_by_one",
    "wrong_operator",
    "wrong_variable",
    "integer_overflow",
    "missing_reset",
)
DISPLAY_LABELS = (*TRAINED_LABELS, "other")
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0


def _detect_column(
    frame: pd.DataFrame, candidates: Sequence[str], description: str
) -> str:
    """Find a known schema column or report the missing field clearly."""
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(
        f"could not detect {description} column; expected one of "
        f"{', '.join(candidates)}"
    )


def _normalize_label(value: Any) -> str:
    """Normalize legacy operator naming to the model's canonical label."""
    label = str(value).strip()
    return "wrong_operator" if label == "incorrect_operator" else label


def _normalize_source(value: Any) -> str:
    """Normalize generated and PRG-Bench source names."""
    source = str(value).strip().casefold().replace("-", "_")
    if source == "generated":
        return "generated"
    if source in {"prgbench", "prg_bench"}:
        return "prgbench"
    return source


def _prepare_training_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Detect training columns and normalize source, category, code, and split."""
    code_column = _detect_column(
        frame, ("code", "source_code", "cpp_code", "fail_code"), "code"
    )
    category_column = _detect_column(
        frame, ("category", "label", "bug_category"), "category"
    )
    split_column = _detect_column(frame, ("split",), "split")
    source_column = next(
        (column for column in ("source", "dataset_source") if column in frame.columns),
        None,
    )
    if source_column is None:
        if "parent" not in frame.columns:
            raise ValueError(
                "could not detect source column and no parent column is available"
            )
        sources = frame["parent"].map(
            lambda parent: "generated"
            if not str(parent).strip()
            else "prgbench"
        )
        source_description = "derived from parent"
    else:
        sources = frame[source_column].map(_normalize_source)
        source_description = source_column

    prepared = pd.DataFrame(
        {
            "code": frame[code_column].astype(str),
            "category": frame[category_column].map(_normalize_label),
            "split": frame[split_column].astype(str).str.strip().str.casefold(),
            "source": sources,
        }
    )
    if prepared[["code", "category", "split", "source"]].isna().any().any():
        raise ValueError("training data contains missing code, category, split, or source")
    prepared = prepared.loc[
        prepared["code"].str.strip().ne("")
        & prepared["category"].ne("")
        & prepared["split"].ne("")
    ].reset_index(drop=True)
    unknown_sources = sorted(set(prepared["source"]) - {"generated", "prgbench"})
    if unknown_sources:
        raise ValueError(
            "unrecognized training sources: " + ", ".join(unknown_sources)
        )
    return prepared, {
        "code": code_column,
        "category": category_column,
        "split": split_column,
        "source": source_description,
    }


def _as_bool(value: Any) -> bool:
    """Interpret CSV and in-memory boolean values consistently."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes"}


def _prepare_real_test(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, Counter[str], int]:
    """Filter real-test rows to supported, reportable trained labels."""
    required = {"fail_code", "label", "reportable_class"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "real-test data is missing required columns: "
            + ", ".join(sorted(missing))
        )
    prepared = pd.DataFrame(
        {
            "code": frame["fail_code"].astype(str),
            "category": frame["label"].map(_normalize_label),
            "reportable_class": frame["reportable_class"].map(_as_bool),
        }
    )
    keep = prepared["category"].isin(TRAINED_LABELS) & prepared["reportable_class"]
    dropped_counts = Counter(prepared.loc[~keep, "category"])
    return prepared.loc[keep, ["code", "category"]].reset_index(drop=True), dropped_counts, len(frame)


def _majority_label(labels: Sequence[str]) -> str:
    """Return a deterministic majority label, breaking ties alphabetically."""
    counts = Counter(labels)
    return min(counts, key=lambda label: (-counts[label], label))


def _bootstrap_interval(
    actual: np.ndarray,
    predicted: np.ndarray,
    present_classes: Sequence[str],
    resamples: int,
) -> tuple[float, float] | None:
    """Compute a percentile bootstrap interval for macro-F1."""
    if len(actual) == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = rng.integers(0, len(actual), size=len(actual))
        scores[index] = f1_score(
            actual[sample],
            predicted[sample],
            labels=list(present_classes),
            average="macro",
            zero_division=0,
        )
    lower, upper = np.percentile(scores, [2.5, 97.5])
    return float(lower), float(upper)


def _evaluate(
    actual_values: Sequence[str],
    predicted_values: Sequence[str],
    trained_classes: Sequence[str],
    bootstrap_resamples: int,
) -> dict[str, Any]:
    """Calculate aggregate, per-class, and confusion-matrix metrics."""
    actual = np.asarray(actual_values, dtype=str)
    predicted = np.asarray(predicted_values, dtype=str)
    present_classes = [
        label
        for label in DISPLAY_LABELS
        if label in set(actual_values)
    ]
    present_classes.extend(
        sorted(set(actual_values) - set(DISPLAY_LABELS))
    )
    matrix_labels = list(DISPLAY_LABELS)
    matrix_labels.extend(
        sorted(
            (set(actual_values) | set(predicted_values))
            - set(matrix_labels)
        )
    )
    if len(actual):
        macro_f1 = float(
            f1_score(
                actual,
                predicted,
                labels=present_classes,
                average="macro",
                zero_division=0,
            )
        )
        accuracy = float(accuracy_score(actual, predicted))
        precision, recall, f1_values, _support = precision_recall_fscore_support(
            actual,
            predicted,
            labels=present_classes,
            average=None,
            zero_division=0,
        )
        per_class = {
            label: (float(precision[index]), float(recall[index]), float(f1_values[index]))
            for index, label in enumerate(present_classes)
        }
        interval = _bootstrap_interval(
            actual, predicted, present_classes, bootstrap_resamples
        )
    else:
        macro_f1 = None
        accuracy = None
        per_class = {}
        interval = None
    matrix = confusion_matrix(actual, predicted, labels=matrix_labels)
    return {
        "rows": len(actual),
        "classes_present": present_classes,
        "trained_classes": list(trained_classes),
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "interval": interval,
        "per_class": per_class,
        "matrix_labels": matrix_labels,
        "confusion_matrix": matrix.tolist(),
    }


def _format_score(value: float | None) -> str:
    """Format a metric value or mark an empty evaluation set."""
    return "n/a" if value is None else f"{value:.3f}"


def _append_evaluation(
    lines: list[str], set_name: str, result: dict[str, Any]
) -> None:
    """Append one evaluation set's metric tables to a report."""
    present = result["classes_present"]
    lines.extend(
        [
            f"##### {set_name}",
            "",
            f"Rows: **{result['rows']}**; classes present: "
            f"**{len(present)}** ({', '.join(present) if present else 'none'}).",
            "",
            "| Macro-F1 | 95% bootstrap CI | Accuracy |",
            "| ---: | --- | ---: |",
        ]
    )
    interval = result["interval"]
    interval_text = (
        "n/a" if interval is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
    )
    lines.append(
        f"| {_format_score(result['macro_f1'])} | {interval_text} | "
        f"{_format_score(result['accuracy'])} |"
    )
    lines.extend(
        [
            "",
            "| Class | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for label, (precision, recall, f1_value) in result["per_class"].items():
        lines.append(
            f"| {label} | {precision:.3f} | {recall:.3f} | {f1_value:.3f} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrix (rows = true label, columns = predicted label):",
            "",
            "| True \\ Predicted | "
            + " | ".join(result["matrix_labels"])
            + " |",
            "| --- | "
            + " | ".join("---:" for _label in result["matrix_labels"])
            + " |",
        ]
    )
    for label, values in zip(
        result["matrix_labels"], result["confusion_matrix"]
    ):
        lines.append(f"| {label} | " + " | ".join(map(str, values)) + " |")
    lines.append("")


def run_pipeline(
    training_frame: pd.DataFrame,
    real_test_frame: pd.DataFrame,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> str:
    """Run both training configurations and return the full Markdown report."""
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    prepared, columns = _prepare_training_frame(training_frame)
    real_test, dropped_labels, real_total = _prepare_real_test(real_test_frame)
    print(f"Detected training columns: {columns}")
    print(
        f"Real-test rows used: {len(real_test)}/{real_total}; "
        f"dropped rows by label: {dict(sorted(dropped_labels.items()))}"
    )

    evaluation_sets = {
        "Validation": prepared.loc[prepared["split"] == "val"],
        "In-distribution test": prepared.loc[prepared["split"] == "test"],
        "Real test": real_test,
    }
    configuration_masks = {
        "A — synthetic only": prepared["source"] == "generated",
        "B — synthetic + prgbench": prepared["source"].isin(
            ("generated", "prgbench")
        ),
    }
    lines = [
        "# TF-IDF Baseline v1",
        "",
        "> **How to read this:** real-test numbers are on Runtime Error bugs only, "
        "with `other` excluded.",
        "",
        f"Models use `random_state=0`; bootstrap CIs use {bootstrap_resamples} "
        f"resamples with seed {BOOTSTRAP_SEED}.",
        "",
        f"Detected columns: code=`{columns['code']}`, "
        f"category=`{columns['category']}`, source=`{columns['source']}`.",
        "",
        f"Real-test rows: **{len(real_test)}/{real_total} used**.",
        "",
        "Dropped real-test labels (rows):",
        "",
        "| Label | Rows dropped |",
        "| --- | ---: |",
    ]
    for label, count in sorted(dropped_labels.items()):
        lines.append(f"| {label} | {count} |")
    if not dropped_labels:
        lines.append("| none | 0 |")

    for configuration, source_mask in configuration_masks.items():
        train = prepared.loc[
            (prepared["split"] == "train") & source_mask
        ].copy()
        if train.empty:
            raise ValueError(f"training configuration has no rows: {configuration}")
        train_labels = train["category"].astype(str).tolist()
        trained_classes = sorted(set(train_labels))
        if len(trained_classes) < 2:
            raise ValueError(
                f"training configuration needs at least 2 classes: {configuration}"
            )
        lines.extend(
            [
                "",
                f"## Configuration {configuration}",
                "",
                f"Training rows: **{len(train)}**; trained classes: "
                f"**{len(trained_classes)}** ({', '.join(trained_classes)}).",
                "",
            ]
        )
        models = {
            "Majority-class baseline": None,
            "Character TF-IDF + LogisticRegression": make_pipeline(
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=0,
                ),
            ),
        }
        for model_name, model in models.items():
            lines.extend([f"### {model_name}", ""])
            if model is not None:
                model.fit(train["code"], train_labels)
            for set_name, evaluation in evaluation_sets.items():
                actual = evaluation["category"].astype(str).tolist()
                if model is None:
                    majority = _majority_label(train_labels)
                    predicted = [majority] * len(evaluation)
                else:
                    predicted = model.predict(evaluation["code"]).astype(str).tolist()
                result = _evaluate(
                    actual,
                    predicted,
                    trained_classes,
                    bootstrap_resamples,
                )
                _append_evaluation(lines, set_name, result)
    return "\n".join(lines) + "\n"


def main() -> int:
    """Load project data, run baselines, and write the Markdown report."""
    if not TRAINING_PATH.is_file():
        raise FileNotFoundError(f"training dataset not found: {TRAINING_PATH}")
    if not REAL_TEST_PATH.is_file():
        raise FileNotFoundError(f"real-test dataset not found: {REAL_TEST_PATH}")
    training = pd.read_csv(TRAINING_PATH, keep_default_na=False)
    real_test = pd.read_csv(REAL_TEST_PATH, keep_default_na=False)
    report = run_pipeline(training, real_test)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Report written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
