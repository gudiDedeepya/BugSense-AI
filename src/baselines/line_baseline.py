"""Evaluate changed-line-only baselines with oracle localization."""

from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.baselines.tfidf_baseline import (
    BOOTSTRAP_RESAMPLES,
    TRAINED_LABELS,
    _append_evaluation,
    _as_bool,
    _evaluate,
    _majority_label,
    _normalize_label,
)
from src.external.nearest import tokenize_cpp


TRAINING_PATH = Path("data/dataset.csv")
REAL_TEST_PATH = Path("data/real_test/real_test_v1.csv")
REPORT_PATH = Path("results/line_baseline_v1.md")
MINIMUM_TRAINING_CLASS_SIZE = 5
SHUFFLE_SEED = 0
SHUFFLE_WARNING_MARGIN = 0.10
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*\Z")
_NUMBER = re.compile(
    r"(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[uUlLfF]*\Z"
)
_STRING_LITERAL = re.compile(r"^(?:u8|u|U|L)?(?:\"|')")
_KEYWORDS = {
    "alignas", "alignof", "asm", "auto", "bool", "break", "case", "catch",
    "char", "char16_t", "char32_t", "class", "const", "const_cast",
    "constexpr", "continue", "decltype", "default", "delete", "do", "double",
    "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false",
    "float", "for", "friend", "goto", "if", "inline", "int", "long",
    "mutable", "namespace", "new", "noexcept", "nullptr", "operator",
    "private", "protected", "public", "register", "reinterpret_cast", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typeid", "typedef", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while",
}
_PRESERVED_IDENTIFIERS = {
    "max",
    "min",
    "size",
    "clear",
    "resize",
    "fill",
    "memset",
    "vector",
    "long",
    "int",
    "abs",
    "sort",
}


def extract_changed_lines(
    buggy_code: str,
    reference_code: str,
    max_lines: int = 3,
) -> list[tuple[int, str]]:
    """Return up to max_lines changed buggy lines with 1-based line numbers."""
    if max_lines < 0:
        raise ValueError("max_lines must be non-negative")
    buggy_lines = buggy_code.splitlines()
    reference_lines = reference_code.splitlines()
    selected: set[int] = set()
    matcher = SequenceMatcher(None, buggy_lines, reference_lines)
    for operation, buggy_start, buggy_end, _ref_start, _ref_end in matcher.get_opcodes():
        if operation in {"replace", "delete"}:
            selected.update(range(buggy_start, buggy_end))
        elif operation == "insert" and buggy_lines:
            preceding = max(0, buggy_start - 1)
            selected.add(min(preceding, len(buggy_lines) - 1))
    return [
        (line_index + 1, buggy_lines[line_index])
        for line_index in sorted(selected)[:max_lines]
    ]


def _abstract_token(token: str) -> str:
    """Map literals and ordinary identifiers to their abstract feature token."""
    if _STRING_LITERAL.match(token):
        return "STR"
    if _NUMBER.fullmatch(token):
        return "NUM"
    if (
        _IDENTIFIER.fullmatch(token)
        and token not in _KEYWORDS
        and token not in _PRESERVED_IDENTIFIERS
    ):
        return "ID"
    return token


def _tokenized_lines(code: str) -> dict[int, list[str]]:
    """Tokenize C++ source and retain abstracted tokens by source line."""
    lines: dict[int, list[str]] = {}
    for token, line_number in tokenize_cpp(code):
        lines.setdefault(line_number, []).append(_abstract_token(token))
    return lines


def make_line_feature(
    code: str,
    changed_lines: Sequence[tuple[int, str]],
    context: int,
) -> str:
    """Create a token string from changed lines and optional surrounding context."""
    code_lines = code.splitlines()
    changed_numbers = {line_number for line_number, _line in changed_lines}
    selected_numbers: set[int] = set()
    for line_number in changed_numbers:
        selected_numbers.update(
            range(
                max(1, line_number - context),
                min(len(code_lines), line_number + context) + 1,
            )
        )
    tokens_by_line = _tokenized_lines(code)
    return " ".join(
        token
        for line_number in sorted(selected_numbers)
        for token in tokens_by_line.get(line_number, [])
    )


def _resolve_parent_path(parent: str, project_root: Path) -> Path:
    """Resolve a parent source path from the repository root."""
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = project_root / parent_path
    if not parent_path.is_file():
        raise FileNotFoundError(f"parent source file not found: {parent_path}")
    return parent_path


def prepare_synthetic_rows(
    frame: pd.DataFrame,
    project_root: Path,
) -> pd.DataFrame:
    """Attach L0 and L2 features by comparing each mutant to its parent file."""
    required = {"code", "parent", "category", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "synthetic dataset is missing columns: " + ", ".join(sorted(missing))
        )

    parent_cache: dict[Path, str] = {}
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        parent_path = _resolve_parent_path(str(row["parent"]), project_root)
        if parent_path not in parent_cache:
            parent_cache[parent_path] = parent_path.read_text(encoding="utf-8")
        code = str(row["code"])
        changed_lines = extract_changed_lines(code, parent_cache[parent_path])
        records.append(
            {
                "problem_id": str(row.get("problem_id", "")),
                "split": str(row["split"]).strip().casefold(),
                "category": _normalize_label(row["category"]),
                "code": code,
                "changed_lines": changed_lines,
                "L0": make_line_feature(code, changed_lines, context=0),
                "L2": make_line_feature(code, changed_lines, context=2),
            }
        )
    return pd.DataFrame.from_records(records)


def prepare_real_rows(
    frame: pd.DataFrame,
    trained_classes: Sequence[str],
) -> tuple[pd.DataFrame, Counter[str], int]:
    """Filter eligible real rows and attach features localized against pass_code."""
    required = {"fail_code", "pass_code", "label", "reportable_class"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "real-test data is missing required columns: "
            + ", ".join(sorted(missing))
        )
    labels = frame["label"].map(_normalize_label)
    reportable = frame["reportable_class"].map(_as_bool)
    keep = (
        labels.isin(TRAINED_LABELS)
        & labels.isin(trained_classes)
        & reportable
    )
    dropped = Counter(labels.loc[~keep])
    records: list[dict[str, Any]] = []
    for row in frame.loc[keep].to_dict(orient="records"):
        code = str(row["fail_code"])
        changed_lines = extract_changed_lines(code, str(row["pass_code"]))
        records.append(
            {
                "category": _normalize_label(row["label"]),
                "code": code,
                "changed_lines": changed_lines,
                "L0": make_line_feature(code, changed_lines, context=0),
                "L2": make_line_feature(code, changed_lines, context=2),
            }
        )
    return pd.DataFrame.from_records(records), dropped, len(frame)


def _make_model() -> Any:
    """Construct the requested token-ngram TF-IDF logistic model."""
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 3),
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
        ),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
        ),
    )


def _predict_metrics(
    model: Any,
    train_labels: Sequence[str],
    evaluation: pd.DataFrame,
    feature_column: str | None,
) -> dict[str, Any]:
    """Evaluate the majority baseline or a trained line-feature model."""
    actual = evaluation["category"].astype(str).tolist()
    if feature_column is None:
        majority = _majority_label(train_labels)
        predicted = [majority] * len(evaluation)
    else:
        predicted = model.predict(evaluation[feature_column]).astype(str).tolist()
    return _evaluate(
        actual,
        predicted,
        sorted(set(train_labels)),
        BOOTSTRAP_RESAMPLES,
    )


def _append_model_results(
    lines: list[str],
    title: str,
    train: pd.DataFrame,
    evaluations: dict[str, pd.DataFrame],
    feature_column: str | None,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """Train one model and append its metrics for all evaluation sets."""
    lines.extend([f"### {title}", ""])
    train_labels = train["category"].astype(str).tolist()
    model = None
    if feature_column is not None:
        model = _make_model()
        model.fit(train[feature_column], train_labels)
    results: dict[str, dict[str, Any]] = {}
    for set_name, evaluation in evaluations.items():
        result = _predict_metrics(
            model,
            train_labels,
            evaluation,
            feature_column,
        )
        results[set_name] = result
        _append_evaluation(lines, set_name, result)
    return model, results


def run_pipeline(
    synthetic_frame: pd.DataFrame,
    real_test_frame: pd.DataFrame,
    project_root: Path,
) -> str:
    """Run oracle-line baselines, shuffled-label checks, and build the report."""
    synthetic = prepare_synthetic_rows(synthetic_frame, project_root)
    train = synthetic.loc[synthetic["split"] == "train"].reset_index(drop=True)
    if train.empty:
        raise ValueError("synthetic training split is empty")
    train_counts = Counter(train["category"])
    trained_classes = sorted(train_counts)
    if len(trained_classes) < 2:
        raise ValueError("synthetic training split must contain at least two classes")

    real_test, dropped_real, total_real_rows = prepare_real_rows(
        real_test_frame,
        trained_classes,
    )

    print(f"Training rows: {len(train)}")
    print("Training rows per class:")
    for label, count in sorted(train_counts.items()):
        print(f"{label}: {count}")
    low_support = sorted(
        label
        for label, count in train_counts.items()
        if count < MINIMUM_TRAINING_CLASS_SIZE
    )
    print(
        "Classes with fewer than 5 training rows: "
        + (", ".join(low_support) if low_support else "none")
    )
    print(
        f"Real-test rows used: {len(real_test)}/{total_real_rows}; "
        f"labels dropped: {dict(sorted(dropped_real.items()))}"
    )

    evaluations = {
        "Validation": synthetic.loc[synthetic["split"] == "val"].reset_index(drop=True),
        "In-distribution test": synthetic.loc[synthetic["split"] == "test"].reset_index(
            drop=True
        ),
        "Real test": real_test,
    }
    lines = [
        "# Oracle-Line Baseline v1",
        "",
        "> **How to read this:** real rows are Runtime Error bugs only, "
        "`other` is excluded, and oracle-line means localization is given, not predicted.",
        "",
        "Synthetic training uses the `train` split only. L0 contains changed "
        "lines; L2 adds two neighboring lines on either side.",
        "",
        "Models use `random_state=0`; macro-F1 intervals use 1,000 bootstrap "
        "resamples with seed 0.",
        "",
        f"Training rows: **{len(train)}**; trained classes: "
        f"**{len(trained_classes)}** ({', '.join(trained_classes)}).",
        "",
        "| Training class | Rows |",
        "| --- | ---: |",
    ]
    for label, count in sorted(train_counts.items()):
        lines.append(f"| {label} | {count} |")
    lines.extend(
        [
            "",
            "Classes with fewer than 5 training rows: "
            + (", ".join(low_support) if low_support else "none"),
            "",
            f"Real-test rows used: **{len(real_test)}/{total_real_rows}** "
            "(reportable labels also observed in synthetic training).",
            "",
            "| Dropped real-test label | Rows |",
            "| --- | ---: |",
        ]
    )
    for label, count in sorted(dropped_real.items()):
        lines.append(f"| {label} | {count} |")
    if not dropped_real:
        lines.append("| none | 0 |")

    lines.extend(["", "## Majority-class baseline", ""])
    majority_results: dict[str, dict[str, Any]] = {}
    for set_name, evaluation in evaluations.items():
        result = _predict_metrics(
            None,
            train["category"].astype(str).tolist(),
            evaluation,
            feature_column=None,
        )
        majority_results[set_name] = result
        _append_evaluation(
            lines,
            set_name,
            result,
        )

    shuffled_labels = np.random.RandomState(SHUFFLE_SEED).permutation(
        train["category"].astype(str).to_numpy()
    )
    shuffle_summaries: list[tuple[str, str, float, float, float]] = []
    for feature_column in ("L0", "L2"):
        _model, _results = _append_model_results(
            lines,
            feature_column,
            train,
            evaluations,
            feature_column,
        )
        shuffled_model = _make_model()
        shuffled_model.fit(train[feature_column], shuffled_labels)
        for set_name, evaluation in evaluations.items():
            shuffled_predictions = shuffled_model.predict(
                evaluation[feature_column]
            ).astype(str)
            shuffled_result = _evaluate(
                evaluation["category"].astype(str).tolist(),
                shuffled_predictions.tolist(),
                sorted(set(train["category"].astype(str))),
                BOOTSTRAP_RESAMPLES,
            )
            shuffle_summaries.append(
                (
                    feature_column,
                    set_name,
                    float(shuffled_result["macro_f1"] or 0.0),
                    float(shuffled_result["accuracy"] or 0.0),
                    float(majority_results[set_name]["macro_f1"] or 0.0),
                )
            )

    lines.extend(
        [
            "## Shuffled-label sanity check",
            "",
            f"Training labels were permuted with seed {SHUFFLE_SEED}. A warning "
            f"is raised when shuffled-label macro-F1 exceeds majority by more "
            f"than {SHUFFLE_WARNING_MARGIN:.2f}.",
            "",
            "| Feature | Evaluation set | Shuffled macro-F1 | Accuracy | Majority macro-F1 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    warnings: list[str] = []
    for feature_column, set_name, shuffled_f1, accuracy, majority_f1 in shuffle_summaries:
        lines.append(
            f"| {feature_column} | {set_name} | {shuffled_f1:.3f} | "
            f"{accuracy:.3f} | {majority_f1:.3f} |"
        )
        if shuffled_f1 > majority_f1 + SHUFFLE_WARNING_MARGIN:
            warning = (
                f"WARNING: shuffled-label {feature_column} macro-F1 "
                f"{shuffled_f1:.3f} on {set_name} is more than "
                f"{SHUFFLE_WARNING_MARGIN:.2f} above majority "
                f"{majority_f1:.3f}"
            )
            warnings.append(warning)
            print(warning)
    if warnings:
        lines.extend(["", *warnings])
    else:
        lines.extend(["", "No shuffled-label result exceeded the majority baseline by 0.10."])
    print("Real-test rows used:", len(real_test))
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run the oracle-line baseline and write its report."""
    project_root = Path(__file__).resolve().parents[2]
    if not TRAINING_PATH.is_file():
        raise FileNotFoundError(f"synthetic dataset not found: {TRAINING_PATH}")
    if not REAL_TEST_PATH.is_file():
        raise FileNotFoundError(f"real-test dataset not found: {REAL_TEST_PATH}")
    synthetic = pd.read_csv(TRAINING_PATH, keep_default_na=False)
    real_test = pd.read_csv(REAL_TEST_PATH, keep_default_na=False)
    report = run_pipeline(synthetic, real_test, project_root)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Report written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
