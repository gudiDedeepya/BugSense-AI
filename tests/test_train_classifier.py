"""Fast tests for classifier helpers without loading a model."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.train_classifier import (
    LABELS,
    PreparedExample,
    bug_visible_for_line,
    classification_metrics,
    compute_class_weights,
    normalize_label,
    predictions_frame,
)


def test_label_map_covers_all_labels_and_real_test_alias() -> None:
    assert set(LABELS) == {
        "array_indexing",
        "incorrect_operator",
        "integer_overflow",
        "missing_reset",
        "off_by_one",
        "wrong_variable",
    }
    assert normalize_label("wrong_operator") == "incorrect_operator"
    assert all(normalize_label(label) == label for label in LABELS)


def test_inverse_frequency_class_weights_are_normalized() -> None:
    weights = compute_class_weights(
        ["off_by_one", "off_by_one", "off_by_one", "wrong_operator"]
    )
    by_label = dict(zip(LABELS, weights))

    assert by_label["off_by_one"] == 0.5
    assert by_label["incorrect_operator"] == 1.5
    assert sum(value > 0 for value in weights) == 2
    assert sum(value for value in weights if value > 0) / 2 == 1.0
    assert by_label["missing_reset"] == 0.0


def test_bug_visible_uses_mapped_line_and_max_length_boundary() -> None:
    code = "first line\nchanged line\nthird line\n"
    line_map = [3, 5, 8]
    offsets = [(0, 0), (0, 5), (6, 10), (11, 18), (19, 24), (25, 30)]

    assert bug_visible_for_line(code, line_map, 5, offsets, max_len=4)
    assert not bug_visible_for_line(code, line_map, 5, offsets, max_len=3)
    assert not bug_visible_for_line(code, line_map, 7, offsets, max_len=6)


def test_classification_metrics_returns_bootstrap_intervals() -> None:
    truth = ["off_by_one"] * 8 + ["array_indexing"] * 8
    predicted = ["off_by_one"] * 7 + ["array_indexing"] + ["array_indexing"] * 8

    result = classification_metrics(
        truth,
        predicted,
        labels=("off_by_one", "array_indexing"),
        resamples=100,
        seed=0,
    )

    assert result["rows"] == 16
    assert result["classes"] == ["off_by_one", "array_indexing"]
    assert result["macro_f1"] is not None
    assert len(result["macro_f1_ci95"]) == 2
    assert result["per_class"]["off_by_one"]["support"] == 8
    assert len(result["per_class"]["off_by_one"]["f1"]["ci95"]) == 2


def test_predictions_csv_columns_with_fake_model(
    tmp_path: Path,
) -> None:
    """Write fake-model probabilities and check the exported prediction schema."""
    class FakeModel:
        def predict_proba(self, count: int) -> np.ndarray:
            probabilities = np.zeros((count, len(LABELS)))
            probabilities[:, LABELS.index("wrong_variable")] = 1.0
            return probabilities

    examples = [
        PreparedExample(
            identifier="m000001",
            label="off_by_one",
            label_id=LABELS.index("off_by_one"),
            input_ids=[0, 1],
            attention_mask=[1, 1],
            truncated=True,
            bug_visible=False,
        )
    ]
    probabilities = FakeModel().predict_proba(len(examples))
    output = tmp_path / "predictions.csv"
    predictions_frame(examples, probabilities, "test").to_csv(output, index=False)
    restored = pd.read_csv(output)

    required_columns = {
        "id",
        "true",
        "pred",
        "truncated",
        "bug_visible",
        "split",
        *(f"probability_{label}" for label in LABELS),
    }
    assert required_columns.issubset(restored.columns)
    assert restored.loc[0, "pred"] == "wrong_variable"
    assert restored.loc[0, "probability_wrong_variable"] == 1.0
