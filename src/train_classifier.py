"""Fine-tune a transformer for BugSense synthetic bug-category labels."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocess import normalize_code


LABELS = (
    "array_indexing",
    "incorrect_operator",
    "integer_overflow",
    "missing_reset",
    "off_by_one",
    "wrong_variable",
)
LABEL_MAP = {
    **{label: label for label in LABELS},
    "wrong_operator": "incorrect_operator",
}
REAL_TEST_LABELS = (
    "array_indexing",
    "off_by_one",
    "wrong_variable",
    "integer_overflow",
)
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
DATASET_PATH = Path("data/dataset.csv")
REAL_TEST_PATH = Path("data/real_test/real_test_v1.csv")


def normalize_label(label: str) -> str:
    """Return a canonical category name, including the real-test alias."""
    try:
        return LABEL_MAP[str(label).strip()]
    except KeyError as error:
        raise ValueError(f"unknown bug category: {label!r}") from error


def compute_class_weights(
    labels: Sequence[str],
    categories: Sequence[str] = LABELS,
) -> list[float]:
    """Compute inverse-frequency weights with mean one over observed classes."""
    if not categories:
        raise ValueError("categories must not be empty")
    canonical = [normalize_label(label) for label in labels]
    counts = Counter(canonical)
    if not canonical:
        raise ValueError("cannot compute class weights from no labels")
    weights = [
        len(canonical) / (len(categories) * counts[category])
        if counts[category]
        else 0.0
        for category in categories
    ]
    observed_weights = [weight for weight in weights if weight > 0]
    scale = sum(observed_weights) / len(observed_weights)
    return [weight / scale if weight else 0.0 for weight in weights]


def bug_visible_for_line(
    normalized_code: str,
    line_map: Sequence[int],
    original_line: int,
    offset_mapping: Sequence[tuple[int, int]],
    max_len: int,
) -> bool:
    """Check whether the changed line's first token survives max-length truncation."""
    try:
        new_line = line_map.index(original_line) + 1
    except ValueError:
        return False
    lines = normalized_code.splitlines(keepends=True)
    if new_line > len(lines):
        return False
    line_start = sum(len(line) for line in lines[: new_line - 1])
    line_end = line_start + len(lines[new_line - 1].rstrip("\r\n"))
    if line_start == line_end:
        return False
    for token_index, (start, end) in enumerate(offset_mapping):
        if start < line_end and end > line_start:
            return token_index < max_len
    return False


def classification_metrics(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    labels: Sequence[str] = LABELS,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Calculate macro/per-class scores and percentile bootstrap intervals."""
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have equal length")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    actual = np.asarray([normalize_label(label) for label in true_labels], dtype=str)
    predicted = np.asarray(
        [normalize_label(label) for label in predicted_labels], dtype=str
    )
    supports = Counter(actual.tolist())
    report_labels = [
        label for label in labels if supports.get(label, 0) >= 7
    ]
    if not len(actual) or not report_labels:
        return {
            "rows": len(actual),
            "classes": report_labels,
            "macro_f1": None,
            "macro_f1_ci95": None,
            "per_class": {},
        }

    precision, recall, f1_values, _ = precision_recall_fscore_support(
        actual,
        predicted,
        labels=report_labels,
        average=None,
        zero_division=0,
    )
    macro = float(
        f1_score(
            actual,
            predicted,
            labels=report_labels,
            average="macro",
            zero_division=0,
        )
    )
    rng = np.random.default_rng(seed)
    macro_samples = np.empty(resamples, dtype=float)
    class_samples = np.empty((resamples, len(report_labels), 3), dtype=float)
    for sample_index in range(resamples):
        indices = rng.integers(0, len(actual), size=len(actual))
        sample_actual = actual[indices]
        sample_predicted = predicted[indices]
        macro_samples[sample_index] = f1_score(
            sample_actual,
            sample_predicted,
            labels=report_labels,
            average="macro",
            zero_division=0,
        )
        sample_precision, sample_recall, sample_f1, _ = (
            precision_recall_fscore_support(
                sample_actual,
                sample_predicted,
                labels=report_labels,
                average=None,
                zero_division=0,
            )
        )
        class_samples[sample_index, :, 0] = sample_precision
        class_samples[sample_index, :, 1] = sample_recall
        class_samples[sample_index, :, 2] = sample_f1

    macro_ci = np.percentile(macro_samples, [2.5, 97.5]).tolist()
    per_class: dict[str, Any] = {}
    for index, label in enumerate(report_labels):
        values = (precision[index], recall[index], f1_values[index])
        metric_names = ("precision", "recall", "f1")
        entry: dict[str, Any] = {"support": int(supports[label])}
        for metric_index, (metric_name, value) in enumerate(
            zip(metric_names, values)
        ):
            ci = np.percentile(
                class_samples[:, index, metric_index], [2.5, 97.5]
            ).tolist()
            entry[metric_name] = {
                "value": float(value),
                "ci95": [float(ci[0]), float(ci[1])],
            }
        per_class[label] = entry

    return {
        "rows": len(actual),
        "classes": report_labels,
        "macro_f1": macro,
        "macro_f1_ci95": [float(macro_ci[0]), float(macro_ci[1])],
        "per_class": per_class,
    }


@dataclass(frozen=True)
class PreparedExample:
    """Tokenized example plus label and source-line visibility metadata."""

    identifier: str
    label: str
    label_id: int
    input_ids: list[int]
    attention_mask: list[int]
    truncated: bool
    bug_visible: bool


class BugDataset(Dataset):
    """Torch dataset backed by already-tokenized examples."""

    def __init__(self, examples: Sequence[PreparedExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {
            "input_ids": torch.tensor(example.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                example.attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(example.label_id, dtype=torch.long),
        }


def prepare_examples(
    frame: pd.DataFrame,
    tokenizer: Any,
    max_len: int,
) -> list[PreparedExample]:
    """Normalize, tokenize, truncate, and label a data frame."""
    required = {"id", "code", "line", "category"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing columns: " + ", ".join(sorted(missing)))
    if max_len < 2:
        raise ValueError("max_len must be at least 2")

    examples: list[PreparedExample] = []
    for row in frame.to_dict(orient="records"):
        label = normalize_label(str(row["category"]))
        normalized, line_map = normalize_code(str(row["code"]))
        full_encoding = tokenizer(
            normalized,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=False,
        )
        truncated = len(full_encoding["input_ids"]) > max_len
        encoding = tokenizer(
            normalized,
            add_special_tokens=True,
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        try:
            original_line = int(row["line"])
        except (TypeError, ValueError):
            original_line = -1
        bug_visible = bug_visible_for_line(
            normalized,
            line_map,
            original_line,
            full_encoding["offset_mapping"],
            max_len,
        )
        examples.append(
            PreparedExample(
                identifier=str(row["id"]),
                label=label,
                label_id=LABELS.index(label),
                input_ids=list(encoding["input_ids"]),
                attention_mask=list(encoding["attention_mask"]),
                truncated=truncated,
                bug_visible=bug_visible,
            )
        )
    return examples


def predictions_frame(
    examples: Sequence[PreparedExample],
    probabilities: np.ndarray,
    split: str,
) -> pd.DataFrame:
    """Build the required per-row predictions and probability columns."""
    if probabilities.shape != (len(examples), len(LABELS)):
        raise ValueError(
            "probabilities must have one row per example and one column per label"
        )
    records: list[dict[str, Any]] = []
    for example, row_probabilities in zip(examples, probabilities):
        record: dict[str, Any] = {
            "id": example.identifier,
            "true": example.label,
            "pred": LABELS[int(np.argmax(row_probabilities))],
            "split": split,
        }
        for label, probability in zip(LABELS, row_probabilities):
            record[f"probability_{label}"] = float(probability)
        record["truncated"] = bool(example.truncated)
        record["bug_visible"] = bool(example.bug_visible)
        records.append(record)
    return pd.DataFrame.from_records(records)


def _set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_probabilities(
    model: Any,
    examples: Sequence[PreparedExample],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return softmax probabilities in original example order."""
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            input_ids = torch.tensor(
                [example.input_ids for example in batch],
                dtype=torch.long,
                device=device,
            )
            attention_mask = torch.tensor(
                [example.attention_mask for example in batch],
                dtype=torch.long,
                device=device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
            predictions.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    if not predictions:
        return np.empty((0, len(LABELS)), dtype=float)
    return np.concatenate(predictions, axis=0)


def _evaluate_predictions(
    examples: Sequence[PreparedExample],
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Apply the shared classification metric implementation."""
    truth = [example.label for example in examples]
    predicted = [LABELS[int(index)] for index in probabilities.argmax(axis=1)]
    return classification_metrics(truth, predicted)


def _limit_rows(
    frame: pd.DataFrame,
    count: int,
    seed: int,
) -> pd.DataFrame:
    """Select a deterministic random row subset."""
    if count < 1:
        raise ValueError("row limit must be positive")
    if len(frame) <= count:
        return frame.reset_index(drop=True)
    return frame.sample(n=count, random_state=seed).reset_index(drop=True)


def _load_real_test(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load real-test rows with one of the four supported evaluation labels."""
    if not path.is_file():
        return pd.DataFrame(), {"total": 0, "included": 0, "excluded": 0}
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"problem_id", "label", "fail_code"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("real-test CSV missing columns: " + ", ".join(sorted(missing)))
    labels: list[str] = []
    keep: list[bool] = []
    excluded_by_label: Counter[str] = Counter()
    for value in frame["label"].astype(str):
        try:
            canonical = normalize_label(value)
        except ValueError:
            canonical = value.strip()
        labels.append(canonical)
        keep_row = canonical in REAL_TEST_LABELS
        keep.append(keep_row)
        if not keep_row:
            excluded_by_label[canonical] += 1
    selected = frame.loc[keep].copy().reset_index(drop=True)
    selected["category"] = [label for label, is_kept in zip(labels, keep) if is_kept]
    selected["code"] = selected["fail_code"].astype(str)
    selected["line"] = 1
    selected["id"] = [
        f"real_{index:04d}" for index in range(len(selected))
    ]
    return selected, {
        "total": len(frame),
        "included": len(selected),
        "excluded": len(frame) - len(selected),
        "excluded_by_label": dict(sorted(excluded_by_label.items())),
    }


def _save_best_checkpoint(
    model: Any,
    tokenizer: Any,
    checkpoint_dir: Path,
) -> None:
    """Persist the current best transformer and tokenizer checkpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)


def run_training(args: argparse.Namespace) -> Path:
    """Train, early-stop on validation macro-F1, and write run artifacts."""
    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    frame = pd.read_csv(args.dataset, keep_default_na=False)
    required = {"id", "problem_id", "category", "line", "code", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing columns: " + ", ".join(sorted(missing)))
    frame["category"] = frame["category"].map(normalize_label)

    train_frame = frame.loc[frame["split"] == "train"].copy()
    val_frame = frame.loc[frame["split"] == "val"].copy()
    test_frame = frame.loc[frame["split"] == "test"].copy()
    if args.smoke:
        args.max_len = 128
        args.epochs = 1
        train_frame = _limit_rows(train_frame, 64, args.seed)
        val_frame = _limit_rows(val_frame, 32, args.seed + 1)
    elif args.limit_train is not None:
        train_frame = _limit_rows(train_frame, args.limit_train, args.seed)
    if train_frame.empty or val_frame.empty or test_frame.empty:
        raise ValueError("train, val, and test splits must all have rows")

    run_name = f"{args.model.rsplit('/', 1)[-1]}_len{args.max_len}_seed{args.seed}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("a fast tokenizer is required for changed-line offsets")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id={label: index for index, label in enumerate(LABELS)},
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    train_examples = prepare_examples(train_frame, tokenizer, args.max_len)
    val_examples = prepare_examples(val_frame, tokenizer, args.max_len)
    test_examples = prepare_examples(test_frame, tokenizer, args.max_len)
    real_frame, real_counts = _load_real_test(args.real_test)
    real_examples = (
        prepare_examples(real_frame, tokenizer, args.max_len)
        if not real_frame.empty
        else []
    )

    train_loader = DataLoader(
        BugDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
    )
    class_weights = torch.tensor(
        compute_class_weights([example.label for example in train_examples]),
        dtype=torch.float32,
        device=device,
    )
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_macro_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 2
    epochs_without_improvement = 0
    checkpoint_dir = run_dir / "checkpoint-best"

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_fp16,
            ):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                loss = loss_function(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            last_batch = batch_index + 1 == len(train_loader)
            if (batch_index + 1) % args.grad_accum == 0 or last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        validation_probabilities = _predict_probabilities(
            model, val_examples, args.batch_size, device
        )
        validation_predictions = [
            LABELS[int(index)]
            for index in validation_probabilities.argmax(axis=1)
        ]
        validation_macro = float(
            f1_score(
                [example.label for example in val_examples],
                validation_predictions,
                labels=list(LABELS),
                average="macro",
                zero_division=0,
            )
        )
        if validation_macro > best_macro_f1:
            best_macro_f1 = validation_macro
            best_epoch = epoch + 1
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            _save_best_checkpoint(model, tokenizer, checkpoint_dir)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(
            f"epoch={epoch + 1} val_macro_f1={validation_macro:.4f} "
            f"best={best_macro_f1:.4f}"
        )
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("training completed without a best checkpoint")
    model.load_state_dict(best_state)

    val_probabilities = _predict_probabilities(
        model, val_examples, args.batch_size, device
    )
    test_probabilities = _predict_probabilities(
        model, test_examples, args.batch_size, device
    )
    metrics: dict[str, Any] = {
        "model": args.model,
        "max_len": args.max_len,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "train_rows": len(train_examples),
        "validation_rows": len(val_examples),
        "synthetic_test_rows": len(test_examples),
        "class_weights": {
            label: float(weight)
            for label, weight in zip(
                LABELS,
                class_weights.detach().cpu().tolist(),
            )
        },
        "validation": _evaluate_predictions(val_examples, val_probabilities),
        "synthetic_test": _evaluate_predictions(test_examples, test_probabilities),
    }
    test_predictions = [
        LABELS[int(index)] for index in test_probabilities.argmax(axis=1)
    ]
    test_truth = [example.label for example in test_examples]
    visibility_results: dict[str, Any] = {}
    for visible in (True, False):
        selected = [
            index
            for index, example in enumerate(test_examples)
            if example.bug_visible is visible
        ]
        visibility_results[str(visible).lower()] = classification_metrics(
            [test_truth[index] for index in selected],
            [test_predictions[index] for index in selected],
        )
    metrics["synthetic_test_by_bug_visible"] = visibility_results

    predictions = [
        predictions_frame(
            val_examples,
            val_probabilities,
            "val",
        ),
        predictions_frame(
            test_examples,
            test_probabilities,
            "test",
        ),
    ]
    if real_examples:
        real_probabilities = _predict_probabilities(
            model, real_examples, args.batch_size, device
        )
        metrics["real_test"] = _evaluate_predictions(
            real_examples, real_probabilities
        )
        metrics["real_test_filter"] = real_counts
        predictions.append(
            predictions_frame(real_examples, real_probabilities, "real_test")
        )
    else:
        metrics["real_test"] = None
        metrics["real_test_filter"] = real_counts

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        run_dir / "predictions.csv",
        index=False,
        encoding="utf-8",
    )
    print(f"Best checkpoint: {checkpoint_dir}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {run_dir / 'predictions.csv'}")
    return run_dir


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the training CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="microsoft/unixcoder-base",
        choices=("microsoft/unixcoder-base", "microsoft/codebert-base"),
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="default: 1024 for UniXcoder, 512 for CodeBERT",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--real-test", type=Path, default=REAL_TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run model training."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        parser.error("epochs, batch-size, and grad-accum must be positive")
    if args.lr <= 0:
        parser.error("lr must be positive")
    if args.limit_train is not None and args.limit_train < 1:
        parser.error("limit-train must be positive")
    if args.max_len is None:
        args.max_len = 512 if args.model == "microsoft/codebert-base" else 1024
    if args.smoke:
        args.max_len = 128
        args.epochs = 1
    if args.max_len < 2:
        parser.error("max-len must be at least 2")
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
