"""Train a token-to-line transformer bug localizer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from src.localization import (
    DATASET_PATH,
    REAL_TEST_PATH,
    extract_real_changed_lines,
    localization_metrics,
    map_targets_to_normalized,
    prepare_real_rows,
)
from src.preprocess import normalize_code


MODEL_NAME = "microsoft/unixcoder-base"
MAX_LEN = 1024
LABELS = (
    "array_indexing",
    "incorrect_operator",
    "integer_overflow",
    "missing_reset",
    "off_by_one",
    "wrong_variable",
)


def map_offsets_to_lines(
    code: str,
    offsets: Sequence[tuple[int, int]],
) -> list[int]:
    """Map tokenizer character offsets to zero-based source lines.

    Special tokens and empty offsets receive -1.
    """
    line_starts = [0]
    line_starts.extend(
        index + 1 for index, character in enumerate(code) if character == "\n"
    )
    line_indices: list[int] = []
    for start, end in offsets:
        if start == end:
            line_indices.append(-1)
            continue
        line_index = int(np.searchsorted(line_starts, start, side="right") - 1)
        line_indices.append(max(0, line_index))
    return line_indices


@dataclass(frozen=True)
class LineExample:
    """Tokenized code and its normalized/original line alignment."""

    identifier: str
    split: str
    category: str
    input_ids: list[int]
    attention_mask: list[int]
    token_lines: list[int]
    line_map: list[int]
    original_targets: list[int]
    normalized_targets: list[int]
    visible_original_targets: list[int]
    dropped_targets: int
    window_dropped_targets: int
    target_index: int | None
    truncated: bool


def prepare_line_examples(
    frame: pd.DataFrame,
    tokenizer: Any,
    max_len: int = MAX_LEN,
    target_column: str = "line",
) -> list[LineExample]:
    """Normalize and tokenize examples, aligning target lines with token lines."""
    examples = []
    for row in frame.to_dict(orient="records"):
        normalized, line_map = normalize_code(str(row["code"]))
        encoding = tokenizer(
            normalized,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=False,
        )
        all_ids = list(encoding["input_ids"])
        all_offsets = [tuple(offset) for offset in encoding["offset_mapping"]]
        truncated = len(all_ids) > max_len
        input_ids = all_ids[:max_len]
        offsets = all_offsets[:max_len]
        token_lines = map_offsets_to_lines(normalized, offsets)

        raw_targets = row.get("targets")
        if raw_targets is None:
            try:
                raw_targets = [int(row[target_column])]
            except (KeyError, TypeError, ValueError):
                raw_targets = []
        targets = [int(target) for target in raw_targets if int(target) > 0]
        normalized_targets, dropped = map_targets_to_normalized(
            targets, line_map
        )
        visible_normalized_targets = [
            target
            for target in normalized_targets
            if target - 1 in token_lines
        ]
        visible_original_targets = [
            line_map[target - 1] for target in visible_normalized_targets
        ]
        target_index = (
            visible_normalized_targets[0] - 1
            if visible_normalized_targets
            else None
        )
        examples.append(
            LineExample(
                identifier=str(row.get("id", "")),
                split=str(row.get("split", "")),
                category=str(row.get("category", "")),
                input_ids=input_ids,
                attention_mask=[1] * len(input_ids),
                token_lines=token_lines,
                line_map=line_map,
                original_targets=targets,
                normalized_targets=normalized_targets,
                visible_original_targets=visible_original_targets,
                dropped_targets=dropped,
                window_dropped_targets=len(targets) - len(visible_normalized_targets),
                target_index=target_index,
                truncated=truncated,
            )
        )
    return examples


class LineDataset(Dataset):
    """Torch dataset over prepared localization examples."""

    def __init__(self, examples: Sequence[LineExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> LineExample:
        return self.examples[index]


def collate_examples(examples: Sequence[LineExample]) -> dict[str, torch.Tensor]:
    """Pad token sequences and line IDs for a training batch."""
    max_tokens = max(len(example.input_ids) for example in examples)
    input_ids = []
    attention_masks = []
    token_lines = []
    targets = []
    for example in examples:
        padding = max_tokens - len(example.input_ids)
        input_ids.append(example.input_ids + [0] * padding)
        attention_masks.append(example.attention_mask + [0] * padding)
        token_lines.append(example.token_lines + [-1] * padding)
        targets.append(
            example.target_index if example.target_index is not None else -100
        )
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "token_lines": torch.tensor(token_lines, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
    }


class TokenLineScorer(torch.nn.Module):
    """Mean-pool token states by line and score each represented line."""

    def __init__(self, encoder: torch.nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.line_classifier = torch.nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_lines: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return padded line scores and a boolean represented-line mask."""
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        valid_lines = token_lines >= 0
        max_lines = max(
            1,
            int(token_lines[valid_lines].max().item()) + 1
            if valid_lines.any()
            else 1,
        )
        batch_size, _token_count, hidden_size = hidden.shape
        sums = hidden.new_zeros((batch_size, max_lines, hidden_size))
        counts = hidden.new_zeros((batch_size, max_lines, 1))
        for batch_index in range(batch_size):
            valid = valid_lines[batch_index]
            if valid.any():
                line_ids = token_lines[batch_index, valid]
                sums[batch_index].index_add_(0, line_ids, hidden[batch_index, valid])
                counts[batch_index].index_add_(
                    0,
                    line_ids,
                    hidden.new_ones((int(valid.sum().item()), 1)),
                )
        line_mask = counts.squeeze(-1) > 0
        pooled = sums / counts.clamp_min(1.0)
        scores = self.line_classifier(pooled).squeeze(-1)
        scores = scores.masked_fill(~line_mask, torch.finfo(scores.dtype).min)
        return scores, line_mask


def _set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ranked_original_lines(
    scores: Sequence[float],
    line_mask: Sequence[bool],
    line_map: Sequence[int],
    top_k: int = 3,
) -> tuple[list[int], list[float]]:
    """Rank represented normalized lines and map them to original coordinates."""
    indices = [
        index for index, valid in enumerate(line_mask)
        if valid and index < len(line_map)
    ]
    indices.sort(key=lambda index: (-float(scores[index]), index))
    indices = indices[:top_k]
    return (
        [line_map[index] for index in indices],
        [float(scores[index]) for index in indices],
    )


def _predict(
    model: TokenLineScorer,
    examples: Sequence[LineExample],
    batch_size: int,
    device: torch.device,
) -> list[tuple[list[int], list[float]]]:
    """Return original-coordinate line rankings for examples in order."""
    model.eval()
    predictions: list[tuple[list[int], list[float]]] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch_examples = examples[start : start + batch_size]
            batch = collate_examples(batch_examples)
            scores, mask = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_lines=batch["token_lines"].to(device),
            )
            scores_array = scores.float().cpu().numpy()
            mask_array = mask.cpu().numpy()
            for index, example in enumerate(batch_examples):
                predictions.append(
                    _ranked_original_lines(
                        scores_array[index],
                        mask_array[index],
                        example.line_map,
                    )
                )
    return predictions


def _score_examples(
    examples: Sequence[LineExample],
    predictions: Sequence[tuple[list[int], list[float]]],
) -> dict[str, Any]:
    """Compute localization hit rates while treating unmapped targets as misses."""
    targets = [
        example.visible_original_targets
        for example in examples
    ]
    tolerances = [
        1 if example.category == "missing_reset" else 0
        for example in examples
    ]
    rankings = [prediction[0] for prediction in predictions]
    result = localization_metrics(
        targets,
        rankings,
        tolerances=tolerances,
    )
    result["dropped_targets"] = sum(
        example.dropped_targets + example.window_dropped_targets
        for example in examples
    )
    return result


def _predictions_frame(
    examples: Sequence[LineExample],
    predictions: Sequence[tuple[list[int], list[float]]],
) -> pd.DataFrame:
    """Build prediction rows with original line numbers and score lists."""
    rows = []
    for example, (lines, scores) in zip(examples, predictions):
        rows.append(
            {
                "id": example.identifier,
                "split": example.split,
                "true line": ";".join(map(str, example.original_targets)),
                "top-3 predicted lines": ";".join(map(str, lines)),
                "scores": ";".join(f"{score:.8g}" for score in scores),
                "category": example.category,
                "truncated": example.truncated,
                "dropped_target": bool(
                    example.original_targets
                    and not example.visible_original_targets
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def _save_checkpoint(
    model: TokenLineScorer,
    tokenizer: Any,
    checkpoint_dir: Path,
) -> None:
    """Save encoder, line scorer, and tokenizer for the best epoch."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(checkpoint_dir / "encoder")
    tokenizer.save_pretrained(checkpoint_dir / "encoder")
    torch.save(model.line_classifier.state_dict(), checkpoint_dir / "line_classifier.pt")


def _select_rows(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Take a deterministic subset of rows."""
    return frame if len(frame) <= limit else frame.sample(limit, random_state=seed)


def run_training(args: argparse.Namespace) -> Path:
    """Train with validation top-1 early stopping and write run outputs."""
    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = device.type == "cuda"
    frame = pd.read_csv(args.dataset, keep_default_na=False)
    required = {"id", "problem_id", "category", "line", "code", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing columns: " + ", ".join(sorted(missing)))
    train_frame = frame.loc[frame["split"] == "train"].copy()
    val_frame = frame.loc[frame["split"] == "val"].copy()
    test_frame = frame.loc[frame["split"] == "test"].copy()
    max_len = args.max_len
    epochs = args.epochs
    if args.smoke:
        max_len = 128
        epochs = 1
        train_frame = _select_rows(train_frame, 64, args.seed)
        val_frame = _select_rows(val_frame, 32, args.seed + 1)
    if args.limit_train is not None:
        train_frame = _select_rows(train_frame, args.limit_train, args.seed)
    if train_frame.empty or val_frame.empty or test_frame.empty:
        raise ValueError("train, val, and test splits must all be non-empty")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("fast tokenizer is required for offset mapping")
    encoder = AutoModel.from_pretrained(args.model)
    hidden_size = int(encoder.config.hidden_size)
    model = TokenLineScorer(encoder, hidden_size).to(device)
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()

    train_examples = prepare_line_examples(train_frame, tokenizer, max_len)
    val_examples = prepare_line_examples(val_frame, tokenizer, max_len)
    test_examples = prepare_line_examples(test_frame, tokenizer, max_len)
    dropped_train = sum(
        example.dropped_targets + example.window_dropped_targets
        for example in train_examples
    )
    train_examples = [
        example for example in train_examples if example.target_index is not None
    ]
    if not train_examples:
        raise ValueError("no training targets fit inside the token window")

    real_rows = prepare_real_rows(args.real_test) if args.real_test.is_file() else []
    real_frame = pd.DataFrame(
        [
            {
                "id": row["id"],
                "split": "real",
                "category": row["category"],
                "code": row["code"],
                "targets": row["raw_targets"],
            }
            for row in real_rows
        ]
    )
    real_examples = (
        prepare_line_examples(real_frame, tokenizer, max_len, target_column="line")
        if not real_frame.empty
        else []
    )

    train_loader = DataLoader(
        LineDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_examples,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    loss_function = torch.nn.CrossEntropyLoss()
    run_dir = args.output_dir / f"localizer_len{max_len}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoint-best"
    best_top1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience = 2
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_lines = batch["token_lines"].to(device)
            targets = batch["targets"].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=fp16,
            ):
                scores, _line_mask = model(input_ids, attention_mask, token_lines)
                loss = loss_function(scores, targets) / args.grad_accum
            scaler.scale(loss).backward()
            last_batch = batch_index + 1 == len(train_loader)
            if (batch_index + 1) % args.grad_accum == 0 or last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        val_predictions = _predict(model, val_examples, args.batch_size, device)
        val_metrics = _score_examples(val_examples, val_predictions)
        val_top1 = float(val_metrics["top1"] or 0.0)
        if val_top1 > best_top1:
            best_top1 = val_top1
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            _save_checkpoint(model, tokenizer, checkpoint_dir)
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(f"epoch={epoch + 1} val_top1={val_top1:.4f} best={best_top1:.4f}")
        if stale_epochs >= patience:
            break
    if best_state is None:
        raise RuntimeError("training ended without a best checkpoint")
    model.load_state_dict(best_state)

    val_predictions = _predict(model, val_examples, args.batch_size, device)
    test_predictions = _predict(model, test_examples, args.batch_size, device)
    real_predictions = _predict(model, real_examples, args.batch_size, device)

    real_all_metrics = _score_examples(real_examples, real_predictions)
    real_small_indices = [
        index for index, row in enumerate(real_rows)
        if row["n_changed_lines"] <= 3
    ]
    real_small_metrics = _score_examples(
        [real_examples[index] for index in real_small_indices],
        [real_predictions[index] for index in real_small_indices],
    )
    category_metrics: dict[str, Any] = {}
    for category in sorted({example.category for example in test_examples}):
        indices = [
            index for index, example in enumerate(test_examples)
            if example.category == category
        ]
        category_metrics[category] = _score_examples(
            [test_examples[index] for index in indices],
            [test_predictions[index] for index in indices],
        )

    metrics = {
        "model": args.model,
        "max_len": max_len,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_top1": best_top1,
        "train_rows": len(train_examples),
        "train_targets_skipped": dropped_train,
        "validation": _score_examples(val_examples, val_predictions),
        "synthetic_test": _score_examples(test_examples, test_predictions),
        "synthetic_test_by_category": category_metrics,
        "real_test_all": real_all_metrics,
        "real_test_changed_le_3": real_small_metrics,
        "real_test_rows": len(real_examples),
        "real_test_changed_le_3_rows": len(real_small_indices),
        "target_mapping": {
            "synthetic_validation_dropped": sum(
                example.dropped_targets + example.window_dropped_targets
                for example in val_examples
            ),
            "synthetic_test_dropped": sum(
                example.dropped_targets + example.window_dropped_targets
                for example in test_examples
            ),
            "real_test_dropped": sum(
                example.dropped_targets + example.window_dropped_targets
                for example in real_examples
            ),
        },
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    prediction_frames = [
        _predictions_frame(val_examples, val_predictions),
        _predictions_frame(test_examples, test_predictions),
    ]
    if real_examples:
        prediction_frames.append(_predictions_frame(real_examples, real_predictions))
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        run_dir / "predictions.csv",
        index=False,
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {run_dir / 'predictions.csv'}")
    return run_dir


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the localizer training CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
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
    """Parse options and start model training."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        parser.error("epochs, batch-size, and grad-accum must be positive")
    if args.lr <= 0 or args.max_len < 2:
        parser.error("lr must be positive and max-len must be at least 2")
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
