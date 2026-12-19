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
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from src.external.build_bugnet_loc import normalize_problem_id
from src.localization import (
    DATASET_PATH,
    REAL_TEST_PATH,
    extract_real_changed_lines,
    localization_metrics,
    map_targets_to_normalized,
    prepare_real_rows,
    real_target_subset_indices,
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
    target_indices: list[int]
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
        if (
            raw_targets is not None
            and np.isscalar(raw_targets)
            and pd.isna(raw_targets)
        ):
            raw_targets = None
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
                target_indices=[
                    target - 1 for target in visible_normalized_targets
                ],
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
    max_lines = max(
        1,
        max(
            (
                max((line for line in example.token_lines if line >= 0), default=-1)
                + 1
            )
            for example in examples
        ),
    )
    target_mask = torch.zeros(
        (len(examples), max_lines),
        dtype=torch.bool,
    )
    for batch_index, example in enumerate(examples):
        padding = max_tokens - len(example.input_ids)
        input_ids.append(example.input_ids + [0] * padding)
        attention_masks.append(example.attention_mask + [0] * padding)
        token_lines.append(example.token_lines + [-1] * padding)
        targets.append(
            example.target_index if example.target_index is not None else -100
        )
        for target in example.target_indices:
            if target < max_lines:
                target_mask[batch_index, target] = True
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "token_lines": torch.tensor(token_lines, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_mask": target_mask,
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


def apply_extra_pair_guards(
    extra_frame: pd.DataFrame,
    frozen_splits: dict[str, Any],
    real_test_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop synthetic validation/test and near-duplicate real-test extra pairs."""
    required = {"problem_id", "fail_code", "pass_code", "split", "target_lines"}
    missing = required - set(extra_frame.columns)
    if missing:
        raise ValueError(
            "extra-pair CSV is missing columns: " + ", ".join(sorted(missing))
        )
    real_required = {"problem_id", "fail_code", "pass_code"}
    real_missing = real_required - set(real_test_frame.columns)
    if real_missing:
        raise ValueError(
            "real-test CSV is missing columns: " + ", ".join(sorted(real_missing))
        )

    guarded = extra_frame.copy()
    guarded["problem_id"] = guarded["problem_id"].map(normalize_problem_id)
    if guarded["problem_id"].eq("").any():
        raise ValueError("extra-pair CSV contains an empty problem_id")
    guarded["fail_code"] = guarded["fail_code"].map(
        lambda code: normalize_code(str(code))[0]
    )
    guarded["pass_code"] = guarded["pass_code"].map(
        lambda code: normalize_code(str(code))[0]
    )

    blocked_ids = {
        normalize_problem_id(problem_id)
        for split in ("val", "test")
        for problem_id in frozen_splits.get(split, [])
    }
    before_ids = len(guarded)
    guarded = guarded.loc[
        ~guarded["problem_id"].isin(blocked_ids)
    ].copy()
    blocked_count = before_ids - len(guarded)

    real_codes = [
        normalize_code(str(code))[0]
        for field in ("fail_code", "pass_code")
        for code in real_test_frame[field].tolist()
        if str(code).strip()
    ]
    tfidf_count = 0
    if not guarded.empty and real_codes:
        codes = guarded["fail_code"].tolist()
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
        )
        vectors = vectorizer.fit_transform(codes + real_codes)
        extra_vectors = vectors[: len(codes)]
        real_vectors = vectors[len(codes) :]
        max_similarities = (extra_vectors @ real_vectors.T).max(axis=1).toarray().ravel()
        near_duplicate = max_similarities > 0.90
        tfidf_count = int(near_duplicate.sum())
        guarded = guarded.loc[~near_duplicate].copy()

    real_problem_ids = {
        normalize_problem_id(problem_id)
        for problem_id in real_test_frame["problem_id"]
    }
    remaining_real_ids = int(guarded["problem_id"].isin(real_problem_ids).sum())
    counts = {
        "input": len(extra_frame),
        "synthetic_val_test": blocked_count,
        "real_code_tfidf": tfidf_count,
        "real_problem_id_remaining": remaining_real_ids,
        "remaining": len(guarded),
    }
    print("Extra-pair leakage guards:")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    if remaining_real_ids:
        overlap = sorted(
            set(guarded.loc[
                guarded["problem_id"].isin(real_problem_ids), "problem_id"
            ])
        )
        raise AssertionError(
            "extra pairs still contain real-test problem_id values: "
            + ", ".join(overlap)
        )
    return guarded.reset_index(drop=True), counts


def extra_pairs_to_examples_frame(extra_frame: pd.DataFrame) -> pd.DataFrame:
    """Adapt normalized BugNet rows to the localizer's common frame schema."""
    examples = []
    for index, row in extra_frame.reset_index(drop=True).iterrows():
        target_lines = [
            int(value)
            for value in str(row["target_lines"]).split(";")
            if value.strip()
        ]
        examples.append(
            {
                "id": f"bugnet_{index:05d}",
                "problem_id": normalize_problem_id(row["problem_id"]),
                "split": str(row["split"]),
                "category": "bugnet",
                "code": str(row["fail_code"]),
                "targets": target_lines,
            }
        )
    return pd.DataFrame.from_records(
        examples,
        columns=("id", "problem_id", "split", "category", "code", "targets"),
    )


def mix_training_frames(
    synthetic_train: pd.DataFrame,
    extra_train: pd.DataFrame,
    real_only: bool = False,
    extra_repeat: int = 1,
) -> pd.DataFrame:
    """Mix synthetic training rows with N copies of each extra training pair."""
    if extra_repeat < 1:
        raise ValueError("extra_repeat must be positive")
    repeated_extra = pd.concat(
        [extra_train] * extra_repeat,
        ignore_index=True,
    ) if not extra_train.empty else extra_train.copy()
    if real_only:
        return repeated_extra.reset_index(drop=True)
    if repeated_extra.empty:
        return synthetic_train.reset_index(drop=True)
    return pd.concat(
        [synthetic_train, repeated_extra],
        ignore_index=True,
    )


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

    guard_counts: dict[str, int] | None = None
    extra_train_frame = pd.DataFrame()
    extra_val_frame = pd.DataFrame()
    if args.extra_train is not None:
        if not args.frozen_splits.is_file():
            raise FileNotFoundError(
                f"frozen split assignments not found: {args.frozen_splits}"
            )
        if not args.real_test.is_file():
            raise FileNotFoundError(
                f"real-test CSV not found for leakage guards: {args.real_test}"
            )
        extra_source = pd.read_csv(args.extra_train, keep_default_na=False)
        frozen_splits = json.loads(
            args.frozen_splits.read_text(encoding="utf-8")
        )
        real_test_frame = pd.read_csv(args.real_test, keep_default_na=False)
        guarded_extra, guard_counts = apply_extra_pair_guards(
            extra_source,
            frozen_splits,
            real_test_frame,
        )
        invalid_extra_splits = set(guarded_extra["split"]) - {"train", "val"}
        if invalid_extra_splits:
            raise ValueError(
                "extra-pair split values must be train or val: "
                + ", ".join(sorted(invalid_extra_splits))
            )
        split_counts = guarded_extra.groupby("problem_id")["split"].nunique()
        if (split_counts > 1).any():
            raise ValueError("extra-pair problem_id values cross train/val splits")
        extra_example_frame = extra_pairs_to_examples_frame(guarded_extra)
        extra_train_frame = extra_example_frame.loc[
            extra_example_frame["split"] == "train"
        ].copy()
        extra_val_frame = extra_example_frame.loc[
            extra_example_frame["split"] == "val"
        ].copy()
        if args.smoke:
            extra_train_frame = _select_rows(
                extra_train_frame, 64, args.seed + 2
            )
            extra_val_frame = _select_rows(
                extra_val_frame, 32, args.seed + 3
            )
        extra_val_frame["split"] = "extra_val"
        train_frame = mix_training_frames(
            train_frame,
            extra_train_frame,
            real_only=args.real_only,
            extra_repeat=args.extra_repeat,
        )
    elif args.real_only:
        raise ValueError("--real-only requires --extra-train")

    if args.limit_train is not None:
        train_frame = _select_rows(train_frame, args.limit_train, args.seed)
    if train_frame.empty or val_frame.empty or test_frame.empty:
        raise ValueError("train, synthetic val, and test splits must all be non-empty")
    if args.extra_train is not None and extra_val_frame.empty:
        raise ValueError("no guarded extra-pair validation rows remain")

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
    extra_val_examples = (
        prepare_line_examples(extra_val_frame, tokenizer, max_len)
        if not extra_val_frame.empty
        else []
    )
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
    run_name = f"_{args.run_name.strip()}" if args.run_name.strip() else ""
    run_dir = args.output_dir / (
        f"localizer{run_name}_len{max_len}_seed{args.seed}"
    )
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
            target_mask = batch["target_mask"].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=fp16,
            ):
                scores, _line_mask = model(input_ids, attention_mask, token_lines)
                log_probabilities = torch.log_softmax(scores, dim=-1)
                positive_log_probabilities = log_probabilities.masked_fill(
                    ~target_mask,
                    torch.finfo(log_probabilities.dtype).min,
                )
                loss = (
                    -torch.logsumexp(positive_log_probabilities, dim=-1).mean()
                    / args.grad_accum
                )
            scaler.scale(loss).backward()
            last_batch = batch_index + 1 == len(train_loader)
            if (batch_index + 1) % args.grad_accum == 0 or last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        monitor_examples = extra_val_examples or val_examples
        monitor_name = "real_pair_val" if extra_val_examples else "val"
        monitor_predictions = _predict(
            model, monitor_examples, args.batch_size, device
        )
        val_metrics = _score_examples(monitor_examples, monitor_predictions)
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
        print(
            f"epoch={epoch + 1} {monitor_name}_top1={val_top1:.4f} "
            f"best={best_top1:.4f}"
        )
        if stale_epochs >= patience:
            break
    if best_state is None:
        raise RuntimeError("training ended without a best checkpoint")
    model.load_state_dict(best_state)

    val_predictions = _predict(model, val_examples, args.batch_size, device)
    test_predictions = _predict(model, test_examples, args.batch_size, device)
    real_predictions = _predict(model, real_examples, args.batch_size, device)
    extra_val_predictions = _predict(
        model, extra_val_examples, args.batch_size, device
    )

    real_all_metrics = _score_examples(real_examples, real_predictions)
    real_small_indices = real_target_subset_indices(real_rows)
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
        "early_stopping_validation": (
            "real_pair_validation" if args.extra_train is not None else "validation"
        ),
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
    if args.extra_train is not None:
        metrics.update(
            {
                "real_pair_validation": _score_examples(
                    extra_val_examples, extra_val_predictions
                ),
                "extra_pairs_after_guards": guard_counts["remaining"],
                "extra_train_rows_used": len(
                    [
                        example
                        for example in train_examples
                        if example.identifier.startswith("bugnet_")
                    ]
                ),
                "extra_pair_guard_counts": guard_counts,
            }
        )
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    prediction_frames = [
        _predictions_frame(val_examples, val_predictions),
        _predictions_frame(test_examples, test_predictions),
    ]
    if extra_val_examples:
        prediction_frames.append(
            _predictions_frame(extra_val_examples, extra_val_predictions)
        )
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
    parser.add_argument("--extra-train", type=Path)
    parser.add_argument("--real-only", action="store_true")
    parser.add_argument("--extra-repeat", type=int, default=1)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--real-test", type=Path, default=REAL_TEST_PATH)
    parser.add_argument(
        "--frozen-splits",
        type=Path,
        default=Path("data/splits_frozen.json"),
    )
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
    if args.extra_repeat < 1:
        parser.error("extra-repeat must be positive")
    if args.real_only and args.extra_train is None:
        parser.error("--real-only requires --extra-train")
    if "/" in args.run_name or "\\" in args.run_name:
        parser.error("--run-name must be a suffix, not a path")
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
