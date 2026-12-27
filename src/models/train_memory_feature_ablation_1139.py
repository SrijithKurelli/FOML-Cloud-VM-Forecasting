"""Controlled TCN input-feature ablation for cross-VM memory forecasting.

Run from the repository root:
    python src/models/train_memory_feature_ablation_1139.py

This experiment changes only the input feature set. The target is memory
usage alone, the TCN architecture/training recipe is fixed, the VM split and
saved evaluation windows are reused, and validation is used for early
stopping. The test cohort is evaluated only after each variant is trained.

Feature sets:
    memory_only          memory history only
    all_usage_features   CPU + memory + disk + network usage (six features)
    all_9_features       all usage features plus three capacity features

Primary comparisons:
    Paired VM-level bootstrap of nested macro-VM MAE contrasts:
      all usage features vs memory-only,
      all nine features vs usage-only,
      all nine features vs memory-only.
    The family contains 9 comparisons across the 3 horizons. Positive
    reduction means the richer-input TCN has lower MAE.

A --self-test option is provided for CI smoke testing without project data.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from encoder_architectures_1139 import TemporalResidualBlock


ROOT = Path.cwd()
DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
REFERENCE_TCN_METRICS_PATH = (
    ROOT / "results/metrics/cross_vm_tcn_per_vm_metrics_1139_v3.csv"
)

CHECKPOINT_DIR = ROOT / "checkpoints/memory_feature_ablation_1139"
METRICS_DIR = ROOT / "results/metrics"

FEATURE_SETS = {
    "memory_only": [1],
    "all_usage_features": [0, 1, 2, 3, 4, 5],
    "all_9_features": list(range(9)),
}
FEATURE_SET_DESCRIPTIONS = {
    "memory_only": "Memory history only (autoregressive input)",
    "all_usage_features": (
        "CPU, memory, disk and network usage; excludes capacity features"
    ),
    "all_9_features": (
        "All six usage features plus CPU and memory capacity information"
    ),
}

SEED = 42
LOOKBACK = 12
FORECAST_STEPS = 12
HORIZONS = [3, 6, 12]
TRAIN_STRIDE = 12
BATCH_SIZE = 512
MAX_EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
NUM_THREADS = 6
N_BOOTSTRAP = 50_000
EWMA_ALPHA = 0.3
DEVICE = torch.device("cpu")

MEMORY_FEATURE_NAME = "memory_usage_gb"
EXPECTED_DATA_SHAPE = (1139, 8640, 9)
EXPECTED_MASK_SHAPE = (2, 171, 3, 2592, 2)


class MemoryOnlyTCN(nn.Module):
    """TCN with a single memory target and a configurable input width."""

    def __init__(
        self,
        n_features: int,
        lookback: int = LOOKBACK,
        forecast_steps: int = FORECAST_STEPS,
        channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.encoder = nn.Sequential(
            TemporalResidualBlock(
                n_features, channels, kernel_size, 1, dropout
            ),
            TemporalResidualBlock(
                channels, channels, kernel_size, 2, dropout
            ),
            TemporalResidualBlock(
                channels, channels, kernel_size, 4, dropout
            ),
        )
        self.head = nn.Sequential(
            nn.Linear(channels, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, forecast_steps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Expected [batch,time,features], got {tuple(x.shape)}"
            )
        if x.shape[1] != self.lookback or x.shape[2] != self.n_features:
            raise ValueError(
                f"Expected [batch,{self.lookback},{self.n_features}], "
                f"got {tuple(x.shape)}"
            )
        encoded = self.encoder(x.transpose(1, 2))
        context = encoded[:, :, -1]
        return self.head(context)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate controlled TCN memory feature ablations."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a synthetic forward/backward smoke test without project files.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help=f"Maximum epochs per feature set (default: {MAX_EPOCHS}).",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=N_BOOTSTRAP,
        help=f"Paired VM bootstrap repetitions (default: {N_BOOTSTRAP}).",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(NUM_THREADS)


def self_test() -> None:
    """Exercise all three model input widths and one optimizer update."""
    seed_everything(SEED)
    for name, feature_indices in FEATURE_SETS.items():
        model = MemoryOnlyTCN(n_features=len(feature_indices)).to(DEVICE)
        x = torch.randn(4, LOOKBACK, len(feature_indices), device=DEVICE)
        target = torch.randn(4, FORECAST_STEPS, device=DEVICE)
        output = model(x)
        if output.shape != (4, FORECAST_STEPS):
            raise AssertionError(
                f"{name}: incorrect output shape {tuple(output.shape)}"
            )
        loss = nn.functional.smooth_l1_loss(output, target)
        loss.backward()
        if not torch.isfinite(loss):
            raise AssertionError(f"{name}: non-finite smoke-test loss")
        print(
            f"PASS {name:20s} input={tuple(x.shape)} "
            f"output={tuple(output.shape)}"
        )
        del model, x, target, output, loss
    print("Memory feature-ablation smoke test: PASSED")


def inverse_memory(
    scaled_values: np.ndarray,
    memory_index: int,
    medians: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    log_values = (
        scaled_values * float(scales[memory_index])
        + float(medians[memory_index])
    )
    return np.expm1(np.maximum(log_values, 0.0))


def calculate_ewma(histories_raw: np.ndarray) -> np.ndarray:
    """EWMA over the 12 observed memory values; last axis is time."""
    result = histories_raw[:, 0].astype(np.float64, copy=True)
    for step in range(1, histories_raw.shape[1]):
        result = (
            EWMA_ALPHA * histories_raw[:, step]
            + (1.0 - EWMA_ALPHA) * result
        )
    return result


def load_project_data() -> dict[str, Any]:
    for path in (
        DATA_PATH,
        SPLIT_PATH,
        WINDOW_PATH,
        REFERENCE_TCN_METRICS_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required project file not found: {path}\n"
                "Run this command from the project root and ensure the "
                "1139-VM processed data and evaluation-window files are present."
            )

    data_file = np.load(DATA_PATH, allow_pickle=True)
    X = data_file["data"].astype(np.float32, copy=True)
    vm_ids = data_file["vm_ids"].astype(str)
    feature_names = [str(value) for value in data_file["feature_names"]]
    data_file.close()

    with SPLIT_PATH.open(encoding="utf-8") as handle:
        split_config = json.load(handle)

    window_file = np.load(WINDOW_PATH, allow_pickle=True)
    valid_mask = window_file["valid_mask"]
    window_file.close()

    if X.shape != EXPECTED_DATA_SHAPE:
        raise ValueError(
            f"Expected data shape {EXPECTED_DATA_SHAPE}, got {X.shape}"
        )
    if valid_mask.shape != EXPECTED_MASK_SHAPE:
        raise ValueError(
            f"Expected evaluation mask {EXPECTED_MASK_SHAPE}, "
            f"got {valid_mask.shape}"
        )
    if len(vm_ids) != EXPECTED_DATA_SHAPE[0]:
        raise ValueError("VM ID count does not match the processed array.")
    if len(feature_names) != EXPECTED_DATA_SHAPE[2]:
        raise ValueError("Feature-name count does not match processed data.")
    if MEMORY_FEATURE_NAME not in feature_names:
        raise ValueError(
            f"Required target {MEMORY_FEATURE_NAME!r} missing from "
            f"features {feature_names}"
        )

    train_indices = [int(v) for v in split_config["train_indices"]]
    val_indices = [int(v) for v in split_config["validation_indices"]]
    test_indices = [int(v) for v in split_config["test_indices"]]

    if (len(train_indices), len(val_indices), len(test_indices)) != (
        797, 171, 171
    ):
        raise ValueError("Unexpected train/validation/test VM counts.")
    if (
        set(train_indices) & set(val_indices)
        or set(train_indices) & set(test_indices)
        or set(val_indices) & set(test_indices)
    ):
        raise ValueError("Train, validation, and test VM indices overlap.")

    if (
        [str(vm_ids[index]) for index in train_indices]
        != [str(value) for value in split_config["train_vm_ids"]]
        or [str(vm_ids[index]) for index in val_indices]
        != [str(value) for value in split_config["validation_vm_ids"]]
        or [str(vm_ids[index]) for index in test_indices]
        != [str(value) for value in split_config["test_vm_ids"]]
    ):
        raise ValueError(
            "Preprocessed VM order does not match the committed split's "
            "train/validation/test VM IDs."
        )

    train_end = int(split_config["train_target_range"][1])
    val_start, val_end = map(
        int, split_config["validation_target_range"]
    )
    test_start, test_end = map(
        int, split_config["test_target_range"]
    )
    if train_end != 6048 or (val_start, val_end) != (6048, 8640):
        raise ValueError("Unexpected training/validation time ranges.")
    if (test_start, test_end) != (6048, 8640):
        raise ValueError("Unexpected held-out test time range.")

    memory_index = feature_names.index(MEMORY_FEATURE_NAME)

    # Reproduce the exact robust-scaling procedure in
    # train_cross_vm_lstm_1139.py; the checkpoint is not required.
    # Fit only on training VMs and their first 70% of observations.
    np.maximum(X, 0.0, out=X)
    np.log1p(X, out=X)

    medians = np.zeros(X.shape[2], dtype=np.float32)
    scales = np.ones(X.shape[2], dtype=np.float32)
    for feature_index in range(X.shape[2]):
        fit_values = X[
            train_indices, :train_end, feature_index
        ].reshape(-1)
        fit_values = fit_values[np.isfinite(fit_values)]
        if len(fit_values) == 0:
            raise ValueError(
                f"No finite training values for feature "
                f"{feature_names[feature_index]}"
            )

        q25, median, q75 = np.quantile(
            fit_values, [0.25, 0.50, 0.75]
        )
        scale = float(q75 - q25)
        if scale < 1e-6:
            scale = float(np.std(fit_values))
        if scale < 1e-6:
            scale = 1.0

        medians[feature_index] = float(median)
        scales[feature_index] = scale
        X[:, :, feature_index] = (
            X[:, :, feature_index] - medians[feature_index]
        ) / scales[feature_index]

    if (
        not np.isfinite(medians).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("Recreated training-only scaler is invalid.")

    print("Recreated training-only robust scaler.")
    print("Feature medians:", medians)
    print("Feature IQR/std fallback scales:", scales)

    return {
        "X": X,
        "vm_ids": vm_ids,
        "feature_names": feature_names,
        "medians": medians,
        "scales": scales,
        "memory_index": memory_index,
        "valid_mask": valid_mask,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "test_start": test_start,
        "test_end": test_end,
        "split_config": split_config,
    }


def build_training_sequences(
    X: np.ndarray,
    vm_indices: list[int],
    train_end: int,
    memory_index: int,
    selected_features: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    input_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []

    origins = np.arange(
        LOOKBACK - 1,
        train_end - FORECAST_STEPS,
        TRAIN_STRIDE,
        dtype=np.int32,
    )
    history_offsets = np.arange(-LOOKBACK + 1, 1)
    future_offsets = np.arange(1, FORECAST_STEPS + 1)

    print("Candidate training origins per VM:", len(origins))
    for count, vm_index in enumerate(vm_indices, start=1):
        history_indices = origins[:, None] + history_offsets[None, :]
        future_indices = origins[:, None] + future_offsets[None, :]
        histories_all = X[vm_index, history_indices, :]
        targets = X[vm_index, future_indices, memory_index]

        # Use the same complete-history eligibility for every feature set.
        # This prevents the reduced-input models from being evaluated on an
        # easier or different set of training windows.
        keep = (
            np.isfinite(histories_all).all(axis=(1, 2))
            & np.isfinite(targets).all(axis=1)
        )
        if keep.any():
            selected_histories = histories_all[keep][:, :, selected_features]
            input_batches.append(
                np.ascontiguousarray(selected_histories, dtype=np.float32)
            )
            target_batches.append(
                np.ascontiguousarray(targets[keep], dtype=np.float32)
            )
        if count % 100 == 0 or count == len(vm_indices):
            print(f"Processed training VMs: {count}/{len(vm_indices)}")

    if not input_batches:
        raise RuntimeError("No valid training sequences were produced.")

    train_X = np.concatenate(input_batches, axis=0)
    train_y = np.concatenate(target_batches, axis=0)
    del input_batches, target_batches
    gc.collect()
    return train_X, train_y


def build_validation_monitor(
    X: np.ndarray,
    vm_indices: list[int],
    val_start: int,
    val_end: int,
    valid_mask: np.ndarray,
    memory_index: int,
    selected_features: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    lead_batches: list[np.ndarray] = []

    sample_positions = np.arange(0, val_end - val_start, 12, dtype=np.int32)
    history_offsets = np.arange(-LOOKBACK + 1, 1)

    for local_vm_index, vm_index in enumerate(vm_indices):
        for horizon_position, horizon in enumerate(HORIZONS):
            positions = sample_positions[
                valid_mask[
                    0, local_vm_index, horizon_position, sample_positions,
                    memory_index
                ]
            ]
            if len(positions) == 0:
                continue

            target_times = val_start + positions
            origins = target_times - horizon
            history_indices = origins[:, None] + history_offsets[None, :]
            histories_all = X[vm_index, history_indices, :]
            targets = X[vm_index, target_times, memory_index]

            if not np.isfinite(histories_all).all():
                raise ValueError(
                    f"Validation history contains missing features for "
                    f"VM index {vm_index}, horizon {horizon}."
                )
            if not np.isfinite(targets).all():
                raise ValueError(
                    f"Validation memory target is non-finite for "
                    f"VM index {vm_index}, horizon {horizon}."
                )

            input_batches.append(
                np.ascontiguousarray(
                    histories_all[:, :, selected_features], dtype=np.float32
                )
            )
            target_batches.append(
                np.ascontiguousarray(targets, dtype=np.float32)
            )
            lead_batches.append(
                np.full(len(targets), horizon - 1, dtype=np.int64)
            )

    if not input_batches:
        raise RuntimeError("No valid validation-monitor sequences were produced.")

    return (
        np.concatenate(input_batches, axis=0),
        np.concatenate(target_batches, axis=0),
        np.concatenate(lead_batches, axis=0),
    )


def train_one_feature_set(
    feature_set_name: str,
    selected_features: list[int],
    data: dict[str, Any],
    max_epochs: int,
) -> tuple[MemoryOnlyTCN, dict[str, Any]]:
    seed_everything(SEED)
    X = data["X"]
    memory_index = int(data["memory_index"])

    training_started = time.time()
    print("\n" + "=" * 78)
    print(f"TRAINING FEATURE SET: {feature_set_name}")
    print(FEATURE_SET_DESCRIPTIONS[feature_set_name])
    print("Input features:", [
        data["feature_names"][index] for index in selected_features
    ])
    print("=" * 78)

    train_X, train_y = build_training_sequences(
        X,
        data["train_indices"],
        int(data["train_end"]),
        memory_index,
        selected_features,
    )
    val_X, val_y, val_leads = build_validation_monitor(
        X,
        data["val_indices"],
        int(data["val_start"]),
        int(data["val_end"]),
        data["valid_mask"],
        memory_index,
        selected_features,
    )

    print("Training input:", train_X.shape)
    print("Training memory targets:", train_y.shape)
    print("Validation monitor:", val_X.shape)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_tensor_X = torch.from_numpy(val_X)
    val_tensor_y = torch.from_numpy(val_y)
    val_tensor_leads = torch.from_numpy(val_leads)

    model = MemoryOnlyTCN(
        n_features=len(selected_features),
        lookback=LOOKBACK,
        forecast_steps=FORECAST_STEPS,
        channels=64,
        kernel_size=3,
        dropout=0.1,
    ).to(DEVICE)
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improvement = 0

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.time()
        model.train()
        train_loss_sum = 0.0
        train_value_count = 0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_X)
            loss = nn.functional.smooth_l1_loss(prediction, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += float(loss.detach()) * batch_y.numel()
            train_value_count += batch_y.numel()

        model.eval()
        val_loss_sum = 0.0
        val_value_count = 0
        with torch.no_grad():
            for start in range(0, len(val_tensor_X), 1024):
                end = min(start + 1024, len(val_tensor_X))
                batch_X = val_tensor_X[start:end].to(DEVICE)
                batch_y = val_tensor_y[start:end].to(DEVICE)
                batch_leads = val_tensor_leads[start:end].to(DEVICE)
                output = model(batch_X)
                rows = torch.arange(len(batch_X), device=DEVICE)
                selected = output[rows, batch_leads]
                loss_sum = nn.functional.smooth_l1_loss(
                    selected, batch_y, reduction="sum"
                )
                val_loss_sum += float(loss_sum)
                val_value_count += batch_y.numel()

        if train_value_count == 0 or val_value_count == 0:
            raise RuntimeError("Training or validation contains no target values.")

        training_loss = train_loss_sum / train_value_count
        validation_loss = val_loss_sum / val_value_count
        scheduler.step(validation_loss)

        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"train={training_loss:.6f} | val={validation_loss:.6f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6f} | "
            f"time={time.time() - epoch_started:.1f}s"
        )

        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        if no_improvement >= PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError(f"{feature_set_name}: no best checkpoint produced.")

    model.load_state_dict(best_state)
    model.eval()
    training_seconds = time.time() - training_started

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{feature_set_name}_best.pt"
    torch.save(
        {
            "feature_set": feature_set_name,
            "selected_feature_indices": selected_features,
            "selected_feature_names": [
                data["feature_names"][index] for index in selected_features
            ],
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "training_seconds": training_seconds,
            "trainable_parameters": parameter_count,
            "seed": SEED,
            "lookback_steps": LOOKBACK,
            "forecast_steps": FORECAST_STEPS,
            "training_stride": TRAIN_STRIDE,
            "batch_size": BATCH_SIZE,
            "max_epochs": max_epochs,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "loss": "SmoothL1",
            "medians": data["medians"],
            "scales": data["scales"],
            "target": MEMORY_FEATURE_NAME,
        },
        checkpoint_path,
    )

    summary = {
        "feature_set": feature_set_name,
        "description": FEATURE_SET_DESCRIPTIONS[feature_set_name],
        "selected_feature_names": ";".join(
            data["feature_names"][index] for index in selected_features
        ),
        "input_feature_count": len(selected_features),
        "target": MEMORY_FEATURE_NAME,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "training_seconds": training_seconds,
        "trainable_parameters": parameter_count,
        "training_examples": len(train_X),
        "validation_monitor_examples": len(val_X),
        "seed": SEED,
        "checkpoint": str(checkpoint_path),
    }

    del train_X, train_y, val_X, val_y, val_leads
    del val_tensor_X, val_tensor_y, val_tensor_leads, loader
    gc.collect()

    return model, summary


def predict_memory_horizon(
    model: MemoryOnlyTCN,
    histories: np.ndarray,
    lead_index: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(histories), 1024):
            batch = torch.from_numpy(
                np.ascontiguousarray(
                    histories[start:start + 1024], dtype=np.float32
                )
            ).to(DEVICE)
            predictions.append(model(batch)[:, lead_index].cpu().numpy())
    if not predictions:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(predictions)


def evaluate_one_feature_set(
    feature_set_name: str,
    selected_features: list[int],
    model: MemoryOnlyTCN,
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    X = data["X"]
    vm_ids = data["vm_ids"]
    memory_index = int(data["memory_index"])
    medians = data["medians"]
    scales = data["scales"]
    valid_mask = data["valid_mask"]
    test_indices = data["test_indices"]
    test_start = int(data["test_start"])

    rows: list[dict[str, Any]] = []
    model.eval()

    for local_vm_index, vm_index in enumerate(test_indices):
        vm_id = str(vm_ids[vm_index])
        for horizon_position, horizon in enumerate(HORIZONS):
            positions = np.flatnonzero(
                valid_mask[
                    1, local_vm_index, horizon_position, :, memory_index
                ]
            )
            if len(positions) == 0:
                raise RuntimeError(
                    f"No valid test memory targets for VM {vm_id}, "
                    f"horizon {horizon * 5}m."
                )

            target_times = test_start + positions
            origins = target_times - horizon
            history_offsets = np.arange(-LOOKBACK + 1, 1)
            history_indices = origins[:, None] + history_offsets[None, :]
            histories_all = X[vm_index, history_indices, :]
            actual_scaled = X[vm_index, target_times, memory_index]

            # Keep the same common complete-feature windows for all variants.
            if not np.isfinite(histories_all).all():
                raise ValueError(
                    f"Test histories are not complete for VM {vm_id}, "
                    f"horizon {horizon * 5}m. Do not silently drop windows."
                )
            if not np.isfinite(actual_scaled).all():
                raise ValueError(
                    f"Test memory target is non-finite for VM {vm_id}."
                )

            histories = np.ascontiguousarray(
                histories_all[:, :, selected_features], dtype=np.float32
            )
            scaled_prediction = predict_memory_horizon(
                model, histories, horizon - 1
            )

            actual = inverse_memory(
                actual_scaled, memory_index, medians, scales
            )
            predicted = inverse_memory(
                scaled_prediction, memory_index, medians, scales
            )
            memory_history_scaled = histories_all[:, :, memory_index]
            memory_history_raw = inverse_memory(
                memory_history_scaled, memory_index, medians, scales
            )
            ewma = calculate_ewma(memory_history_raw)

            if not (
                np.isfinite(actual).all()
                and np.isfinite(predicted).all()
                and np.isfinite(ewma).all()
            ):
                raise RuntimeError(
                    f"Non-finite metrics input for VM {vm_id}."
                )

            model_errors = predicted - actual
            ewma_errors = ewma - actual
            model_mae = float(np.mean(np.abs(model_errors)))
            model_rmse = float(np.sqrt(np.mean(model_errors ** 2)))
            ewma_mae = float(np.mean(np.abs(ewma_errors)))

            rows.append({
                "feature_set": feature_set_name,
                "horizon_minutes": horizon * 5,
                "vm_id": vm_id,
                "samples": len(actual),
                "MAE_GB": model_mae,
                "RMSE_GB": model_rmse,
                "EWMA_MAE_GB": ewma_mae,
                "improvement_vs_EWMA_pct": (
                    100.0 * (ewma_mae - model_mae) / ewma_mae
                    if ewma_mae > 1e-12 else np.nan
                ),
            })

        print(
            f"Evaluated {feature_set_name}: "
            f"test VM {local_vm_index + 1}/{len(test_indices)} ({vm_id})"
        )

    return rows



def validate_against_existing_tcn(
    per_vm: pd.DataFrame,
) -> None:
    """Prove identical test windows and EWMA baseline to the existing TCN run."""
    reference = pd.read_csv(
        REFERENCE_TCN_METRICS_PATH,
        dtype={"vm_id": str},
    )
    reference = reference[
        (reference["split"] == "test")
        & (reference["target"] == MEMORY_FEATURE_NAME)
        & (reference["horizon_minutes"].isin([15, 30, 60]))
    ].copy()

    if reference.duplicated(["horizon_minutes", "vm_id"]).any():
        raise ValueError("Existing TCN reference metrics have duplicate test rows.")
    if len(reference) != 171 * 3:
        raise ValueError(
            f"Expected 513 existing TCN test reference rows; found {len(reference)}."
        )

    reference = reference.set_index(
        ["horizon_minutes", "vm_id"]
    ).sort_index()
    for feature_set_name in FEATURE_SETS:
        current = per_vm[
            per_vm["feature_set"] == feature_set_name
        ].set_index(
            ["horizon_minutes", "vm_id"]
        ).sort_index()

        if not current.index.equals(reference.index):
            raise ValueError(
                f"{feature_set_name}: test VM/horizon keys differ from "
                "the existing TCN evaluation."
            )

        current_samples = current["samples"].to_numpy(dtype=np.int64)
        reference_samples = reference["samples"].to_numpy(dtype=np.int64)
        if not np.array_equal(current_samples, reference_samples):
            raise ValueError(
                f"{feature_set_name}: test target counts differ from "
                "the existing TCN evaluation."
            )

        current_ewma = current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
        reference_ewma = reference["baseline_MAE"].to_numpy(dtype=np.float64)
        if not np.allclose(
            current_ewma,
            reference_ewma,
            rtol=1e-5,
            atol=1e-6,
        ):
            max_difference = float(np.max(np.abs(current_ewma - reference_ewma)))
            raise ValueError(
                f"{feature_set_name}: EWMA baseline differs from the "
                f"existing TCN evaluation (max abs difference "
                f"{max_difference:.8g})."
            )

    print(
        "Reference alignment check: PASSED — all feature sets match the "
        "existing TCN test VM/horizon keys, sample counts, and EWMA MAEs."
    )

def run_paired_bootstrap(
    per_vm: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    # Three nested contrasts answer two questions:
    # 1) Do other usage signals improve over memory history alone?
    # 2) Do capacity features add value beyond resource usage?
    # The direct full-vs-memory contrast is also retained.
    comparisons = [
        ("all_usage_features", "memory_only"),
        ("all_9_features", "all_usage_features"),
        ("all_9_features", "memory_only"),
    ]
    family_size = len(comparisons) * len(HORIZONS)
    tail_probability = 0.05 / (2.0 * family_size)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, Any]] = []

    for horizon_minutes in (15, 30, 60):
        horizon_data = per_vm[
            per_vm["horizon_minutes"] == horizon_minutes
        ]
        pivot = horizon_data.pivot(
            index="vm_id", columns="feature_set", values="MAE_GB"
        )
        expected_columns = set(FEATURE_SETS)
        if set(pivot.columns) != expected_columns:
            raise ValueError(
                f"Feature-set result mismatch at {horizon_minutes}m: "
                f"{set(pivot.columns)}"
            )
        if len(pivot) != 171 or pivot.isna().any().any():
            raise ValueError(
                f"Expected complete results for 171 VMs at "
                f"{horizon_minutes}m; got {len(pivot)}."
            )

        for richer_set, simpler_set in comparisons:
            richer_mae = pivot[richer_set].to_numpy(dtype=np.float64)
            simpler_mae = pivot[simpler_set].to_numpy(dtype=np.float64)
            # Positive means the richer-input model has lower per-VM MAE.
            differences = simpler_mae - richer_mae
            indices = rng.integers(
                0,
                len(differences),
                size=(n_bootstrap, len(differences)),
                dtype=np.int16,
            )
            bootstrap_means = differences[indices].mean(axis=1)
            ci_lower, ci_upper = np.percentile(
                bootstrap_means,
                [
                    100.0 * tail_probability,
                    100.0 * (1.0 - tail_probability),
                ],
            )

            mean_reduction = float(differences.mean())
            simpler_mean_mae = float(simpler_mae.mean())
            improvement_pct = (
                100.0 * mean_reduction / simpler_mean_mae
                if simpler_mean_mae > 1e-12 else np.nan
            )

            if ci_lower > 0:
                direction = f"{richer_set}_better"
            elif ci_upper < 0:
                direction = f"{simpler_set}_better"
            else:
                direction = "no_significant_difference"

            rows.append({
                "comparison": f"{richer_set}_vs_{simpler_set}",
                "richer_feature_set": richer_set,
                "simpler_feature_set": simpler_set,
                "horizon_minutes": horizon_minutes,
                "test_vms": len(differences),
                "bootstrap_repetitions": n_bootstrap,
                "family_comparisons": family_size,
                "simpler_macro_VM_MAE_GB": simpler_mean_mae,
                "richer_macro_VM_MAE_GB": float(richer_mae.mean()),
                "richer_absolute_MAE_reduction_GB": mean_reduction,
                "richer_improvement_vs_simpler_pct": improvement_pct,
                "VMs_where_richer_set_is_better_pct": float(
                    100.0 * np.mean(differences > 0)
                ),
                "bonferroni_CI_lower_reduction_GB": float(ci_lower),
                "bonferroni_CI_upper_reduction_GB": float(ci_upper),
                "significant_after_correction": bool(
                    ci_lower > 0 or ci_upper < 0
                ),
                "significance_direction": direction,
            })

    return pd.DataFrame(rows)

def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.epochs < 1 or args.epochs > 100:
        raise ValueError("--epochs must be between 1 and 100.")
    if args.bootstrap_reps < 1_000:
        raise ValueError("--bootstrap-reps must be at least 1000.")

    seed_everything(SEED)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_project_data()

    print("=" * 78)
    print("CROSS-VM MEMORY FEATURE ABLATION")
    print("=" * 78)
    print("Dataset:", EXPECTED_DATA_SHAPE)
    print("Train / validation / test VMs: 797 / 171 / 171")
    print("Target:", MEMORY_FEATURE_NAME)
    print("Forecast horizons (minutes):", [h * 5 for h in HORIZONS])
    print("Lookback: 12 five-minute observations (60 minutes)")
    print("Training stride:", TRAIN_STRIDE)
    print("Scaler: recreated from training VMs/first 70% using LSTM procedure")
    print("Evaluation: identical saved target-valid test windows")
    print("Bootstrap unit: VM; corrections: Bonferroni across 9 comparisons")

    all_per_vm_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []

    for feature_set_name, selected_features in FEATURE_SETS.items():
        model, training_summary = train_one_feature_set(
            feature_set_name,
            selected_features,
            data,
            args.epochs,
        )
        training_rows.append(training_summary)

        test_rows = evaluate_one_feature_set(
            feature_set_name,
            selected_features,
            model,
            data,
        )
        all_per_vm_rows.extend(test_rows)

        del model
        gc.collect()

    per_vm = pd.DataFrame(all_per_vm_rows)
    expected_rows = 3 * 3 * 171
    if len(per_vm) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} per-VM rows, found {len(per_vm)}."
        )
    if per_vm.duplicated(["feature_set", "horizon_minutes", "vm_id"]).any():
        raise RuntimeError("Duplicate feature-set/VM/horizon rows detected.")

    # Ensure every feature set uses exactly the same target sample counts.
    sample_pivot = per_vm.pivot(
        index=["horizon_minutes", "vm_id"],
        columns="feature_set",
        values="samples",
    )
    if sample_pivot.isna().any().any():
        raise RuntimeError("Feature sets do not share identical test VM rows.")
    if not (sample_pivot.nunique(axis=1) == 1).all():
        raise RuntimeError("Feature sets were evaluated on different windows.")

    validate_against_existing_tcn(per_vm)

    per_vm_path = (
        METRICS_DIR / "memory_feature_ablation_per_vm_1139_v1.csv"
    )
    training_path = (
        METRICS_DIR / "memory_feature_ablation_training_1139_v1.csv"
    )
    bootstrap_path = (
        METRICS_DIR / "memory_feature_ablation_bootstrap_1139_v1.csv"
    )
    per_vm.to_csv(per_vm_path, index=False)
    pd.DataFrame(training_rows).to_csv(training_path, index=False)

    bootstrap = run_paired_bootstrap(per_vm, args.bootstrap_reps)
    bootstrap.to_csv(bootstrap_path, index=False)

    summary = (
        per_vm.groupby(["feature_set", "horizon_minutes"], as_index=False)
        .agg(
            pooled_samples=("samples", "sum"),
            macro_VM_MAE_GB=("MAE_GB", "mean"),
            macro_VM_RMSE_GB=("RMSE_GB", "mean"),
            macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
            median_per_VM_improvement_vs_EWMA_pct=(
                "improvement_vs_EWMA_pct", "median"
            ),
        )
    )
    summary["macro_MAE_improvement_vs_EWMA_pct"] = (
        100.0
        * (summary["macro_EWMA_MAE_GB"] - summary["macro_VM_MAE_GB"])
        / summary["macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )

    summary_path = (
        METRICS_DIR / "memory_feature_ablation_summary_1139_v1.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("HELD-OUT TEST RESULTS — MACRO VM METRICS")
    print("=" * 78)
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\n" + "=" * 78)
    print("PAIRED VM-LEVEL BOOTSTRAP — NESTED FEATURE-SET COMPARISONS")
    print("=" * 78)
    for row in bootstrap.to_dict(orient="records"):
        print(
            f"{row['richer_feature_set']:20s} vs "
            f"{row['simpler_feature_set']:20s} "
            f"{row['horizon_minutes']:2d}m | "
            f"MAE reduction={row['richer_absolute_MAE_reduction_GB']:+.5f} GB | "
            f"corrected CI=[{row['bonferroni_CI_lower_reduction_GB']:+.5f}, "
            f"{row['bonferroni_CI_upper_reduction_GB']:+.5f}] GB | "
            f"richer wins={row['VMs_where_richer_set_is_better_pct']:.1f}% | "
            f"{row['significance_direction']}"
        )

    archive_path = (
        METRICS_DIR / "memory_feature_ablation_results_1139_v1.zip"
    )
    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for result_path in (
            per_vm_path,
            summary_path,
            training_path,
            bootstrap_path,
        ):
            archive.write(result_path, arcname=result_path.name)

    print("\nSaved:")
    print("Per-VM metrics:", per_vm_path)
    print("Summary metrics:", summary_path)
    print("Training details:", training_path)
    print("Bootstrap comparisons:", bootstrap_path)
    print("Combined results ZIP:", archive_path)
    print(
        "\nInterpretation: a positive all-9 reduction means the full "
        "multivariate TCN has lower macro-VM MAE than the reduced-input "
        "variant. Confidence intervals resample VMs, not overlapping "
        "forecast windows. Validation controls early stopping; test results "
        "must not be used to alter feature sets or hyperparameters."
    )


if __name__ == "__main__":
    main()
