"""Leakage-safe historical-context ablation for memory-demand TCN.

Compares 30-minute, 1-hour and 2-hour histories using the six usage features
and a memory-only target. All variants use identical train/validation target
windows: eligibility is defined using the maximum 2-hour history and then
each model receives only its configured trailing context.

All three contexts are selected on validation VMs. Only the validation-
selected context is evaluated on the untouched test VMs. Thus test results
are not used to choose the context length.

Run from the repository root:
    python src/models/train_memory_context_ablation_1139.py --self-test
    python src/models/train_memory_context_ablation_1139.py
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import train_memory_feature_ablation_1139 as ablation


ROOT = Path.cwd()
METRICS_DIR = ROOT / "results/metrics"

FEATURE_SET_NAME = "all_usage_features"
SELECTED_FEATURES = ablation.FEATURE_SETS[FEATURE_SET_NAME]
CONTEXT_STEPS = (6, 12, 24)
CONTEXT_MINUTES = {6: 30, 12: 60, 24: 120}
MAX_CONTEXT_STEPS = max(CONTEXT_STEPS)
SEED = 42
HORIZONS_MINUTES = (15, 30, 60)
BOOTSTRAP_REPETITIONS = 50_000
BOOTSTRAP_SEED = 20261124
BOOTSTRAP_CHUNK_SIZE = 500
DEVICE = torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a memory TCN historical context on validation data, "
            "then evaluate only that context on held-out test VMs."
        )
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=ablation.MAX_EPOCHS)
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=BOOTSTRAP_REPETITIONS,
    )
    return parser.parse_args()


def paired_vm_bootstrap(
    differences: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
    family_size: int,
) -> tuple[float, float]:
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError("Expected one paired difference per VM.")
    if not np.isfinite(differences).all():
        raise ValueError("Bootstrap input contains non-finite values.")
    if n_bootstrap < 1000 or family_size < 1:
        raise ValueError("Invalid bootstrap repetition or family size.")

    rng = np.random.default_rng(random_seed)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, BOOTSTRAP_CHUNK_SIZE):
        stop = min(start + BOOTSTRAP_CHUNK_SIZE, n_bootstrap)
        indices = rng.integers(
            0, len(differences), size=(stop - start, len(differences))
        )
        samples[start:stop] = differences[indices].mean(axis=1)

    tail = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        samples, [100.0 * tail, 100.0 * (1.0 - tail)]
    )
    return float(lower), float(upper)


def self_test() -> None:
    synthetic = np.array(
        [0.010, 0.012, 0.009, 0.011, 0.008, 0.013, 0.010, 0.009]
    )
    lower, upper = paired_vm_bootstrap(
        synthetic, n_bootstrap=2000, random_seed=123, family_size=6
    )
    if not np.isfinite([lower, upper]).all() or lower >= upper or lower <= 0:
        raise AssertionError("Synthetic paired bootstrap test failed.")
    if CONTEXT_STEPS != (6, 12, 24):
        raise AssertionError("Unexpected historical-context configuration.")
    print("PASS context-length configuration")
    print("PASS paired VM bootstrap and corrected interval")
    print("Memory context-ablation self-test: PASSED")


def history_indices(origins: np.ndarray, context_steps: int) -> np.ndarray:
    offsets = np.arange(-context_steps + 1, 1, dtype=np.int32)
    return origins[:, None] + offsets[None, :]


def build_training_sequences_common(
    data: dict[str, Any],
    context_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Use identical training origins eligible for the maximum context."""
    X = data["X"]
    memory_index = int(data["memory_index"])
    origins = np.arange(
        MAX_CONTEXT_STEPS - 1,
        int(data["train_end"]) - ablation.FORECAST_STEPS,
        ablation.TRAIN_STRIDE,
        dtype=np.int32,
    )
    future_offsets = np.arange(
        1, ablation.FORECAST_STEPS + 1, dtype=np.int32
    )
    input_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []

    max_indices = history_indices(origins, MAX_CONTEXT_STEPS)
    model_indices = history_indices(origins, context_steps)
    future_indices = origins[:, None] + future_offsets[None, :]

    for vm_number, vm_index in enumerate(data["train_indices"], start=1):
        full_histories = X[vm_index, max_indices, :]
        model_histories = X[vm_index, model_indices, :]
        targets = X[vm_index, future_indices, memory_index]

        keep = (
            np.isfinite(full_histories).all(axis=(1, 2))
            & np.isfinite(targets).all(axis=1)
        )
        if keep.any():
            input_batches.append(
                np.ascontiguousarray(
                    model_histories[keep][:, :, SELECTED_FEATURES],
                    dtype=np.float32,
                )
            )
            target_batches.append(
                np.ascontiguousarray(targets[keep], dtype=np.float32)
            )
        if vm_number % 100 == 0 or vm_number == len(data["train_indices"]):
            print(
                f"Prepared training VMs for {context_steps}-step context: "
                f"{vm_number}/{len(data['train_indices'])}"
            )

    if not input_batches:
        raise RuntimeError("No common eligible training sequences.")
    return np.concatenate(input_batches), np.concatenate(target_batches)


def build_validation_monitor_common(
    data: dict[str, Any],
    context_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse identical validation target positions and maximum-context filter."""
    X = data["X"]
    memory_index = int(data["memory_index"])
    val_start = int(data["val_start"])
    val_end = int(data["val_end"])
    valid_mask = data["valid_mask"]

    sample_positions = np.arange(0, val_end - val_start, 12, dtype=np.int32)
    input_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    lead_batches: list[np.ndarray] = []

    for local_vm_index, vm_index in enumerate(data["val_indices"]):
        for horizon_position, horizon in enumerate(ablation.HORIZONS):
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
            max_histories = X[
                vm_index, history_indices(origins, MAX_CONTEXT_STEPS), :
            ]
            model_histories = X[
                vm_index, history_indices(origins, context_steps), :
            ]
            targets = X[vm_index, target_times, memory_index]
            keep = (
                np.isfinite(max_histories).all(axis=(1, 2))
                & np.isfinite(targets)
            )
            if keep.any():
                input_batches.append(
                    np.ascontiguousarray(
                        model_histories[keep][:, :, SELECTED_FEATURES],
                        dtype=np.float32,
                    )
                )
                target_batches.append(
                    np.ascontiguousarray(targets[keep], dtype=np.float32)
                )
                lead_batches.append(
                    np.full(
                        int(keep.sum()), horizon - 1, dtype=np.int64
                    )
                )

    if not input_batches:
        raise RuntimeError("No common eligible validation monitor sequences.")
    return (
        np.concatenate(input_batches),
        np.concatenate(target_batches),
        np.concatenate(lead_batches),
    )


def train_context_model(
    data: dict[str, Any],
    context_steps: int,
    epochs: int,
) -> tuple[nn.Module, dict[str, Any]]:
    ablation.seed_everything(SEED)
    started = time.time()
    print("\n" + "=" * 78)
    print(
        f"TRAINING MEMORY TCN — {CONTEXT_MINUTES[context_steps]} MINUTE HISTORY"
    )
    print(
        "Input features:",
        [data["feature_names"][i] for i in SELECTED_FEATURES],
    )

    train_X, train_y = build_training_sequences_common(data, context_steps)
    val_X, val_y, val_leads = build_validation_monitor_common(
        data, context_steps
    )
    print("Training input:", train_X.shape)
    print("Training targets:", train_y.shape)
    print("Validation monitor:", val_X.shape)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)),
        batch_size=ablation.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_tensor_X = torch.from_numpy(val_X)
    val_tensor_y = torch.from_numpy(val_y)
    val_tensor_leads = torch.from_numpy(val_leads)

    model = ablation.MemoryOnlyTCN(
        n_features=len(SELECTED_FEATURES),
        lookback=context_steps,
        forecast_steps=ablation.FORECAST_STEPS,
        channels=64,
        kernel_size=3,
        dropout=0.1,
    ).to(DEVICE)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ablation.LEARNING_RATE,
        weight_decay=ablation.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improvement = 0

    for epoch in range(1, epochs + 1):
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
            f"Epoch {epoch:02d}/{epochs} | "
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

        if no_improvement >= ablation.PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("No best validation checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.time() - started

    checkpoint_dir = ROOT / f"checkpoints/memory_context_{context_steps}_steps"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "memory_tcn_best.pt"
    torch.save(
        {
            "feature_set": FEATURE_SET_NAME,
            "context_steps": context_steps,
            "selected_feature_indices": SELECTED_FEATURES,
            "selected_feature_names": [
                data["feature_names"][i] for i in SELECTED_FEATURES
            ],
            "target": ablation.MEMORY_FEATURE_NAME,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "training_seconds": elapsed,
            "trainable_parameters": parameter_count,
            "seed": SEED,
            "batch_size": ablation.BATCH_SIZE,
            "optimizer": "AdamW",
            "learning_rate": ablation.LEARNING_RATE,
            "weight_decay": ablation.WEIGHT_DECAY,
            "loss": "SmoothL1",
            "medians": data["medians"],
            "scales": data["scales"],
        },
        checkpoint_path,
    )

    training_summary = {
        "context_steps": context_steps,
        "context_minutes": CONTEXT_MINUTES[context_steps],
        "feature_set": FEATURE_SET_NAME,
        "target": ablation.MEMORY_FEATURE_NAME,
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "training_seconds": elapsed,
        "trainable_parameters": parameter_count,
        "training_examples": len(train_X),
        "validation_monitor_examples": len(val_X),
        "checkpoint": str(checkpoint_path),
    }

    del train_X, train_y, val_X, val_y, val_leads
    del val_tensor_X, val_tensor_y, val_tensor_leads, loader
    gc.collect()
    return model, training_summary


def predict_horizon(
    model: nn.Module,
    histories: np.ndarray,
    lead_index: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(histories), 1024):
            batch = torch.from_numpy(
                np.ascontiguousarray(histories[start:start + 1024], dtype=np.float32)
            ).to(DEVICE)
            outputs.append(model(batch)[:, lead_index].cpu().numpy())
    return (
        np.concatenate(outputs)
        if outputs else np.empty(0, dtype=np.float32)
    )


def evaluate_context(
    model: nn.Module,
    data: dict[str, Any],
    context_steps: int,
    split: str,
) -> list[dict[str, Any]]:
    """Evaluate one context on validation or test targets using max-context eligibility."""
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test.")

    X = data["X"]
    vm_ids = data["vm_ids"]
    memory_index = int(data["memory_index"])
    valid_mask = data["valid_mask"]
    if split == "validation":
        vm_indices = data["val_indices"]
        start_time = int(data["val_start"])
        mask_split_index = 0
    else:
        vm_indices = data["test_indices"]
        start_time = int(data["test_start"])
        mask_split_index = 1

    rows: list[dict[str, Any]] = []
    for local_vm_index, vm_index in enumerate(vm_indices):
        vm_id = str(vm_ids[vm_index])
        for horizon_position, horizon in enumerate(ablation.HORIZONS):
            positions = np.flatnonzero(
                valid_mask[
                    mask_split_index,
                    local_vm_index,
                    horizon_position,
                    :,
                    memory_index,
                ]
            )
            if len(positions) == 0:
                raise RuntimeError(
                    f"No valid {split} targets for VM {vm_id}, "
                    f"horizon {horizon * 5}m."
                )

            target_times = start_time + positions
            origins = target_times - horizon
            max_histories = X[
                vm_index, history_indices(origins, MAX_CONTEXT_STEPS), :
            ]
            model_histories = X[
                vm_index, history_indices(origins, context_steps), :
            ]
            actual_scaled = X[vm_index, target_times, memory_index]

            # All contexts share the eligibility defined by the 2-hour window.
            keep = (
                np.isfinite(max_histories).all(axis=(1, 2))
                & np.isfinite(actual_scaled)
            )
            if not keep.any():
                raise RuntimeError(
                    f"No common eligible {split} histories for VM {vm_id}, "
                    f"horizon {horizon * 5}m."
                )

            model_input = np.ascontiguousarray(
                model_histories[keep][:, :, SELECTED_FEATURES],
                dtype=np.float32,
            )
            scaled_prediction = predict_horizon(
                model, model_input, horizon - 1
            )
            actual = ablation.inverse_memory(
                actual_scaled[keep],
                memory_index,
                data["medians"],
                data["scales"],
            )
            predicted = ablation.inverse_memory(
                scaled_prediction,
                memory_index,
                data["medians"],
                data["scales"],
            )

            # EWMA always uses the latest 60 minutes, independent of the
            # neural model's configured context length.
            ewma_history_scaled = max_histories[keep, -12:, memory_index]
            ewma_history_raw = ablation.inverse_memory(
                ewma_history_scaled,
                memory_index,
                data["medians"],
                data["scales"],
            )
            ewma = ablation.calculate_ewma(ewma_history_raw)

            if not (
                np.isfinite(actual).all()
                and np.isfinite(predicted).all()
                and np.isfinite(ewma).all()
            ):
                raise RuntimeError("Non-finite values found during evaluation.")

            model_errors = predicted - actual
            ewma_errors = ewma - actual
            mae = float(np.mean(np.abs(model_errors)))
            rmse = float(np.sqrt(np.mean(model_errors ** 2)))
            ewma_mae = float(np.mean(np.abs(ewma_errors)))

            rows.append(
                {
                    "split": split,
                    "context_steps": context_steps,
                    "context_minutes": CONTEXT_MINUTES[context_steps],
                    "feature_set": FEATURE_SET_NAME,
                    "horizon_minutes": horizon * 5,
                    "vm_id": vm_id,
                    "samples": int(len(actual)),
                    "MAE_GB": mae,
                    "RMSE_GB": rmse,
                    "EWMA_MAE_GB": ewma_mae,
                    "model_beats_EWMA": bool(mae < ewma_mae),
                }
            )

        print(
            f"Evaluated {split}, {context_steps}-step context: "
            f"VM {local_vm_index + 1}/{len(vm_indices)} ({vm_id})"
        )
    return rows


def summarize_validation(per_vm: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_vm.groupby(["context_steps", "horizon_minutes"], as_index=False)
        .agg(
            context_minutes=("context_minutes", "first"),
            evaluated_vms=("vm_id", "nunique"),
            samples=("samples", "sum"),
            macro_VM_MAE_GB=("MAE_GB", "mean"),
            macro_VM_RMSE_GB=("RMSE_GB", "mean"),
            macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
            VMs_better_than_EWMA_pct=(
                "model_beats_EWMA",
                lambda values: 100.0 * float(np.mean(values)),
            ),
        )
    )
    summary["improvement_vs_EWMA_pct"] = (
        100.0
        * (summary["macro_EWMA_MAE_GB"] - summary["macro_VM_MAE_GB"])
        / summary["macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )
    return summary


def compare_contexts_on_validation(
    per_vm: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    alternatives = (6, 24)
    family_size = len(alternatives) * len(HORIZONS_MINUTES)
    rows: list[dict[str, Any]] = []

    for horizon in HORIZONS_MINUTES:
        current = per_vm[per_vm["horizon_minutes"] == horizon]
        pivot = current.pivot(
            index="vm_id", columns="context_steps", values="MAE_GB"
        ).sort_index()
        if set(pivot.columns) != set(CONTEXT_STEPS):
            raise ValueError("Validation context-result columns are incomplete.")
        if len(pivot) != 171 or pivot.isna().any().any():
            raise ValueError("Validation results must cover all 171 VMs.")

        for alternative in alternatives:
            reference_mae = pivot[12].to_numpy(dtype=np.float64)
            alternative_mae = pivot[alternative].to_numpy(dtype=np.float64)
            differences = reference_mae - alternative_mae
            lower, upper = paired_vm_bootstrap(
                differences,
                n_bootstrap,
                BOOTSTRAP_SEED + horizon + alternative,
                family_size,
            )
            mean_reduction = float(differences.mean())
            reference_mean = float(reference_mae.mean())
            rows.append(
                {
                    "comparison": (
                        f"{CONTEXT_MINUTES[alternative]}m_vs_60m_context"
                    ),
                    "alternative_context_minutes": CONTEXT_MINUTES[alternative],
                    "reference_context_minutes": 60,
                    "horizon_minutes": horizon,
                    "validation_vms": len(differences),
                    "bootstrap_repetitions": n_bootstrap,
                    "family_comparisons": family_size,
                    "reference_macro_VM_MAE_GB": reference_mean,
                    "alternative_macro_VM_MAE_GB": float(alternative_mae.mean()),
                    "alternative_absolute_MAE_reduction_GB": mean_reduction,
                    "alternative_improvement_vs_60m_context_pct": (
                        100.0 * mean_reduction / reference_mean
                        if reference_mean > 1e-12 else np.nan
                    ),
                    "VMs_where_alternative_is_better_pct": float(
                        100.0 * np.mean(differences > 0)
                    ),
                    "bonferroni_CI_lower_reduction_GB": lower,
                    "bonferroni_CI_upper_reduction_GB": upper,
                    "significant_after_correction": bool(
                        lower > 0 or upper < 0
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_test_selected(per_vm: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_vm.groupby("horizon_minutes", as_index=False)
        .agg(
            selected_context_minutes=("context_minutes", "first"),
            evaluated_vms=("vm_id", "nunique"),
            samples=("samples", "sum"),
            macro_VM_MAE_GB=("MAE_GB", "mean"),
            macro_VM_RMSE_GB=("RMSE_GB", "mean"),
            macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
            VMs_better_than_EWMA_pct=(
                "model_beats_EWMA",
                lambda values: 100.0 * float(np.mean(values)),
            ),
        )
    )
    summary["improvement_vs_EWMA_pct"] = (
        100.0
        * (summary["macro_EWMA_MAE_GB"] - summary["macro_VM_MAE_GB"])
        / summary["macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )
    return summary


def bootstrap_selected_test_vs_ewma(
    per_vm: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for horizon in HORIZONS_MINUTES:
        current = per_vm[per_vm["horizon_minutes"] == horizon].sort_values(
            "vm_id"
        )
        differences = (
            current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
            - current["MAE_GB"].to_numpy(dtype=np.float64)
        )
        lower, upper = paired_vm_bootstrap(
            differences,
            n_bootstrap,
            BOOTSTRAP_SEED + 1000 + horizon,
            len(HORIZONS_MINUTES),
        )
        mean_reduction = float(differences.mean())
        baseline_mean = float(current["EWMA_MAE_GB"].mean())
        rows.append(
            {
                "comparison": "validation_selected_memory_TCN_vs_EWMA",
                "selected_context_minutes": int(
                    current["context_minutes"].iloc[0]
                ),
                "horizon_minutes": horizon,
                "test_vms": len(differences),
                "bootstrap_repetitions": n_bootstrap,
                "family_comparisons": len(HORIZONS_MINUTES),
                "EWMA_macro_VM_MAE_GB": baseline_mean,
                "selected_TCN_macro_VM_MAE_GB": float(
                    current["MAE_GB"].mean()
                ),
                "MAE_reduction_GB": mean_reduction,
                "improvement_vs_EWMA_pct": (
                    100.0 * mean_reduction / baseline_mean
                    if baseline_mean > 1e-12 else np.nan
                ),
                "bonferroni_CI_lower_reduction_GB": lower,
                "bonferroni_CI_upper_reduction_GB": upper,
                "significant_after_correction": bool(
                    lower > 0 or upper < 0
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.epochs < 1 or args.epochs > 100:
        raise ValueError("--epochs must be between 1 and 100.")
    if args.bootstrap_reps < 1000:
        raise ValueError("--bootstrap-reps must be at least 1,000.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ablation.seed_everything(SEED)
    data = ablation.load_project_data()

    print("=" * 78)
    print("MEMORY TCN — LEAKAGE-SAFE HISTORICAL CONTEXT ABLATION")
    print("=" * 78)
    print("Feature set: CPU, memory, disk and network usage")
    print("Target: memory_usage_gb only")
    print("Contexts:", {k: CONTEXT_MINUTES[k] for k in CONTEXT_STEPS})
    print("Seed:", SEED)
    print("Split: 797 train / 171 validation / 171 test VMs")
    print("Selection: validation macro-VM MAE averaged over the three horizons")
    print("Test protocol: evaluate only the validation-selected context")
    print("Training and evaluation windows: common 2-hour-history eligibility")

    validation_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    best_model: nn.Module | None = None
    selected_context: int | None = None
    best_validation_score = float("inf")

    for context in CONTEXT_STEPS:
        model, training_summary = train_context_model(
            data, context, args.epochs
        )
        training_rows.append(training_summary)

        rows = evaluate_context(model, data, context, "validation")
        validation_rows.extend(rows)
        context_frame = pd.DataFrame(rows)
        score = float(
            context_frame.groupby("vm_id")["MAE_GB"].mean().mean()
        )
        print(
            f"Validation selection score for {CONTEXT_MINUTES[context]}m "
            f"context: {score:.6f} GB macro-VM MAE"
        )

        if score < best_validation_score:
            if best_model is not None:
                del best_model
                gc.collect()
            best_model = model
            selected_context = context
            best_validation_score = score
            print("Current validation-selected context:", CONTEXT_MINUTES[context], "minutes")
        else:
            del model
            gc.collect()

    if best_model is None or selected_context is None:
        raise RuntimeError("No context length was selected on validation.")

    validation_per_vm = pd.DataFrame(validation_rows)
    expected_validation_rows = len(CONTEXT_STEPS) * 171 * len(HORIZONS_MINUTES)
    if len(validation_per_vm) != expected_validation_rows:
        raise RuntimeError(
            f"Expected {expected_validation_rows} validation rows; "
            f"found {len(validation_per_vm)}."
        )
    if validation_per_vm.duplicated(
        ["context_steps", "horizon_minutes", "vm_id"]
    ).any():
        raise RuntimeError("Duplicate validation context/VM/horizon rows.")

    validation_counts = validation_per_vm.pivot(
        index=["horizon_minutes", "vm_id"],
        columns="context_steps",
        values="samples",
    )
    if (
        validation_counts.isna().any().any()
        or not (validation_counts.nunique(axis=1) == 1).all()
    ):
        raise RuntimeError(
            "Context lengths did not use identical validation target windows."
        )

    validation_summary = summarize_validation(validation_per_vm)
    validation_bootstrap = compare_contexts_on_validation(
        validation_per_vm, args.bootstrap_reps
    )

    print("\nVALIDATION RESULTS — ALL CONTEXTS")
    print(
        validation_summary.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nVALIDATION CONTEXT COMPARISONS")
    print(
        validation_bootstrap.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print(
        f"\nSelected context: {CONTEXT_MINUTES[selected_context]} minutes "
        f"(seed-42 validation macro-VM MAE={best_validation_score:.6f} GB)"
    )

    # Critical leakage guard: test targets are accessed only after the
    # context length has been fixed using validation results.
    selected_test_rows = evaluate_context(
        best_model, data, selected_context, "test"
    )
    del best_model
    gc.collect()

    test_per_vm = pd.DataFrame(selected_test_rows)
    if len(test_per_vm) != 171 * len(HORIZONS_MINUTES):
        raise RuntimeError("Selected-context test output has an unexpected size.")
    if test_per_vm.duplicated(["horizon_minutes", "vm_id"]).any():
        raise RuntimeError("Duplicate selected-context test rows.")
    if not np.isfinite(
        test_per_vm[["MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy()
    ).all():
        raise RuntimeError("Selected-context test metrics are non-finite.")

    test_summary = summarize_test_selected(test_per_vm)
    test_bootstrap = bootstrap_selected_test_vs_ewma(
        test_per_vm, args.bootstrap_reps
    )

    validation_per_vm_path = (
        METRICS_DIR / "memory_context_ablation_validation_per_vm_1139_v1.csv"
    )
    validation_summary_path = (
        METRICS_DIR / "memory_context_ablation_validation_summary_1139_v1.csv"
    )
    validation_bootstrap_path = (
        METRICS_DIR / "memory_context_ablation_validation_bootstrap_1139_v1.csv"
    )
    test_per_vm_path = (
        METRICS_DIR / "memory_context_ablation_selected_test_per_vm_1139_v1.csv"
    )
    test_summary_path = (
        METRICS_DIR / "memory_context_ablation_selected_test_summary_1139_v1.csv"
    )
    test_bootstrap_path = (
        METRICS_DIR / "memory_context_ablation_selected_test_bootstrap_1139_v1.csv"
    )
    training_path = (
        METRICS_DIR / "memory_context_ablation_training_1139_v1.csv"
    )
    config_path = (
        METRICS_DIR / "memory_context_ablation_config_1139_v1.json"
    )

    validation_per_vm.to_csv(validation_per_vm_path, index=False)
    validation_summary.to_csv(validation_summary_path, index=False)
    validation_bootstrap.to_csv(validation_bootstrap_path, index=False)
    test_per_vm.to_csv(test_per_vm_path, index=False)
    test_summary.to_csv(test_summary_path, index=False)
    test_bootstrap.to_csv(test_bootstrap_path, index=False)
    pd.DataFrame(training_rows).to_csv(training_path, index=False)

    checksum_path = METRICS_DIR / "experiment_dataset_sha256.txt"
    dataset_checksum = (
        checksum_path.read_text(encoding="utf-8").strip()
        if checksum_path.exists() else "not_recorded"
    )
    config = {
        "experiment": "memory_tcn_historical_context_ablation",
        "feature_set": FEATURE_SET_NAME,
        "input_features": [
            data["feature_names"][i] for i in SELECTED_FEATURES
        ],
        "target": ablation.MEMORY_FEATURE_NAME,
        "candidate_context_steps": list(CONTEXT_STEPS),
        "candidate_context_minutes": [
            CONTEXT_MINUTES[x] for x in CONTEXT_STEPS
        ],
        "selected_context_steps": selected_context,
        "selected_context_minutes": CONTEXT_MINUTES[selected_context],
        "selection_metric": "validation_macro_VM_MAE_averaged_across_horizons",
        "training_seed": SEED,
        "epochs_max": args.epochs,
        "bootstrap_repetitions": args.bootstrap_reps,
        "validation_context_comparison_bootstrap_unit": "validation_VM",
        "test_baseline_bootstrap_unit": "held_out_test_VM",
        "context_comparison_family_size": 2 * len(HORIZONS_MINUTES),
        "test_baseline_family_size": len(HORIZONS_MINUTES),
        "horizons_minutes": list(HORIZONS_MINUTES),
        "train_validation_test_vms": [797, 171, 171],
        "common_window_eligibility_context_steps": MAX_CONTEXT_STEPS,
        "test_used_for_context_selection": False,
        "dataset_archive_sha256": dataset_checksum,
        "interpretation": (
            "The candidate context is selected using validation VMs only. "
            "Only the selected context is evaluated on test VMs. Validation "
            "context intervals quantify VM variability for the seed-42 "
            "screen and do not capture training-seed variability."
        ),
    }
    config_path.write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    archive_path = METRICS_DIR / "memory_context_ablation_results_1139_v1.zip"
    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (
            validation_per_vm_path,
            validation_summary_path,
            validation_bootstrap_path,
            test_per_vm_path,
            test_summary_path,
            test_bootstrap_path,
            training_path,
            config_path,
        ):
            archive.write(path, arcname=path.name)

    print("\nHELD-OUT TEST RESULTS — SELECTED CONTEXT ONLY")
    print(
        test_summary.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nPAIRED TEST BOOTSTRAP — SELECTED CONTEXT VS EWMA")
    print(
        test_bootstrap.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nSaved:", archive_path)
    print(
        "Leakage check: PASSED — context selected using validation only; "
        "the held-out test set evaluated the selected context once."
    )


if __name__ == "__main__":
    main()
