"""Evaluate trained TCN or TSMixer using the exact saved cross-VM masks.

Examples (from the project root):
    python src/evaluation/evaluate_cross_vm_encoder_1139.py --model tcn
    python src/evaluation/evaluate_cross_vm_encoder_1139.py --model tsmixer
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
MODEL_SRC = ROOT / "src/models"
sys.path.insert(0, str(MODEL_SRC))
from encoder_architectures_1139 import build_forecaster  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tcn", "tsmixer"], required=True)
    return parser.parse_args()


MODEL_NAME = parse_args().model
DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
SELECTION_PATH = ROOT / "results/metrics/cross_vm_baseline_selection_1139_v3.json"
BASELINE_PATH = ROOT / "results/metrics/cross_vm_statistical_metrics_1139_v3.csv"
CHECKPOINT_PATH = ROOT / f"checkpoints/cross_vm_{MODEL_NAME}_1139/{MODEL_NAME}_best.pt"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12
HORIZONS = [3, 6, 12]
TARGET_NAMES = ["cpu_usage_pct", "memory_usage_gb"]
DEVICE = torch.device("cpu")
torch.set_num_threads(6)

for required in (
    DATA_PATH, SPLIT_PATH, WINDOW_PATH, SELECTION_PATH,
    BASELINE_PATH, CHECKPOINT_PATH,
):
    if not required.exists():
        raise FileNotFoundError(f"Required project file not found: {required}")

print("=" * 76)
print(f"CROSS-VM {MODEL_NAME.upper()} EVALUATION")
print("=" * 76)

start_time = time.time()
data_file = np.load(DATA_PATH, allow_pickle=True)
X = data_file["data"].astype(np.float32, copy=True)
vm_ids = data_file["vm_ids"].astype(str)
feature_names = [str(v) for v in data_file["feature_names"]]

import json
with open(SPLIT_PATH, encoding="utf-8") as f:
    split_config = json.load(f)
with open(SELECTION_PATH, encoding="utf-8") as f:
    baseline_selection = json.load(f)

window_file = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = window_file["valid_mask"]
raw_mase_scales = {
    TARGET_NAMES[i]: float(window_file["mase_scales"][i])
    for i in range(2)
}
baseline_metrics = pd.read_csv(BASELINE_PATH)
checkpoint = torch.load(
    CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
)

medians = np.asarray(checkpoint["medians"], dtype=np.float32)
scales = np.asarray(checkpoint["scales"], dtype=np.float32)
best_epoch = int(checkpoint["best_epoch"])
best_validation_loss = float(checkpoint["best_validation_loss"])
training_seconds = float(checkpoint.get("training_seconds_at_checkpoint", np.nan))
parameter_count = int(checkpoint.get("trainable_parameters", 0))
architecture_config = checkpoint["architecture_config"]

train_indices = split_config["train_indices"]
val_indices = split_config["validation_indices"]
test_indices = split_config["test_indices"]
val_start, val_end = map(int, split_config["validation_target_range"])
test_start, test_end = map(int, split_config["test_target_range"])
target_indices = [feature_names.index(name) for name in TARGET_NAMES]

if X.shape != (1139, 8640, 9):
    raise ValueError(f"Unexpected data shape: {X.shape}")
if valid_mask.shape != (2, 171, 3, 2592, 2):
    raise ValueError(f"Unexpected evaluation mask shape: {valid_mask.shape}")

# Same transformation as the trained models; no refitting on validation/test.
np.maximum(X, 0, out=X)
np.log1p(X, out=X)
for feature_idx in range(X.shape[2]):
    X[:, :, feature_idx] = (
        X[:, :, feature_idx] - medians[feature_idx]
    ) / scales[feature_idx]

model = build_forecaster(
    MODEL_NAME,
    n_features=X.shape[2],
    lookback=LOOKBACK,
    forecast_steps=12,
    config=architecture_config,
).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("Checkpoint epoch:", best_epoch)
print("Best validation loss:", f"{best_validation_loss:.6f}")
print("Training VMs:", len(train_indices), "| validation VMs:", len(val_indices),
      "| test VMs:", len(test_indices))
print("Trainable parameters:", f"{parameter_count:,}")


def inverse_target(values: np.ndarray, target_position: int) -> np.ndarray:
    transformed = values * scales[target_position] + medians[target_position]
    return np.expm1(np.maximum(transformed, 0.0))


def predict_batches(histories: np.ndarray) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for batch_start in range(0, len(histories), 1024):
            batch = torch.from_numpy(
                np.ascontiguousarray(
                    histories[batch_start:batch_start + 1024], dtype=np.float32
                )
            ).to(DEVICE)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def metric_values(actual: np.ndarray, predicted: np.ndarray, target: str) -> dict:
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    ss_total = float(np.sum((actual - actual.mean()) ** 2))
    ss_residual = float(np.sum(errors ** 2))
    r2 = float(1.0 - ss_residual / ss_total) if ss_total > 0 else np.nan
    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mae / raw_mase_scales[target],
        "R2": r2,
    }


metric_rows = []
per_vm_rows = []
prediction_archive = {}
split_specs = [
    ("validation", 0, val_indices, val_start, val_end),
    ("test", 1, test_indices, test_start, test_end),
]

for split_name, split_position, vm_indices, split_start, split_end in split_specs:
    print(f"\n{'=' * 22} {split_name.upper()} {'=' * 22}")
    for horizon_pos, horizon in enumerate(HORIZONS):
        horizon_minutes = horizon * 5
        print(f"Horizon: {horizon_minutes} minutes")

        for local_vm_idx, vm_idx in enumerate(vm_indices):
            # Evaluate the union of target-valid positions once, then apply each
            # target's original mask independently, just like iTransformer.
            positions = np.flatnonzero(
                valid_mask[split_position, local_vm_idx, horizon_pos].any(axis=1)
            )
            if len(positions) == 0:
                continue

            target_times = split_start + positions
            origins = target_times - horizon
            history_offsets = np.arange(-LOOKBACK + 1, 1)
            history_indices = origins[:, None] + history_offsets[None, :]
            histories = X[vm_idx, history_indices, :]
            if not np.isfinite(histories).all():
                raise RuntimeError(
                    f"Non-finite evaluation history for VM {vm_ids[vm_idx]}"
                )

            scaled_predictions = predict_batches(histories)[:, horizon - 1, :]
            predicted_raw = np.column_stack([
                inverse_target(scaled_predictions[:, target_pos], target_pos)
                for target_pos in range(2)
            ])
            actual_scaled = X[vm_idx, target_times, :2]
            actual_raw = np.column_stack([
                inverse_target(actual_scaled[:, target_pos], target_pos)
                for target_pos in range(2)
            ])

            history_log = (
                histories[:, :, :2] * scales[:2][None, None, :]
                + medians[:2][None, None, :]
            )
            history_raw = np.expm1(np.maximum(history_log, 0.0))
            persistence = history_raw[:, -1, :]
            moving_average = history_raw.mean(axis=1)
            ewma = history_raw[:, 0, :].copy()
            for step in range(1, LOOKBACK):
                ewma = 0.3 * history_raw[:, step, :] + 0.7 * ewma
            baselines = {
                "persistence": persistence,
                "moving_average": moving_average,
                "ewma": ewma,
            }

            for target_pos, target in enumerate(TARGET_NAMES):
                keep = valid_mask[
                    split_position, local_vm_idx, horizon_pos,
                    positions, target_pos
                ]
                if not keep.any():
                    continue

                actual = actual_raw[keep, target_pos]
                predicted = predicted_raw[keep, target_pos]
                selected_baseline = baseline_selection[
                    f"{target}_{horizon_minutes}m"
                ]["selected_baseline"]
                baseline = baselines[selected_baseline][keep, target_pos]

                result = metric_values(actual, predicted, target)
                baseline_result = metric_values(actual, baseline, target)
                improvement = (
                    100.0 * (baseline_result["MAE"] - result["MAE"])
                    / baseline_result["MAE"]
                    if baseline_result["MAE"] > 1e-12 else np.nan
                )
                per_vm_rows.append({
                    "split": split_name,
                    "target": target,
                    "horizon_minutes": horizon_minutes,
                    "vm_id": str(vm_ids[vm_idx]),
                    "samples": len(actual),
                    f"{MODEL_NAME}_MAE": result["MAE"],
                    f"{MODEL_NAME}_RMSE": result["RMSE"],
                    "baseline_MAE": baseline_result["MAE"],
                    "MAE_improvement_pct": improvement,
                })

                key = (split_name, target, horizon_minutes)
                record = prediction_archive.setdefault(key, {
                    "actual": [], "predicted": [], "baseline": [], "vm_ids": []
                })
                record["actual"].append(actual)
                record["predicted"].append(predicted)
                record["baseline"].append(baseline)
                record["vm_ids"].append(
                    np.full(len(actual), str(vm_ids[vm_idx]), dtype=object)
                )

    # Aggregate each target/horizon only after every VM has been processed.
    for target in TARGET_NAMES:
        for horizon_minutes in (15, 30, 60):
            record = prediction_archive.get((split_name, target, horizon_minutes))
            if record is None:
                raise RuntimeError(
                    f"No predictions for {split_name}/{target}/{horizon_minutes}m"
                )
            actual = np.concatenate(record["actual"])
            predicted = np.concatenate(record["predicted"])
            baseline = np.concatenate(record["baseline"])
            vm_labels = np.concatenate(record["vm_ids"])

            result = metric_values(actual, predicted, target)
            baseline_result = metric_values(actual, baseline, target)
            improvement = (
                100.0 * (baseline_result["MAE"] - result["MAE"])
                / baseline_result["MAE"]
            )
            unique_vms = np.unique(vm_labels)
            macro_mae = float(np.mean([
                np.mean(np.abs(predicted[vm_labels == vm] - actual[vm_labels == vm]))
                for vm in unique_vms
            ]))
            baseline_macro_mae = float(np.mean([
                np.mean(np.abs(baseline[vm_labels == vm] - actual[vm_labels == vm]))
                for vm in unique_vms
            ]))
            macro_improvement = (
                100.0 * (baseline_macro_mae - macro_mae) / baseline_macro_mae
                if baseline_macro_mae > 1e-12 else np.nan
            )

            expected_rows = baseline_metrics[
                (baseline_metrics["split"] == split_name)
                & (baseline_metrics["target"] == target)
                & (baseline_metrics["horizon_minutes"] == horizon_minutes)
            ]
            # The statistical-baseline CSV intentionally has one row per
            # method (persistence, moving_average, ewma). All methods share
            # the same valid observations, so validate that their sample
            # counts agree instead of incorrectly requiring a single row.
            if expected_rows.empty:
                raise RuntimeError(
                    f"No statistical baseline rows for "
                    f"{split_name}/{target}/{horizon_minutes}m"
                )
            sample_counts = (
                expected_rows["samples"].dropna().astype(int).unique()
            )
            if len(sample_counts) != 1:
                raise RuntimeError(
                    f"Conflicting baseline sample counts for "
                    f"{split_name}/{target}/{horizon_minutes}m: "
                    f"{sample_counts.tolist()}"
                )
            expected_samples = int(sample_counts[0])
            if len(actual) != expected_samples:
                raise AssertionError(
                    f"Sample mismatch for {split_name}/{target}/{horizon_minutes}m: "
                    f"{len(actual)} vs {expected_samples}"
                )

            metric_rows.append({
                "split": split_name,
                "target": target,
                "horizon_minutes": horizon_minutes,
                "model": MODEL_NAME,
                **result,
                "macro_VM_MAE": macro_mae,
                "selected_baseline": baseline_selection[
                    f"{target}_{horizon_minutes}m"
                ]["selected_baseline"],
                "baseline_MAE": baseline_result["MAE"],
                "baseline_RMSE": baseline_result["RMSE"],
                "baseline_macro_VM_MAE": baseline_macro_mae,
                "MAE_improvement_pct": improvement,
                "macro_VM_MAE_improvement_pct": macro_improvement,
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "training_seconds": training_seconds,
                "trainable_parameters": parameter_count,
            })
            print(
                f"{target} | {horizon_minutes}m | MAE={result['MAE']:.5f} | "
                f"baseline={baseline_result['MAE']:.5f} | "
                f"improvement={improvement:.2f}% | "
                f"macro improvement={macro_improvement:.2f}% | R2={result['R2']:.5f}"
            )

# Save model-specific outputs; no completed experiment files are overwritten.
metrics_df = pd.DataFrame(metric_rows)
per_vm_df = pd.DataFrame(per_vm_rows)
metrics_path = METRICS_DIR / f"cross_vm_{MODEL_NAME}_metrics_1139_v3.csv"
per_vm_path = METRICS_DIR / f"cross_vm_{MODEL_NAME}_per_vm_metrics_1139_v3.csv"
prediction_path = PRED_DIR / f"cross_vm_{MODEL_NAME}_predictions_1139_v3.npz"
metrics_df.to_csv(metrics_path, index=False)
per_vm_df.to_csv(per_vm_path, index=False)

archive = {}
for (split_name, target, horizon_minutes), record in prediction_archive.items():
    prefix = f"{split_name}_{target}_{horizon_minutes}m"
    archive[f"{prefix}_actual"] = np.concatenate(record["actual"])
    archive[f"{prefix}_predicted"] = np.concatenate(record["predicted"])
    archive[f"{prefix}_baseline"] = np.concatenate(record["baseline"])
    archive[f"{prefix}_vm_ids"] = np.concatenate(record["vm_ids"])
np.savez_compressed(prediction_path, **archive)

print("\n" + "=" * 76)
print(f"{MODEL_NAME.upper()} EVALUATION COMPLETED")
print("=" * 76)
print(metrics_df[[
    "target", "horizon_minutes", "split", "samples", "MAE", "RMSE",
    "macro_VM_MAE", "MASE_train_scale", "R2", "selected_baseline",
    "baseline_MAE", "MAE_improvement_pct", "macro_VM_MAE_improvement_pct",
]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
print("\nMetrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
print("Predictions:", prediction_path)
print("Evaluation runtime:", f"{time.time() - start_time:.2f}s")
print("All baseline sample-count checks passed.")
