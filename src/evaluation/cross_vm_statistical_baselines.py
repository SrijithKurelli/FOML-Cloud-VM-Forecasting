import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split.json"
PRED_DIR = ROOT / "results/predictions"
METRICS_DIR = ROOT / "results/metrics"

LOOKBACK = 12
HORIZONS = [3, 6, 12]
EWMA_ALPHA = 0.3

PRED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

data_file = np.load(DATA_PATH, allow_pickle=True)
X = data_file["data"]
vm_ids = data_file["vm_ids"].astype(str)
timestamps = data_file["timestamps"]
feature_names = [str(x) for x in data_file["feature_names"]]

with open(SPLIT_PATH, "r") as f:
    config = json.load(f)

train_indices = config["train_indices"]
validation_indices = config["validation_indices"]
test_indices = config["test_indices"]

train_end = config["train_target_range"][1]
val_start, val_end = config["validation_target_range"]
test_start, test_end = config["test_target_range"]

assert val_start == test_start and val_end == test_end, (
    "Validation and test must use the same target-time range."
)
assert set(train_indices).isdisjoint(validation_indices)
assert set(train_indices).isdisjoint(test_indices)
assert set(validation_indices).isdisjoint(test_indices)


def find_feature_index(kind):
    for i, name in enumerate(feature_names):
        normalized = re.sub(r"[^a-z0-9]", "", name.lower())
        if (
            kind in normalized
            and "usage" in normalized
            and "capacity" not in normalized
        ):
            return i
    raise ValueError(
        f"Could not find {kind} usage feature. Features: {feature_names}"
    )


target_indices = {
    "cpu_usage_pct": find_feature_index("cpu"),
    "memory_usage_gb": find_feature_index("memory"),
}

print("=" * 70)
print("CROSS-VM STATISTICAL BASELINES")
print("=" * 70)
print("Dataset shape:", X.shape)
print("Features:", feature_names)
print("Target indices:", target_indices)
print("Training VMs:", len(train_indices))
print("Validation VMs:", len(validation_indices))
print("Test VMs:", len(test_indices))
print("Validation target range:", val_start, "to", val_end - 1)
print("Test target range:", test_start, "to", test_end - 1)

# MASE scaling factors calculated exclusively from training VMs
# and their training-period observations.
mase_scales = {}

for target, feature_idx in target_indices.items():
    train_values = X[train_indices, :train_end, feature_idx]
    differences = np.abs(np.diff(train_values, axis=1))
    valid_differences = differences[np.isfinite(differences)]

    if len(valid_differences) == 0:
        raise ValueError(f"No valid training differences for {target}")

    scale = float(valid_differences.mean())
    if scale <= 0:
        raise ValueError(f"Invalid MASE scale for {target}: {scale}")

    mase_scales[target] = scale

print("\nTraining-only MASE scales:")
for target, scale in mase_scales.items():
    print(f"  {target}: {scale:.8f}")


def calculate_ewma(values, alpha):
    result = float(values[0])
    for value in values[1:]:
        result = alpha * float(value) + (1.0 - alpha) * result
    return result


rows = []
split_definitions = {
    "validation": (validation_indices, val_start, val_end),
    "test": (test_indices, test_start, test_end),
}

for split_name, (indices, start, end) in split_definitions.items():
    print(f"\nEvaluating {split_name} VMs...")

    for vm_idx in indices:
        vm_id = str(vm_ids[vm_idx])

        for target, feature_idx in target_indices.items():
            for horizon in HORIZONS:
                for target_time in range(start, end):
                    origin = target_time - horizon
                    history_start = origin - LOOKBACK + 1

                    if history_start < 0:
                        continue

                    history = X[
                        vm_idx, history_start:origin + 1, :
                    ]

                    # Keep the evaluation windows aligned with models
                    # that require complete multivariate input histories.
                    if history.shape != (LOOKBACK, X.shape[2]):
                        continue
                    if not np.isfinite(history).all():
                        continue

                    actual = float(X[vm_idx, target_time, feature_idx])
                    if not np.isfinite(actual):
                        continue

                    target_history = history[:, feature_idx]

                    persistence = float(target_history[-1])
                    moving_average = float(target_history.mean())
                    ewma = calculate_ewma(target_history, EWMA_ALPHA)

                    rows.append({
                        "split": split_name,
                        "vm_id": vm_id,
                        "vm_index": vm_idx,
                        "target": target,
                        "horizon_steps": horizon,
                        "horizon_minutes": horizon * 5,
                        "origin_index": origin,
                        "target_index": target_time,
                        "target_timestamp": int(timestamps[target_time]),
                        "actual": actual,
                        "persistence": persistence,
                        "moving_average": moving_average,
                        "ewma": ewma,
                    })

predictions = pd.DataFrame(rows)

if predictions.empty:
    raise RuntimeError("No valid predictions were generated.")

prediction_path = PRED_DIR / "cross_vm_statistical_predictions.csv"
predictions.to_csv(prediction_path, index=False)


def metric_values(group, model):
    actual = group["actual"].to_numpy(dtype=float)
    predicted = group[model].to_numpy(dtype=float)

    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_total = float(np.sum((actual - actual.mean()) ** 2))
    ss_residual = float(np.sum(errors ** 2))
    r2 = (
        float(1.0 - ss_residual / ss_total)
        if ss_total > 0 else float("nan")
    )

    mase = mae / mase_scales[group["target"].iloc[0]]

    return {
        "samples": len(group),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mase,
        "R2": r2,
    }


models = ["persistence", "moving_average", "ewma"]

# Pooled metrics across each held-out VM cohort.
metric_rows = []
group_columns = ["split", "target", "horizon_minutes"]

for keys, group in predictions.groupby(group_columns):
    split, target, horizon_minutes = keys

    for model in models:
        result = metric_values(group, model)
        metric_rows.append({
            "split": split,
            "target": target,
            "horizon_minutes": horizon_minutes,
            "model": model,
            **result,
        })

metrics = pd.DataFrame(metric_rows)
metrics_path = METRICS_DIR / "cross_vm_statistical_metrics.csv"
metrics.to_csv(metrics_path, index=False)

# Per-VM metrics expose whether a pooled result is dominated by a few VMs.
per_vm_rows = []
for keys, group in predictions.groupby(
    ["split", "vm_id", "target", "horizon_minutes"]
):
    split, vm_id, target, horizon_minutes = keys

    for model in models:
        result = metric_values(group, model)
        per_vm_rows.append({
            "split": split,
            "vm_id": vm_id,
            "target": target,
            "horizon_minutes": horizon_minutes,
            "model": model,
            **result,
        })

per_vm_metrics = pd.DataFrame(per_vm_rows)
per_vm_path = METRICS_DIR / "cross_vm_statistical_per_vm_metrics.csv"
per_vm_metrics.to_csv(per_vm_path, index=False)

print("\n" + "=" * 70)
print("POOLED BASELINE RESULTS")
print("=" * 70)

for split in ["validation", "test"]:
    print(f"\n{split.upper()}")
    subset = metrics[metrics["split"] == split]
    print(
        subset[
            ["target", "horizon_minutes", "model",
             "samples", "MAE", "RMSE", "MASE_train_scale", "R2"]
        ].to_string(index=False, float_format=lambda v: f"{v:.5f}")
    )

print("\n" + "=" * 70)
print("COMPLETED")
print("=" * 70)
print("Prediction rows:", len(predictions))
print("Predictions:", prediction_path)
print("Pooled metrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
