import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"

METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12
HORIZONS = [3, 6, 12]
ALPHA = 0.3

start_time = time.time()

# --------------------------------------------------
# Load dataset and split
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"]
vm_ids = d["vm_ids"].astype(str)
timestamps = d["timestamps"]

features = [str(x) for x in d["feature_names"]]

with open(SPLIT_PATH, "r") as f:
    cfg = json.load(f)

train_idx = cfg["train_indices"]
val_idx = cfg["validation_indices"]
test_idx = cfg["test_indices"]

train_end = cfg["train_target_range"][1]
val_start, val_end = cfg["validation_target_range"]
test_start, test_end = cfg["test_target_range"]

assert X.shape == (1139, 8640, 9)
assert len(train_idx) == 797
assert len(val_idx) == 171
assert len(test_idx) == 171

assert set(train_idx).isdisjoint(val_idx)
assert set(train_idx).isdisjoint(test_idx)
assert set(val_idx).isdisjoint(test_idx)

assert (val_start, val_end) == (test_start, test_end)

target_indices = {
    "cpu_usage_pct": features.index("cpu_usage_pct"),
    "memory_usage_gb": features.index("memory_usage_gb"),
}

target_names = list(target_indices)
methods = ["persistence", "moving_average", "ewma"]

target_times = np.arange(val_start, val_end, dtype=np.int32)
n_target_times = len(target_times)

# --------------------------------------------------
# Training-only MASE scales
# --------------------------------------------------

mase_scales = {}

for target, feature_idx in target_indices.items():
    train_values = X[train_idx, :train_end, feature_idx]

    differences = np.abs(
        train_values[:, 1:] - train_values[:, :-1]
    )

    differences = differences[np.isfinite(differences)]

    scale = float(differences.mean())

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid MASE scale: {target}")

    mase_scales[target] = scale

print("=" * 70)
print("EXPANDED CROSS-VM STATISTICAL BASELINES")
print("=" * 70)
print("Dataset:", X.shape)
print("Training VMs:", len(train_idx))
print("Validation VMs:", len(val_idx))
print("Test VMs:", len(test_idx))
print("Target timestamps per held-out VM:", n_target_times)
print("MASE scales:", mase_scales)

# --------------------------------------------------
# Evaluation window masks for later ML comparison
# --------------------------------------------------

# Dimensions:
# split, held-out VM, horizon, target timestamp, target
valid_mask = np.zeros(
    (2, 171, len(HORIZONS), n_target_times, 2),
    dtype=bool,
)

# History mask is shared between targets.
history_valid_mask = np.zeros(
    (2, 171, len(HORIZONS), n_target_times),
    dtype=bool,
)

split_definitions = [
    ("validation", val_idx, 0),
    ("test", test_idx, 1),
]

# Collect predictions in memory for pooled metric calculation.
# We do not create a giant row-by-row prediction CSV.
pooled = {}

per_vm_rows = []

for split_name, indices, split_position in split_definitions:
    print(f"\nEvaluating {split_name.upper()}...")

    for local_vm_idx, vm_idx in enumerate(indices):
        vm_id = str(vm_ids[vm_idx])

        # Sliding-window view: (time windows, lookback, features).
        windows = np.lib.stride_tricks.sliding_window_view(
            X[vm_idx], LOOKBACK, axis=0
        ).transpose(0, 2, 1)

        for horizon_position, horizon in enumerate(HORIZONS):

            # For target t and horizon h:
            # history = [t-h-LOOKBACK+1, ..., t-h].
            starts = target_times - horizon - LOOKBACK + 1

            histories = windows[starts]

            # A window is valid only when every historical feature
            # is finite.
            history_valid = np.isfinite(histories).all(axis=(1, 2))

            history_valid_mask[
                split_position, local_vm_idx, horizon_position
            ] = history_valid

            for target_position, (target, feature_idx) in enumerate(
                target_indices.items()
            ):
                actual = X[vm_idx, target_times, feature_idx]

                valid = history_valid & np.isfinite(actual)

                valid_mask[
                    split_position,
                    local_vm_idx,
                    horizon_position,
                    :,
                    target_position,
                ] = valid

                if not valid.any():
                    continue

                actual_valid = actual[valid].astype(np.float64)

                history_target = histories[
                    valid, :, feature_idx
                ].astype(np.float64)

                persistence = history_target[:, -1]
                moving_average = history_target.mean(axis=1)

                # Vectorised EWMA across all valid forecast origins.
                ewma = history_target[:, 0].copy()

                for step in range(1, LOOKBACK):
                    ewma = (
                        ALPHA * history_target[:, step]
                        + (1.0 - ALPHA) * ewma
                    )

                predictions = {
                    "persistence": persistence,
                    "moving_average": moving_average,
                    "ewma": ewma,
                }

                key = (split_name, target, horizon * 5)

                if key not in pooled:
                    pooled[key] = {
                        "actual": [],
                        **{method: [] for method in methods},
                    }

                pooled[key]["actual"].append(actual_valid)

                for method in methods:
                    pooled[key][method].append(
                        predictions[method]
                    )

                # Per-VM metrics.
                for method in methods:
                    prediction = predictions[method]
                    errors = prediction - actual_valid

                    per_vm_rows.append({
                        "split": split_name,
                        "vm_id": vm_id,
                        "target": target,
                        "horizon_minutes": horizon * 5,
                        "model": method,
                        "samples": len(actual_valid),
                        "MAE": float(np.mean(np.abs(errors))),
                        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
                        "R2": (
                            float(
                                1.0 -
                                np.sum(errors ** 2) /
                                np.sum(
                                    (actual_valid - actual_valid.mean()) ** 2
                                )
                            )
                            if np.sum(
                                (actual_valid - actual_valid.mean()) ** 2
                            ) > 0 else np.nan
                        ),
                    })

# --------------------------------------------------
# Pooled and per-VM metrics
# --------------------------------------------------

def calculate_metrics(actual, prediction, target):
    errors = prediction - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_total = float(np.sum((actual - actual.mean()) ** 2))
    ss_residual = float(np.sum(errors ** 2))

    r2 = (
        float(1.0 - ss_residual / ss_total)
        if ss_total > 0 else np.nan
    )

    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mae / mase_scales[target],
        "R2": r2,
    }


metric_rows = []

for (split, target, horizon), values in pooled.items():
    actual = np.concatenate(values["actual"])

    for method in methods:
        prediction = np.concatenate(values[method])

        result = calculate_metrics(actual, prediction, target)

        metric_rows.append({
            "split": split,
            "target": target,
            "horizon_minutes": horizon,
            "model": method,
            **result,
        })

metrics = pd.DataFrame(metric_rows)
per_vm_metrics = pd.DataFrame(per_vm_rows)

metrics_path = (
    METRICS_DIR / "cross_vm_statistical_metrics_1139_v3.csv"
)

per_vm_path = (
    METRICS_DIR / "cross_vm_statistical_per_vm_metrics_1139_v3.csv"
)

metrics.to_csv(metrics_path, index=False)
per_vm_metrics.to_csv(per_vm_path, index=False)

# --------------------------------------------------
# Select statistical baseline using validation MAE.
# Save selected names for later model comparisons.
# --------------------------------------------------

selection = {}

for target in target_names:
    for horizon in [15, 30, 60]:
        subset = metrics[
            (metrics["split"] == "validation")
            & (metrics["target"] == target)
            & (metrics["horizon_minutes"] == horizon)
        ]

        scores = {
            row["model"]: float(row["MAE"])
            for _, row in subset.iterrows()
        }

        selected = min(scores, key=scores.get)

        selection[f"{target}_{horizon}m"] = {
            "selected_baseline": selected,
            "validation_scores": scores,
        }

# --------------------------------------------------
# Save exact valid forecast windows for ML evaluation.
# --------------------------------------------------

window_path = (
    PRED_DIR / "cross_vm_eval_windows_1139_v3.npz"
)

np.savez_compressed(
    window_path,
    validation_indices=np.asarray(val_idx, dtype=np.int32),
    test_indices=np.asarray(test_idx, dtype=np.int32),
    target_times=target_times,
    horizons=np.asarray(HORIZONS, dtype=np.int32),
    target_names=np.asarray(target_names),
    valid_mask=valid_mask,
    history_valid_mask=history_valid_mask,
    lookback=np.asarray(LOOKBACK),
    mase_scales=np.asarray([
        mase_scales[target] for target in target_names
    ]),
)

selection_path = (
    METRICS_DIR / "cross_vm_baseline_selection_1139_v3.json"
)

with open(selection_path, "w") as f:
    json.dump(selection, f, indent=4)

# --------------------------------------------------
# Report
# --------------------------------------------------

print("\n" + "=" * 70)
print("EXPANDED STATISTICAL BASELINE RESULTS")
print("=" * 70)

for split in ["validation", "test"]:
    print(f"\n{split.upper()}")

    subset = metrics[metrics["split"] == split]

    print(
        subset[
            [
                "target", "horizon_minutes", "model", "samples",
                "MAE", "RMSE", "MASE_train_scale", "R2"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

print("\nVALIDATION-SELECTED BASELINES")
for key, value in selection.items():
    print(key, "->", value["selected_baseline"])

print("\nVALIDATION/TEST VALID WINDOWS")
print("Validation:", int(valid_mask[0].sum()))
print("Test:", int(valid_mask[1].sum()))

print("\nSaved pooled metrics:", metrics_path)
print("Saved per-VM metrics:", per_vm_path)
print("Saved evaluation windows:", window_path)
print("Saved baseline selections:", selection_path)

print("\nTotal runtime:", round(time.time() - start_time, 2), "seconds")
print("\nEXPANDED BASELINE EXPERIMENT COMPLETE")
