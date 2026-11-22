import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
SELECTION_PATH = ROOT / "results/metrics/cross_vm_baseline_selection_1139_v3.json"

MODEL_DIR = ROOT / "checkpoints/cross_vm_xgboost_1139"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

for p in [MODEL_DIR, METRICS_DIR, PRED_DIR]:
    p.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12
HORIZONS = [3, 6, 12]
TRAIN_STRIDE = 6
N_ESTIMATORS = 350

# --------------------------------------------------
# Load data
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"]
vm_ids = d["vm_ids"].astype(str)
timestamps = d["timestamps"]
feature_names = [str(v) for v in d["feature_names"]]

with open(SPLIT_PATH) as f:
    cfg = json.load(f)

with open(SELECTION_PATH) as f:
    baseline_selection = json.load(f)

windows_file = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = windows_file["valid_mask"]

train_indices = cfg["train_indices"]
val_indices = cfg["validation_indices"]
test_indices = cfg["test_indices"]

train_end = cfg["train_target_range"][1]
val_start, val_end = cfg["validation_target_range"]
test_start, test_end = cfg["test_target_range"]

target_names = ["cpu_usage_pct", "memory_usage_gb"]
target_indices = {
    name: feature_names.index(name) for name in target_names
}

mase_scales = {
    name: float(windows_file["mase_scales"][i])
    for i, name in enumerate(target_names)
}

assert X.shape == (1139, 8640, 9)
assert valid_mask.shape == (2, 171, 3, 2592, 2)
assert len(train_indices) == 797
assert len(val_indices) == 171
assert len(test_indices) == 171

assert set(train_indices).isdisjoint(val_indices)
assert set(train_indices).isdisjoint(test_indices)
assert set(val_indices).isdisjoint(test_indices)

# --------------------------------------------------
# Feature construction
# 12 x 9 lag values + 6 x 9 summary features = 162
# --------------------------------------------------

def make_features(history):
    flat = history.reshape(len(history), -1)

    means = history.mean(axis=1)
    stds = history.std(axis=1)
    minimums = history.min(axis=1)
    maximums = history.max(axis=1)
    latest = history[:, -1, :]
    changes = history[:, -1, :] - history[:, 0, :]

    return np.concatenate(
        [flat, means, stds, minimums, maximums, latest, changes],
        axis=1
    ).astype(np.float32, copy=False)


def build_vm_batch(vm_idx, target_times, horizon, target_idx):
    target_times = np.asarray(target_times, dtype=np.int64)

    origins = target_times - horizon
    starts = origins - LOOKBACK + 1

    history_indices = (
        starts[:, None] + np.arange(LOOKBACK)[None, :]
    )

    histories = X[vm_idx, history_indices, :]

    if not np.isfinite(histories).all():
        raise RuntimeError(
            "Invalid history passed to build_vm_batch; "
            "check the evaluation mask."
        )

    actual = X[vm_idx, target_times, target_idx].astype(np.float32)

    if not np.isfinite(actual).all():
        raise RuntimeError("Invalid target passed to build_vm_batch.")

    baseline = {
        "persistence": histories[:, -1, target_idx].astype(np.float32),
        "moving_average": histories[:, :, target_idx].mean(axis=1).astype(np.float32),
    }

    # EWMA with the same alpha as the statistical baseline.
    ewma = histories[:, 0, target_idx].astype(np.float64).copy()

    for step in range(1, LOOKBACK):
        ewma = (
            0.3 * histories[:, step, target_idx]
            + 0.7 * ewma
        )

    baseline["ewma"] = ewma.astype(np.float32)

    features = make_features(histories)

    return features, actual, baseline


def build_training_data(target_idx, horizon):
    feature_batches = []
    target_batches = []

    for vm_idx in train_indices:
        # Deterministic phase offset avoids identical sampling phases
        # across every VM.
        first_target = LOOKBACK + horizon - 1 + (vm_idx % TRAIN_STRIDE)

        target_times = np.arange(
            first_target, train_end, TRAIN_STRIDE,
            dtype=np.int32
        )

        origins = target_times - horizon
        starts = origins - LOOKBACK + 1

        history_indices = (
            starts[:, None] + np.arange(LOOKBACK)[None, :]
        )

        histories = X[vm_idx, history_indices, :]
        actual = X[vm_idx, target_times, target_idx]

        valid = (
            np.isfinite(histories).all(axis=(1, 2))
            & np.isfinite(actual)
        )

        if not valid.any():
            continue

        histories = histories[valid]
        actual = actual[valid]

        feature_batches.append(make_features(histories))
        target_batches.append(actual.astype(np.float32))

    if not feature_batches:
        raise RuntimeError("No valid training batches.")

    features = np.concatenate(feature_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)

    del feature_batches, target_batches
    gc.collect()

    return features, targets


def build_evaluation_data(split_position, indices, target_idx,
                          horizon_position, horizon, split_name):

    feature_batches = []
    target_batches = []
    baseline_batches = []
    vm_batches = []
    timestamp_batches = []

    start = val_start if split_name == "validation" else test_start

    for local_idx, vm_idx in enumerate(indices):

        valid_positions = np.flatnonzero(
            valid_mask[
                split_position,
                local_idx,
                horizon_position,
                :,
                target_position
            ]
        )

        target_times = start + valid_positions

        if len(target_times) == 0:
            continue

        features, actual, baseline = build_vm_batch(
            vm_idx, target_times, horizon, target_idx
        )

        feature_batches.append(features)
        target_batches.append(actual)
        baseline_batches.append(baseline)

        vm_batches.append(
            np.full(len(actual), str(vm_ids[vm_idx]), dtype=object)
        )
        timestamp_batches.append(target_times)

    features = np.concatenate(feature_batches, axis=0)
    targets = np.concatenate(target_batches)
    vm_labels = np.concatenate(vm_batches)
    target_times = np.concatenate(timestamp_batches)

    baseline_values = {
        name: np.concatenate([
            batch[name] for batch in baseline_batches
        ])
        for name in ["persistence", "moving_average", "ewma"]
    }

    return features, targets, vm_labels, target_times, baseline_values


def evaluate_predictions(actual, predicted, target):
    errors = predicted - actual
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted))

    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mae / mase_scales[target],
        "R2": r2,
    }


def macro_vm_mae(vm_labels, actual, predicted):
    vm_errors = []

    for vm_id in np.unique(vm_labels):
        mask = vm_labels == vm_id
        vm_errors.append(
            mean_absolute_error(actual[mask], predicted[mask])
        )

    return float(np.mean(vm_errors))


print("=" * 70)
print("EXPANDED CROSS-VM XGBOOST")
print("=" * 70)
print("Dataset:", X.shape)
print("Train/validation/test VMs:", 797, 171, 171)
print("Training stride:", TRAIN_STRIDE)
print("Feature count:", 162)
print("Training-only MASE scales:", mase_scales)

# --------------------------------------------------
# Train and evaluate six models
# --------------------------------------------------

metric_rows = []
per_vm_rows = []
overall_start = time.time()

for target_position, target in enumerate(target_names):

    target_idx = target_indices[target]

    for horizon_position, horizon in enumerate(HORIZONS):

        horizon_minutes = horizon * 5

        print("\n" + "=" * 70)
        print(f"{target} | {horizon_minutes} MINUTES")
        print("=" * 70)

        # Training examples only from training VMs.
        train_X, train_y = build_training_data(target_idx, horizon)

        # Validation examples use saved exact valid-window mask.
        val_X, val_y, val_vm, val_times, val_baselines = (
            build_evaluation_data(
                0, val_indices, target_idx,
                horizon_position, horizon, "validation"
            )
        )

        print(
            f"Samples | train={len(train_y):,} "
            f"validation={len(val_y):,}"
        )

        model = XGBRegressor(
            n_estimators=N_ESTIMATORS,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            objective="reg:squarederror",
            eval_metric="mae",
            early_stopping_rounds=25,
            tree_method="hist",
            max_bin=128,
            n_jobs=4,
            random_state=42,
            verbosity=0,
        )

        start = time.time()

        model.fit(
            train_X,
            train_y,
            eval_set=[(val_X, val_y)],
            verbose=False,
        )

        training_seconds = time.time() - start

        val_pred = model.predict(val_X)

        selected_baseline = baseline_selection[
            f"{target}_{horizon_minutes}m"
        ]["selected_baseline"]

        val_baseline = val_baselines[selected_baseline]

        val_result = evaluate_predictions(
            val_y, val_pred, target
        )
        val_base_result = evaluate_predictions(
            val_y, val_baseline, target
        )

        val_improvement = (
            100.0 *
            (val_base_result["MAE"] - val_result["MAE"])
            / val_base_result["MAE"]
        )

        print(
            f"Best iteration: {model.best_iteration + 1} | "
            f"Train time: {training_seconds:.2f}s"
        )
        print(
            f"VALIDATION | XGB MAE={val_result['MAE']:.5f} | "
            f"Baseline MAE={val_base_result['MAE']:.5f} | "
            f"Improvement={val_improvement:.2f}%"
        )

        metric_rows.append({
            "target": target,
            "horizon_minutes": horizon_minutes,
            "split": "validation",
            "model": "xgboost",
            **val_result,
            "macro_VM_MAE": macro_vm_mae(
                val_vm, val_y, val_pred
            ),
            "selected_baseline": selected_baseline,
            "baseline_MAE": val_base_result["MAE"],
            "baseline_RMSE": val_base_result["RMSE"],
            "MAE_improvement_pct": val_improvement,
            "best_iteration": int(model.best_iteration + 1),
            "training_seconds": training_seconds,
        })

        # Save model.
        model_path = MODEL_DIR / (
            f"{target}_{horizon_minutes}m.json"
        )
        model.save_model(model_path)

        # Per-VM validation results.
        for vm_id in np.unique(val_vm):
            vm_mask = val_vm == vm_id

            xgb_vm = evaluate_predictions(
                val_y[vm_mask], val_pred[vm_mask], target
            )
            baseline_vm = evaluate_predictions(
                val_y[vm_mask],
                val_baseline[vm_mask],
                target
            )

            per_vm_rows.append({
                "target": target,
                "horizon_minutes": horizon_minutes,
                "split": "validation",
                "vm_id": vm_id,
                "xgboost_MAE": xgb_vm["MAE"],
                "xgboost_RMSE": xgb_vm["RMSE"],
                "baseline_MAE": baseline_vm["MAE"],
                "MAE_improvement_pct": (
                    100.0 *
                    (baseline_vm["MAE"] - xgb_vm["MAE"])
                    / baseline_vm["MAE"]
                    if baseline_vm["MAE"] > 1e-12 else np.nan
                ),
            })

        # Free training and validation matrices before test evaluation.
        del train_X, train_y, val_X, val_y
        del val_vm, val_times, val_baselines
        gc.collect()

        # Test cohort: used only after training and model selection.
        test_X, test_y, test_vm, test_times, test_baselines = (
            build_evaluation_data(
                1, test_indices, target_idx,
                horizon_position, horizon, "test"
            )
        )

        test_pred = model.predict(test_X)
        test_baseline = test_baselines[selected_baseline]

        test_result = evaluate_predictions(
            test_y, test_pred, target
        )
        test_base_result = evaluate_predictions(
            test_y, test_baseline, target
        )

        test_improvement = (
            100.0 *
            (test_base_result["MAE"] - test_result["MAE"])
            / test_base_result["MAE"]
        )

        test_macro_mae = macro_vm_mae(
            test_vm, test_y, test_pred
        )
        baseline_macro_mae = macro_vm_mae(
            test_vm, test_y, test_baseline
        )

        print(
            f"TEST | XGB MAE={test_result['MAE']:.5f} | "
            f"Baseline MAE={test_base_result['MAE']:.5f} | "
            f"Improvement={test_improvement:.2f}%"
        )
        print(
            f"TEST macro-VM MAE | XGB={test_macro_mae:.5f} | "
            f"Baseline={baseline_macro_mae:.5f}"
        )
        print(
            f"TEST RMSE={test_result['RMSE']:.5f} | "
            f"R2={test_result['R2']:.5f}"
        )

        metric_rows.append({
            "target": target,
            "horizon_minutes": horizon_minutes,
            "split": "test",
            "model": "xgboost",
            **test_result,
            "macro_VM_MAE": test_macro_mae,
            "selected_baseline": selected_baseline,
            "baseline_MAE": test_base_result["MAE"],
            "baseline_RMSE": test_base_result["RMSE"],
            "MAE_improvement_pct": test_improvement,
            "best_iteration": int(model.best_iteration + 1),
            "training_seconds": training_seconds,
        })

        for vm_id in np.unique(test_vm):
            vm_mask = test_vm == vm_id

            xgb_vm = evaluate_predictions(
                test_y[vm_mask], test_pred[vm_mask], target
            )
            baseline_vm = evaluate_predictions(
                test_y[vm_mask],
                test_baseline[vm_mask],
                target
            )

            per_vm_rows.append({
                "target": target,
                "horizon_minutes": horizon_minutes,
                "split": "test",
                "vm_id": vm_id,
                "xgboost_MAE": xgb_vm["MAE"],
                "xgboost_RMSE": xgb_vm["RMSE"],
                "baseline_MAE": baseline_vm["MAE"],
                "MAE_improvement_pct": (
                    100.0 *
                    (baseline_vm["MAE"] - xgb_vm["MAE"])
                    / baseline_vm["MAE"]
                    if baseline_vm["MAE"] > 1e-12 else np.nan
                ),
            })

        # Save feature importances.
        importance_df = pd.DataFrame({
            "feature_index": np.arange(len(feature_names) * 18),
            "importance": model.feature_importances_,
        })

        # Free test data.
        del test_X, test_y, test_vm, test_times
        del test_pred, test_baselines, test_baseline
        del model, importance_df
        gc.collect()

# --------------------------------------------------
# Save results
# --------------------------------------------------

metrics = pd.DataFrame(metric_rows)
per_vm = pd.DataFrame(per_vm_rows)

metrics_path = METRICS_DIR / "cross_vm_xgboost_metrics_1139_v3.csv"
per_vm_path = METRICS_DIR / "cross_vm_xgboost_per_vm_metrics_1139_v3.csv"

metrics.to_csv(metrics_path, index=False)
per_vm.to_csv(per_vm_path, index=False)

print("\n" + "=" * 70)
print("EXPANDED XGBOOST SUMMARY")
print("=" * 70)

print(
    metrics[
        [
            "target", "horizon_minutes", "split",
            "samples", "MAE", "RMSE", "macro_VM_MAE",
            "MASE_train_scale", "R2",
            "selected_baseline", "baseline_MAE",
            "MAE_improvement_pct", "best_iteration"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nTotal runtime:", round(time.time() - overall_start, 2), "seconds")
print("Metrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
print("\nEXPANDED XGBOOST COMPLETED")
