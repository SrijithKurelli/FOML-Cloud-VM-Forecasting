import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split.json"
BASELINE_PATH = ROOT / "results/predictions/cross_vm_statistical_predictions.csv"

MODEL_DIR = ROOT / "checkpoints/cross_vm_xgboost"
PRED_DIR = ROOT / "results/predictions"
METRICS_DIR = ROOT / "results/metrics"

LOOKBACK = 12
HORIZONS = [3, 6, 12]
TRAIN_STRIDE = 3
N_ESTIMATORS = 500

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load data and experimental configuration
# --------------------------------------------------

data_file = np.load(DATA_PATH, allow_pickle=True)
X = data_file["data"]
vm_ids = data_file["vm_ids"].astype(str)
timestamps = data_file["timestamps"]
feature_names = [str(v) for v in data_file["feature_names"]]

with open(SPLIT_PATH, "r") as f:
    config = json.load(f)

train_indices = config["train_indices"]
val_indices = config["validation_indices"]
test_indices = config["test_indices"]

train_end = config["train_target_range"][1]
val_start, val_end = config["validation_target_range"]
test_start, test_end = config["test_target_range"]

assert val_start == test_start and val_end == test_end
assert set(train_indices).isdisjoint(val_indices)
assert set(train_indices).isdisjoint(test_indices)
assert set(val_indices).isdisjoint(test_indices)

def find_feature_index(name):
    for i, feature in enumerate(feature_names):
        normalized = re.sub(r"[^a-z0-9]", "", feature.lower())
        if name in normalized and "usage" in normalized:
            return i
    raise ValueError(f"Cannot find target feature: {name}")

target_indices = {
    "cpu_usage_pct": find_feature_index("cpu"),
    "memory_usage_gb": find_feature_index("memory"),
}

# MASE scales computed solely from training VMs.
mase_scales = {}

for target, feature_idx in target_indices.items():
    train_values = X[train_indices, :train_end, feature_idx]
    differences = np.abs(np.diff(train_values, axis=1))
    valid_differences = differences[np.isfinite(differences)]
    mase_scales[target] = float(valid_differences.mean())

# --------------------------------------------------
# Feature construction
# --------------------------------------------------

def make_feature_vector(history):
    # 12 observations x 9 features = 108 lag features.
    flattened = history.reshape(-1)

    # Additional temporal summary statistics.
    means = history.mean(axis=0)
    stds = history.std(axis=0)
    minimums = history.min(axis=0)
    maximums = history.max(axis=0)
    latest = history[-1]
    changes = history[-1] - history[0]

    return np.concatenate([
        flattened,
        means,
        stds,
        minimums,
        maximums,
        latest,
        changes,
    ]).astype(np.float32)


feature_labels = []

for lag in range(LOOKBACK):
    for feature in feature_names:
        feature_labels.append(f"lag_{lag}_{feature}")

for statistic in ["mean", "std", "min", "max", "latest", "change"]:
    for feature in feature_names:
        feature_labels.append(f"{statistic}_{feature}")

assert len(feature_labels) == 162

def create_examples(indices, start, end, horizon, target_idx, stride):
    features = []
    targets = []
    metadata = []

    first_target = max(start, LOOKBACK + horizon - 1)

    for vm_idx in indices:
        for target_time in range(first_target, end, stride):
            origin = target_time - horizon
            history_start = origin - LOOKBACK + 1

            if history_start < 0:
                continue

            history = X[vm_idx, history_start:origin + 1, :]

            if history.shape != (LOOKBACK, X.shape[2]):
                continue

            if not np.isfinite(history).all():
                continue

            actual = float(X[vm_idx, target_time, target_idx])

            if not np.isfinite(actual):
                continue

            features.append(make_feature_vector(history))
            targets.append(actual)

            metadata.append({
                "vm_id": str(vm_ids[vm_idx]),
                "vm_index": vm_idx,
                "origin_index": origin,
                "target_index": target_time,
                "target_timestamp": int(timestamps[target_time]),
            })

    if not features:
        raise RuntimeError(
            f"No samples: indices={indices}, horizon={horizon}"
        )

    return (
        np.stack(features),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(metadata),
    )

# --------------------------------------------------
# Evaluation utilities
# --------------------------------------------------

def calculate_metrics(actual, predicted, target):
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

baseline_df = pd.read_csv(BASELINE_PATH)

# Select the statistical baseline using validation MAE ONLY.
baseline_selection = {}

for target in target_indices:
    for horizon_minutes in [15, 30, 60]:
        horizon_rows = baseline_df[
            (baseline_df["split"] == "validation")
            & (baseline_df["target"] == target)
            & (baseline_df["horizon_minutes"] == horizon_minutes)
        ]

        baseline_scores = {}

        for model_name in ["persistence", "moving_average", "ewma"]:
            errors = (
                horizon_rows[model_name] - horizon_rows["actual"]
            ).abs()
            baseline_scores[model_name] = float(errors.mean())

        selected = min(baseline_scores, key=baseline_scores.get)
        baseline_selection[(target, horizon_minutes)] = selected

        print(
            f"Validation-selected baseline | {target} | "
            f"{horizon_minutes}m: {selected}"
        )

# --------------------------------------------------
# Train six XGBoost models
# --------------------------------------------------

prediction_rows = []
metric_rows = []
per_vm_rows = []
importance_rows = []

print("\n" + "=" * 70)
print("CROSS-VM XGBOOST TRAINING")
print("=" * 70)
print("Input shape:", X.shape)
print("Features:", len(feature_labels))
print("Training VMs:", len(train_indices))
print("Validation VMs:", len(val_indices))
print("Test VMs:", len(test_indices))

overall_start = time.time()

for target, target_idx in target_indices.items():
    for horizon in HORIZONS:
        horizon_minutes = horizon * 5

        print("\n" + "-" * 65)
        print(f"TARGET: {target} | HORIZON: {horizon_minutes} minutes")

        train_X, train_y, _ = create_examples(
            train_indices, LOOKBACK + horizon - 1,
            train_end, horizon, target_idx, TRAIN_STRIDE
        )

        val_X, val_y, val_meta = create_examples(
            val_indices, val_start, val_end,
            horizon, target_idx, 1
        )

        test_X, test_y, test_meta = create_examples(
            test_indices, test_start, test_end,
            horizon, target_idx, 1
        )

        print(
            f"Samples: train={len(train_y)}, "
            f"validation={len(val_y)}, test={len(test_y)}"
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
            n_jobs=6,
            random_state=42,
            verbosity=0,
        )

        start_time = time.time()

        model.fit(
            train_X,
            train_y,
            eval_set=[(val_X, val_y)],
            verbose=False,
        )

        training_seconds = time.time() - start_time
        best_iteration = int(model.best_iteration)

        safe_target = target.replace("/", "_")
        model_path = MODEL_DIR / f"{safe_target}_{horizon_minutes}m.json"
        model.save_model(model_path)

        print(
            f"Best iteration: {best_iteration + 1} | "
            f"Training time: {training_seconds:.2f}s"
        )

        baseline_name = baseline_selection[(target, horizon_minutes)]

        for split_name, features, actual, meta in [
            ("validation", val_X, val_y, val_meta),
            ("test", test_X, test_y, test_meta),
        ]:
            predicted = model.predict(features)

            pred_df = meta.copy()
            pred_df["split"] = split_name
            pred_df["target"] = target
            pred_df["horizon_steps"] = horizon
            pred_df["horizon_minutes"] = horizon_minutes
            pred_df["actual"] = actual
            pred_df["xgboost"] = predicted

            # Match the exact baseline forecasting windows.
            keys = [
                "split", "vm_id", "target",
                "horizon_minutes", "origin_index", "target_index"
            ]

            reference = baseline_df[
                (baseline_df["split"] == split_name)
                & (baseline_df["target"] == target)
                & (baseline_df["horizon_minutes"] == horizon_minutes)
            ][keys + [baseline_name, "actual"]].copy()
            # CSV inference may load numeric VM IDs as integers,
            # whereas prediction metadata stores them as strings.
            reference["vm_id"] = reference["vm_id"].astype(str)
            pred_df["vm_id"] = pred_df["vm_id"].astype(str)


            merged = pred_df.merge(
                reference,
                on=keys,
                how="inner",
                suffixes=("", "_baseline"),
                validate="one_to_one",
            )

            if len(merged) != len(pred_df):
                raise RuntimeError(
                    f"Baseline alignment mismatch: {split_name}, "
                    f"{target}, {horizon_minutes}m: "
                    f"{len(merged)} vs {len(pred_df)}"
                )

            if not np.allclose(
                merged["actual"].to_numpy(),
                merged["actual_baseline"].to_numpy(),
                rtol=0,
                atol=1e-6
            ):
                raise RuntimeError("Actual target mismatch.")

            result = calculate_metrics(
                merged["actual"].to_numpy(),
                merged["xgboost"].to_numpy(),
                target
            )

            baseline_metrics = calculate_metrics(
                merged["actual"].to_numpy(),
                merged[baseline_name].to_numpy(),
                target
            )

            improvement = (
                100.0 *
                (baseline_metrics["MAE"] - result["MAE"])
                / baseline_metrics["MAE"]
            )

            metric_rows.append({
                "target": target,
                "horizon_minutes": horizon_minutes,
                "split": split_name,
                "model": "xgboost",
                **result,
                "selected_baseline": baseline_name,
                "baseline_MAE": baseline_metrics["MAE"],
                "baseline_RMSE": baseline_metrics["RMSE"],
                "baseline_R2": baseline_metrics["R2"],
                "MAE_improvement_vs_selected_baseline_pct": improvement,
                "best_iteration": best_iteration + 1,
                "training_seconds": training_seconds,
            })

            print(
                f"{split_name.upper()} | "
                f"MAE={result['MAE']:.5f} | "
                f"RMSE={result['RMSE']:.5f} | "
                f"R2={result['R2']:.5f} | "
                f"MAE improvement vs {baseline_name}="
                f"{improvement:.2f}%"
            )

            pred_df["selected_baseline"] = merged[
                baseline_name
            ].to_numpy()
            pred_df["baseline_name"] = baseline_name
            pred_df["MAE_improvement_vs_baseline_pct"] = improvement

            prediction_rows.extend(pred_df.to_dict("records"))

            for vm_id, vm_group in merged.groupby("vm_id"):
                vm_result = calculate_metrics(
                    vm_group["actual"].to_numpy(),
                    vm_group["xgboost"].to_numpy(),
                    target
                )

                baseline_vm = calculate_metrics(
                    vm_group["actual"].to_numpy(),
                    vm_group[baseline_name].to_numpy(),
                    target
                )

                per_vm_rows.append({
                    "target": target,
                    "horizon_minutes": horizon_minutes,
                    "split": split_name,
                    "vm_id": vm_id,
                    **vm_result,
                    "selected_baseline": baseline_name,
                    "baseline_MAE": baseline_vm["MAE"],
                    # Percentage improvement is undefined when the
                    # baseline has exactly zero error for this VM.
                    "MAE_improvement_pct": (
                        100.0 * (baseline_vm["MAE"] - vm_result["MAE"])
                        / baseline_vm["MAE"]
                        if baseline_vm["MAE"] > 1e-12
                        else float("nan")
                    ),
                })

        for feature_name, importance in zip(
            feature_labels, model.feature_importances_
        ):
            importance_rows.append({
                "target": target,
                "horizon_minutes": horizon_minutes,
                "feature": feature_name,
                "importance": float(importance),
            })

# --------------------------------------------------
# Save final experiment outputs
# --------------------------------------------------

predictions = pd.DataFrame(prediction_rows)
metrics = pd.DataFrame(metric_rows)
per_vm = pd.DataFrame(per_vm_rows)
importances = pd.DataFrame(importance_rows)

pred_path = PRED_DIR / "cross_vm_xgboost_predictions.csv"
metric_path = METRICS_DIR / "cross_vm_xgboost_metrics.csv"
per_vm_path = METRICS_DIR / "cross_vm_xgboost_per_vm_metrics.csv"
importance_path = METRICS_DIR / "cross_vm_xgboost_feature_importance.csv"

predictions.to_csv(pred_path, index=False)
metrics.to_csv(metric_path, index=False)
per_vm.to_csv(per_vm_path, index=False)
importances.to_csv(importance_path, index=False)

print("\n" + "=" * 70)
print("CROSS-VM XGBOOST RESULTS")
print("=" * 70)
print(metrics[
    [
        "target", "horizon_minutes", "split", "samples",
        "MAE", "RMSE", "MASE_train_scale", "R2",
        "selected_baseline", "baseline_MAE",
        "MAE_improvement_vs_selected_baseline_pct"
    ]
].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

print("\nTop 10 features by model:")
for (target, horizon), group in importances.groupby(
    ["target", "horizon_minutes"]
):
    print(f"\n{target} | {horizon} min")
    print(
        group.nlargest(10, "importance")[
            ["feature", "importance"]
        ].to_string(index=False)
    )

print("\nTotal experiment time:", round(time.time() - overall_start, 2), "seconds")
print("\nSaved predictions:", pred_path)
print("Saved metrics:", metric_path)
print("Saved per-VM metrics:", per_vm_path)
print("Saved feature importance:", importance_path)
print("\nCROSS-VM XGBOOST COMPLETED")
