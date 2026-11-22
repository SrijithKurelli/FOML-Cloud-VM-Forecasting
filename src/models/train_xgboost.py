from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"

RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

MODEL_DIR = ROOT / "checkpoints/xgboost"

for directory in [METRICS_DIR, PREDICTIONS_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12
HORIZONS = [3, 6, 12]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

TRAIN_STRIDE = 3
EVAL_STRIDE = 1

SEED = 42


def make_feature_names(feature_names):

    names = []

    for lag in range(LOOKBACK):
        for feature in feature_names:
            names.append(f"lag_{lag}_{feature}")

    for stat in ["mean", "std", "min", "max", "last", "slope"]:
        for feature in feature_names:
            names.append(f"{stat}_{feature}")

    return names


def create_examples(
    data,
    vm_ids,
    feature_names,
    target_idx,
    horizon,
    start_time,
    end_time,
    stride
):
    """
    Create rolling-origin forecasting examples.

    For a target at time t:
        origin = t - horizon
        history = [origin - LOOKBACK + 1, ..., origin]

    All input observations are historical relative to the target.
    """

    X_rows = []
    y_values = []
    vm_indices = []
    target_indices = []

    vm_scales = []

    # Training-only one-step naive scale for each VM.
    for vm_index in range(len(vm_ids)):

        values = data[vm_index, :int(data.shape[1] * TRAIN_RATIO), target_idx]

        valid_pairs = (
            np.isfinite(values[:-1]) &
            np.isfinite(values[1:])
        )

        differences = np.abs(
            values[1:][valid_pairs] -
            values[:-1][valid_pairs]
        )

        scale = (
            float(differences.mean())
            if len(differences) else np.nan
        )

        vm_scales.append(scale)

    # Coefficients for calculating a linear trend over 12 points.
    time_axis = np.arange(LOOKBACK, dtype=np.float32)
    centered_time = time_axis - time_axis.mean()
    denominator = np.sum(centered_time ** 2)

    min_target_time = LOOKBACK - 1 + horizon
    effective_start = max(start_time, min_target_time)

    for vm_index, vm_id in enumerate(vm_ids):

        vm_data = data[vm_index]

        for target_time in range(
            effective_start,
            end_time,
            stride
        ):

            origin = target_time - horizon
            history_start = origin - LOOKBACK + 1

            history = vm_data[
                history_start:origin + 1
            ]

            if history.shape != (LOOKBACK, len(feature_names)):
                continue

            # Use identical complete-feature windows across models.
            if not np.isfinite(history).all():
                continue

            target = vm_data[target_time, target_idx]

            if not np.isfinite(target):
                continue

            means = history.mean(axis=0)
            stds = history.std(axis=0)
            minima = history.min(axis=0)
            maxima = history.max(axis=0)
            latest = history[-1]

            slopes = (
                centered_time[:, None] *
                (history - means)
            ).sum(axis=0) / denominator

            row = np.concatenate([
                history.reshape(-1),
                means,
                stds,
                minima,
                maxima,
                latest,
                slopes
            ])

            X_rows.append(row)
            y_values.append(float(target))
            vm_indices.append(vm_index)
            target_indices.append(target_time)

    if not X_rows:
        raise RuntimeError(
            f"No examples created for horizon {horizon}"
        )

    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y_values, dtype=np.float32),
        np.asarray(vm_indices, dtype=np.int32),
        np.asarray(target_indices, dtype=np.int32),
        np.asarray(vm_scales, dtype=np.float64)
    )


def calculate_metrics(y_true, y_pred, vm_indices, vm_scales):

    errors = y_true - y_pred
    absolute_errors = np.abs(errors)

    scales = vm_scales[vm_indices]

    valid_scales = np.isfinite(scales) & (scales > 0)

    mase = (
        float(np.mean(
            absolute_errors[valid_scales] / scales[valid_scales]
        ))
        if valid_scales.any() else np.nan
    )

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "MASE": mase,
        "R2": float(r2_score(y_true, y_pred)),
        "samples": int(len(y_true))
    }


def main():

    start = time.time()

    dataset = np.load(DATA_PATH, allow_pickle=False)

    data = dataset["data"].astype(np.float32)
    vm_ids = dataset["vm_ids"].astype(str)
    feature_names = dataset["feature_names"].astype(str).tolist()
    target_names = dataset["target_names"].astype(str).tolist()

    n_vms, n_steps, n_features = data.shape

    train_end = int(n_steps * TRAIN_RATIO)
    val_end = int(n_steps * (TRAIN_RATIO + VAL_RATIO))

    baseline_path = METRICS_DIR / "persistence_baseline_metrics.csv"

    baseline = pd.read_csv(baseline_path)

    rows = []

    print("=" * 70)
    print("XGBOOST MULTI-HORIZON FORECASTING")
    print("=" * 70)

    print("Data shape:", data.shape)
    print("Training samples use stride:", TRAIN_STRIDE)
    print("Evaluation samples use stride:", EVAL_STRIDE)

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"HORIZON: {horizon * 5} MINUTES")
        print("=" * 70)

        for target in target_names:

            target_idx = feature_names.index(target)

            print(f"\nPreparing data: {target}")

            X_train, y_train, vm_train, _, scales = create_examples(
                data, vm_ids, feature_names, target_idx,
                horizon, 0, train_end, TRAIN_STRIDE
            )

            X_val, y_val, vm_val, _, _ = create_examples(
                data, vm_ids, feature_names, target_idx,
                horizon, train_end, val_end, EVAL_STRIDE
            )

            X_test, y_test, vm_test, test_times, _ = create_examples(
                data, vm_ids, feature_names, target_idx,
                horizon, val_end, n_steps, EVAL_STRIDE
            )

            print(
                f"Training: {len(y_train):,} | "
                f"Validation: {len(y_val):,} | "
                f"Test: {len(y_test):,}"
            )

            model = XGBRegressor(
                objective="reg:squarederror",
                n_estimators=350,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=5.0,
                tree_method="hist",
                max_bin=256,
                n_jobs=6,
                random_state=SEED,
                eval_metric="mae",
                early_stopping_rounds=25
            )

            print("Training model...")

            train_start = time.time()

            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )

            training_seconds = time.time() - train_start

            inference_start = time.time()

            val_predictions = model.predict(X_val)
            test_predictions = model.predict(X_test)

            inference_seconds = time.time() - inference_start

            val_metrics = calculate_metrics(
                y_val, val_predictions, vm_val, scales
            )

            test_metrics = calculate_metrics(
                y_test, test_predictions, vm_test, scales
            )

            model_name = f"xgb_{target}_{horizon * 5}m"

            model_path = MODEL_DIR / f"{model_name}.json"
            model.save_model(str(model_path))

            # Save held-out test predictions for later plots.
            prediction_path = (
                PREDICTIONS_DIR / f"{model_name}_test.npz"
            )

            np.savez_compressed(
                prediction_path,
                y_true=y_test,
                y_pred=test_predictions,
                vm_ids=vm_ids[vm_test],
                target_indices=test_times,
                horizon_minutes=horizon * 5
            )

            # Feature importance
            names = make_feature_names(feature_names)

            importance = pd.DataFrame({
                "feature": names,
                "importance": model.feature_importances_
            }).sort_values(
                "importance", ascending=False
            )

            importance.to_csv(
                RESULTS_DIR / f"{model_name}_importance.csv",
                index=False
            )

            for split, metrics in [
                ("validation", val_metrics),
                ("test", test_metrics)
            ]:

                baseline_row = baseline[
                    (baseline["split"] == split) &
                    (baseline["target"] == target) &
                    (baseline["horizon_minutes"] == horizon * 5)
                ]

                baseline_mae = (
                    float(baseline_row.iloc[0]["MAE"])
                    if not baseline_row.empty else np.nan
                )

                improvement = (
                    (baseline_mae - metrics["MAE"]) /
                    baseline_mae * 100
                    if np.isfinite(baseline_mae) and baseline_mae > 0
                    else np.nan
                )

                rows.append({
                    "model": "XGBoost",
                    "target": target,
                    "horizon_minutes": horizon * 5,
                    "split": split,
                    **metrics,
                    "persistence_MAE": baseline_mae,
                    "MAE_improvement_vs_persistence_pct": improvement,
                    "best_iteration": int(model.best_iteration),
                    "training_seconds": training_seconds,
                    "inference_seconds": inference_seconds,
                    "model_file": str(model_path)
                })

            print(
                f"Best iteration: {model.best_iteration}"
            )

            print(
                f"Validation MAE: {val_metrics['MAE']:.6f} | "
                f"RMSE: {val_metrics['RMSE']:.6f} | "
                f"R2: {val_metrics['R2']:.6f}"
            )

            print(
                f"Test MAE: {test_metrics['MAE']:.6f} | "
                f"RMSE: {test_metrics['RMSE']:.6f} | "
                f"R2: {test_metrics['R2']:.6f}"
            )

            print(
                "MAE improvement vs persistence: "
                f"{rows[-1]['MAE_improvement_vs_persistence_pct']:.2f}%"
            )

            print(f"Training time: {training_seconds:.2f} sec")

            # Free memory between models.
            del model
            del X_train, X_val, X_test
            del y_train, y_val, y_test
            del val_predictions, test_predictions

    results = pd.DataFrame(rows)

    output = METRICS_DIR / "xgboost_metrics.csv"
    results.to_csv(output, index=False)

    summary = {
        "models_trained": len(rows) // 2,
        "targets": target_names,
        "horizons_minutes": [h * 5 for h in HORIZONS],
        "train_stride": TRAIN_STRIDE,
        "evaluation_stride": EVAL_STRIDE,
        "elapsed_seconds": round(time.time() - start, 2),
        "metrics_file": str(output)
    }

    with open(
        RESULTS_DIR / "xgboost_summary.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("XGBOOST EXPERIMENT COMPLETED")
    print("=" * 70)

    print(results[[
        "target",
        "horizon_minutes",
        "split",
        "MAE",
        "RMSE",
        "MASE",
        "R2",
        "MAE_improvement_vs_persistence_pct"
    ]].to_string(index=False))

    print("\nElapsed seconds:", summary["elapsed_seconds"])
    print("Metrics saved:", output)


if __name__ == "__main__":
    main()
