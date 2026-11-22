from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
)

OUT_DIR = ROOT / "results/metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12
HORIZONS = [3, 6, 12]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def main():

    dataset = np.load(DATA_PATH, allow_pickle=False)

    data = dataset["data"].astype(np.float32)
    vm_ids = dataset["vm_ids"].astype(str)
    features = dataset["feature_names"].astype(str).tolist()
    targets = dataset["target_names"].astype(str).tolist()

    n_vms, n_steps, n_features = data.shape

    train_end = int(n_steps * TRAIN_RATIO)
    val_end = int(n_steps * (TRAIN_RATIO + VAL_RATIO))

    print("=" * 65)
    print("PERSISTENCE BASELINE")
    print("=" * 65)

    print("Data shape:", data.shape)
    print("Training endpoint:", train_end)
    print("Validation endpoint:", val_end)
    print("Test endpoint:", n_steps)

    # Calculate training-only naive scales for MASE.
    scales = {}

    for target in targets:

        j = features.index(target)
        vm_scales = {}

        for i, vm_id in enumerate(vm_ids):

            train_values = data[i, :train_end, j]

            pair_mask = (
                np.isfinite(train_values[:-1]) &
                np.isfinite(train_values[1:])
            )

            differences = np.abs(
                train_values[1:][pair_mask] -
                train_values[:-1][pair_mask]
            )

            scale = (
                float(np.mean(differences))
                if len(differences) else np.nan
            )

            vm_scales[vm_id] = scale

        scales[target] = vm_scales

    results = []

    for split, lower, upper in [
        ("validation", train_end, val_end),
        ("test", val_end, n_steps)
    ]:

        for target in targets:

            target_idx = features.index(target)

            for horizon in HORIZONS:

                y_true = []
                y_pred = []
                sample_scales = []

                for i, vm_id in enumerate(vm_ids):

                    vm_data = data[i]

                    scale = scales[target][vm_id]

                    for target_time in range(lower, upper):

                        origin = target_time - horizon

                        input_start = origin - LOOKBACK + 1
                        input_end = origin + 1

                        if input_start < 0:
                            continue

                        # All historical inputs must be observed.
                        history = vm_data[input_start:input_end]

                        if history.shape != (LOOKBACK, n_features):
                            continue

                        if not np.isfinite(history).all():
                            continue

                        actual = vm_data[target_time, target_idx]
                        previous = vm_data[origin, target_idx]

                        if not np.isfinite(actual):
                            continue

                        if not np.isfinite(previous):
                            continue

                        y_true.append(float(actual))
                        y_pred.append(float(previous))
                        sample_scales.append(scale)

                if not y_true:
                    print(
                        f"WARNING: No samples for "
                        f"{split}, {target}, {horizon}"
                    )
                    continue

                y_true = np.asarray(y_true)
                y_pred = np.asarray(y_pred)
                sample_scales = np.asarray(sample_scales)

                errors = y_true - y_pred

                mae = mean_absolute_error(y_true, y_pred)
                rmse = np.sqrt(mean_squared_error(y_true, y_pred))

                valid_scales = (
                    np.isfinite(sample_scales) &
                    (sample_scales > 0)
                )

                mase = (
                    float(np.mean(
                        np.abs(errors[valid_scales]) /
                        sample_scales[valid_scales]
                    ))
                    if valid_scales.any() else np.nan
                )

                r2 = (
                    float(r2_score(y_true, y_pred))
                    if len(y_true) > 1 else np.nan
                )

                result = {
                    "split": split,
                    "target": target,
                    "horizon_steps": horizon,
                    "horizon_minutes": horizon * 5,
                    "samples": len(y_true),
                    "MAE": float(mae),
                    "RMSE": float(rmse),
                    "MASE": mase,
                    "R2": r2
                }

                results.append(result)

                print(
                    f"\n{split.upper()} | {target} | "
                    f"{horizon * 5} minutes"
                )
                print(f"Samples : {len(y_true):,}")
                print(f"MAE     : {mae:.6f}")
                print(f"RMSE    : {rmse:.6f}")
                print(f"MASE    : {mase:.6f}")
                print(f"R2      : {r2:.6f}")

    results_df = pd.DataFrame(results)

    output = OUT_DIR / "persistence_baseline_metrics.csv"

    results_df.to_csv(output, index=False)

    print("\n" + "=" * 65)
    print("BASELINE SUMMARY")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
