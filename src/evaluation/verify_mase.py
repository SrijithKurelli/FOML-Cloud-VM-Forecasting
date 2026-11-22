from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
PRED_DIR = ROOT / "results/predictions"
METRICS_DIR = ROOT / "results/metrics"

d = np.load(DATA_PATH, allow_pickle=False)

data = d["data"]
vm_ids = d["vm_ids"].astype(str)
features = d["feature_names"].astype(str).tolist()
targets = d["target_names"].astype(str).tolist()

vm_lookup = {vm: i for i, vm in enumerate(vm_ids)}

train_end = int(data.shape[1] * 0.70)
horizons = [3, 6, 12]

baseline = pd.read_csv(
    METRICS_DIR / "persistence_baseline_metrics.csv"
)

rows = []

for target in targets:

    target_idx = features.index(target)

    # Exactly the same training-only naive scale for each VM.
    scales = {}

    for i, vm in enumerate(vm_ids):
        values = data[i, :train_end, target_idx]

        valid = (
            np.isfinite(values[:-1]) &
            np.isfinite(values[1:])
        )

        differences = np.abs(
            values[1:][valid] - values[:-1][valid]
        )

        scales[vm] = (
            float(differences.mean())
            if len(differences) else np.nan
        )

    for horizon in horizons:

        name = f"xgb_{target}_{horizon * 5}m"
        path = PRED_DIR / f"{name}_test.npz"

        p = np.load(path, allow_pickle=False)

        y_true = p["y_true"].astype(float)
        y_pred = p["y_pred"].astype(float)
        prediction_vms = p["vm_ids"].astype(str)
        target_times = p["target_indices"].astype(int)

        persistence_predictions = np.array([
            data[
                vm_lookup[vm],
                target_time - horizon,
                target_idx
            ]
            for vm, target_time in zip(
                prediction_vms, target_times
            )
        ])

        sample_scales = np.array([
            scales[vm] for vm in prediction_vms
        ])

        valid = (
            np.isfinite(y_true) &
            np.isfinite(y_pred) &
            np.isfinite(persistence_predictions) &
            np.isfinite(sample_scales) &
            (sample_scales > 0)
        )

        yt = y_true[valid]
        xp = y_pred[valid]
        pp = persistence_predictions[valid]
        ss = sample_scales[valid]

        xgb_mase = np.mean(np.abs(yt - xp) / ss)
        persistence_mase = np.mean(np.abs(yt - pp) / ss)

        xgb_mae = np.mean(np.abs(yt - xp))
        persistence_mae = np.mean(np.abs(yt - pp))

        baseline_row = baseline[
            (baseline["split"] == "test") &
            (baseline["target"] == target) &
            (baseline["horizon_steps"] == horizon)
        ]

        reported_baseline_mase = (
            float(baseline_row.iloc[0]["MASE"])
            if not baseline_row.empty else np.nan
        )

        rows.append({
            "target": target,
            "horizon_minutes": horizon * 5,
            "samples": int(valid.sum()),
            "XGB_MAE": xgb_mae,
            "Persistence_MAE_same_samples": persistence_mae,
            "XGB_MASE": xgb_mase,
            "Persistence_MASE_same_samples": persistence_mase,
            "Previously_reported_Persistence_MASE": reported_baseline_mase
        })

result = pd.DataFrame(rows)

result.to_csv(
    METRICS_DIR / "mase_verification.csv",
    index=False
)

print("\n========== MASE VERIFICATION ==========")
print(result.to_string(index=False))

print("\nSaved:")
print(METRICS_DIR / "mase_verification.csv")
