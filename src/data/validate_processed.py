from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm.npz"
OUT_DIR = ROOT / "results"

d = np.load(DATA_PATH, allow_pickle=False)

X = d["data"]
vm_ids = d["vm_ids"].astype(str)
features = d["feature_names"].astype(str).tolist()
targets = d["target_names"].astype(str).tolist()

print("=" * 65)
print("PROCESSED DATA VALIDATION")
print("=" * 65)

print("Shape:", X.shape)
print("VM count:", len(vm_ids))

# Missing values by feature
feature_report = []

for j, name in enumerate(features):
    values = X[:, :, j]
    missing = int(np.isnan(values).sum())

    valid = values[np.isfinite(values)]

    feature_report.append({
        "feature": name,
        "missing_values": missing,
        "missing_percentage": missing / values.size * 100,
        "minimum": float(valid.min()) if len(valid) else None,
        "maximum": float(valid.max()) if len(valid) else None,
        "mean": float(valid.mean()) if len(valid) else None,
        "std": float(valid.std()) if len(valid) else None,
    })

feature_df = pd.DataFrame(feature_report)

print("\nMISSING VALUES AND FEATURE DISTRIBUTIONS")
print(feature_df.to_string(index=False))

feature_df.to_csv(
    OUT_DIR / "processed_feature_validation.csv",
    index=False
)

# Target quality by VM
target_report = []

for target in targets:
    j = features.index(target)

    for i, vm_id in enumerate(vm_ids):
        values = X[i, :, j]
        mask = np.isfinite(values)

        missing = int((~mask).sum())

        max_missing_run = 0
        current_run = 0

        for valid in mask:
            if not valid:
                current_run += 1
                max_missing_run = max(
                    max_missing_run, current_run
                )
            else:
                current_run = 0

        valid_values = values[mask]

        target_report.append({
            "vm_id": vm_id,
            "target": target,
            "missing_count": missing,
            "valid_count": int(mask.sum()),
            "max_consecutive_missing": max_missing_run,
            "minimum": (
                float(valid_values.min())
                if len(valid_values) else None
            ),
            "maximum": (
                float(valid_values.max())
                if len(valid_values) else None
            ),
            "mean": (
                float(valid_values.mean())
                if len(valid_values) else None
            )
        })

target_df = pd.DataFrame(target_report)

print("\nTARGET QUALITY")
print(
    target_df.groupby("target")[
        ["missing_count", "valid_count", "max_consecutive_missing"]
    ].agg(["mean", "max"]).to_string()
)

print("\nTARGET VALUE RANGES")
print(
    target_df.groupby("target")[
        ["minimum", "maximum", "mean"]
    ].agg(["min", "max", "mean"]).to_string()
)

target_df.to_csv(
    OUT_DIR / "processed_target_validation.csv",
    index=False
)

# Count usable windows without imputing any missing values.
LOOKBACK = 12
HORIZONS = [3, 6, 12]

window_results = []

for i, vm_id in enumerate(vm_ids):

    input_valid = np.isfinite(X[i]).all(axis=1)

    target_indices = [
        features.index(t) for t in targets
    ]

    target_valid = np.isfinite(
        X[i][:, target_indices]
    ).all(axis=1)

    for horizon in HORIZONS:
        valid_count = 0

        for end in range(
            LOOKBACK,
            X.shape[1] - horizon + 1
        ):
            input_ok = input_valid[end - LOOKBACK:end].all()
            target_ok = target_valid[end:end + horizon].all()

            if input_ok and target_ok:
                valid_count += 1

        window_results.append({
            "vm_id": vm_id,
            "horizon_steps": horizon,
            "horizon_minutes": horizon * 5,
            "valid_windows": valid_count
        })

window_df = pd.DataFrame(window_results)

print("\nVALID FORECASTING WINDOWS")
print(
    window_df.groupby(
        ["horizon_steps", "horizon_minutes"]
    )["valid_windows"].agg(
        ["mean", "median", "min", "max", "sum"]
    ).to_string()
)

window_df.to_csv(
    OUT_DIR / "valid_window_counts.csv",
    index=False
)

summary = {
    "shape": list(X.shape),
    "total_missing_values": int(np.isnan(X).sum()),
    "total_values": int(X.size),
    "missing_percentage": float(np.isnan(X).mean() * 100),
    "infinite_values": int(np.isinf(X).sum()),
    "feature_missing_counts": {
        row["feature"]: row["missing_values"]
        for row in feature_report
    },
    "target_missing_counts": {
        target: int(
            target_df[target_df["target"] == target][
                "missing_count"
            ].sum()
        )
        for target in targets
    },
    "target_value_ranges": {
        target: {
            "min": float(
                target_df[target_df["target"] == target]["minimum"].min()
            ),
            "max": float(
                target_df[target_df["target"] == target]["maximum"].max()
            )
        }
        for target in targets
    }
}

with open(OUT_DIR / "processed_validation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nGenerated:")
print("results/processed_feature_validation.csv")
print("results/processed_target_validation.csv")
print("results/valid_window_counts.csv")
print("results/processed_validation_summary.json")
