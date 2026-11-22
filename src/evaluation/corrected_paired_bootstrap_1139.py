import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
N_BOOT = 10000
SEED = 42

with open(ROOT / "results/cross_vm_split_1139_v3.json") as f:
    config = json.load(f)

expected_test_vms = set(map(str, config["test_vm_ids"]))

models = {
    "xgboost": (
        "results/metrics/cross_vm_xgboost_per_vm_metrics_1139_v3.csv",
        "xgboost_MAE",
    ),
    "lstm": (
        "results/metrics/cross_vm_lstm_per_vm_metrics_1139_v3.csv",
        "lstm_MAE",
    ),
    "itransformer": (
        "results/metrics/cross_vm_itransformer_per_vm_metrics_1139_v3.csv",
        "itransformer_MAE",
    ),
}

rng = np.random.default_rng(SEED)
results = []

print("=" * 85)
print("CORRECTED PAIRED VM-LEVEL BOOTSTRAP")
print("=" * 85)

for model, (path, model_col) in models.items():

    df = pd.read_csv(ROOT / path)
    df["vm_id"] = df["vm_id"].astype(str)

    for target in ["cpu_usage_pct", "memory_usage_gb"]:
        for horizon in [15, 30, 60]:

            subset = df[
                (df["split"] == "test")
                & (df["target"] == target)
                & (df["horizon_minutes"] == horizon)
            ].copy()

            subset = subset.dropna(
                subset=[model_col, "baseline_MAE"]
            )

            if subset["vm_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate VM records: {model}, {target}, {horizon}"
                )

            actual_vms = set(subset["vm_id"])
            missing_vms = expected_test_vms - actual_vms

            if len(subset) < 100:
                raise ValueError(
                    f"Insufficient paired VMs: {model}, {target}, {horizon}"
                )

            baseline = subset["baseline_MAE"].to_numpy(float)
            model_mae = subset[model_col].to_numpy(float)

            # Positive difference means the ML model is better.
            differences = baseline - model_mae

            n = len(differences)

            # Paired bootstrap: resample entire VMs.
            sampled = rng.integers(
                0, n, size=(N_BOOT, n)
            )

            boot_diff = differences[sampled].mean(axis=1)
            boot_baseline = baseline[sampled].mean(axis=1)

            # Percentage improvement relative to mean baseline MAE.
            boot_pct = (
                100.0 * boot_diff / np.maximum(boot_baseline, 1e-12)
            )

            mean_diff = float(differences.mean())
            mean_baseline = float(baseline.mean())
            mean_model = float(model_mae.mean())

            improvement_pct = (
                100.0 * mean_diff / mean_baseline
            )

            diff_ci = np.percentile(boot_diff, [2.5, 97.5])
            pct_ci = np.percentile(boot_pct, [2.5, 97.5])

            results.append({
                "model": model,
                "target": target,
                "horizon_minutes": horizon,
                "paired_vms": n,
                "missing_test_vms": len(missing_vms),
                "mean_baseline_macro_MAE": mean_baseline,
                "mean_model_macro_MAE": mean_model,
                "mean_absolute_MAE_reduction": mean_diff,
                "mean_improvement_pct": improvement_pct,
                "CI95_absolute_lower": diff_ci[0],
                "CI95_absolute_upper": diff_ci[1],
                "CI95_improvement_lower_pct": pct_ci[0],
                "CI95_improvement_upper_pct": pct_ci[1],
                "VMs_beating_baseline_pct": (
                    100.0 * np.mean(differences > 0)
                ),
                "bootstrap_probability_positive": (
                    np.mean(boot_diff > 0)
                ),
                "missing_vm_ids": ";".join(sorted(missing_vms)),
            })

result_df = pd.DataFrame(results)

output = (
    ROOT / "results/metrics/"
    / "cross_vm_corrected_paired_bootstrap_1139_v3.csv"
)

result_df.to_csv(output, index=False)

print("\nTEST RESULTS")
print(
    result_df[
        [
            "model", "target", "horizon_minutes",
            "paired_vms", "mean_baseline_macro_MAE",
            "mean_model_macro_MAE", "mean_improvement_pct",
            "CI95_improvement_lower_pct",
            "CI95_improvement_upper_pct",
            "VMs_beating_baseline_pct",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nMissing VM diagnostics:")
for _, row in result_df.iterrows():
    if row["missing_test_vms"] > 0:
        print(
            row["model"], row["target"], row["horizon_minutes"],
            "missing:", row["missing_vm_ids"]
        )

print("\nSaved:", output)
print("Bootstrap repetitions:", N_BOOT)
print("Positive improvement means ML is better.")
