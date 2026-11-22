import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
N_BOOT = 10000
SEED = 42

files = {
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

for model, (path, model_col) in files.items():
    df = pd.read_csv(ROOT / path)

    required = {
        "split", "target", "horizon_minutes",
        "vm_id", model_col, "baseline_MAE"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{model}: missing columns {missing}")

    for split in ["validation", "test"]:
        for target in ["cpu_usage_pct", "memory_usage_gb"]:
            for horizon in [15, 30, 60]:

                subset = df[
                    (df["split"] == split)
                    & (df["target"] == target)
                    & (df["horizon_minutes"] == horizon)
                ].copy()

                subset = subset.dropna(
                    subset=[model_col, "baseline_MAE"]
                )

                if len(subset) < 20:
                    continue

                if subset["vm_id"].duplicated().any():
                    raise ValueError(
                        f"Duplicate VM rows: {model}, {split}, "
                        f"{target}, {horizon}"
                    )

                model_mae = subset[model_col].to_numpy(float)
                baseline_mae = subset["baseline_MAE"].to_numpy(float)

                absolute_improvement = baseline_mae - model_mae

                valid = baseline_mae > 1e-12
                absolute_improvement = absolute_improvement[valid]
                relative_improvement = (
                    100.0 * absolute_improvement / baseline_mae[valid]
                )

                n = len(relative_improvement)

                # Resample whole VMs, preserving the paired comparison.
                sampled_indices = rng.integers(
                    0, n, size=(N_BOOT, n)
                )

                boot_relative = relative_improvement[
                    sampled_indices
                ].mean(axis=1)

                boot_absolute = absolute_improvement[
                    sampled_indices
                ].mean(axis=1)

                ci_relative = np.percentile(
                    boot_relative, [2.5, 97.5]
                )
                ci_absolute = np.percentile(
                    boot_absolute, [2.5, 97.5]
                )

                results.append({
                    "model": model,
                    "split": split,
                    "target": target,
                    "horizon_minutes": horizon,
                    "number_of_vms": n,
                    "VMs_beating_baseline_pct": (
                        100.0 * np.mean(relative_improvement > 0)
                    ),
                    "mean_VM_improvement_pct": (
                        relative_improvement.mean()
                    ),
                    "median_VM_improvement_pct": (
                        np.median(relative_improvement)
                    ),
                    "improvement_CI95_lower_pct": ci_relative[0],
                    "improvement_CI95_upper_pct": ci_relative[1],
                    "mean_absolute_MAE_reduction": (
                        absolute_improvement.mean()
                    ),
                    "absolute_CI95_lower": ci_absolute[0],
                    "absolute_CI95_upper": ci_absolute[1],
                })

result_df = pd.DataFrame(results)

output = ROOT / "results/metrics/cross_vm_paired_bootstrap_1139_v3.csv"
result_df.to_csv(output, index=False)

print("=" * 100)
print("PAIRED VM-LEVEL BOOTSTRAP RESULTS")
print("=" * 100)

test_results = result_df[result_df["split"] == "test"]

print(
    test_results[
        [
            "model", "target", "horizon_minutes",
            "number_of_vms", "VMs_beating_baseline_pct",
            "mean_VM_improvement_pct",
            "improvement_CI95_lower_pct",
            "improvement_CI95_upper_pct",
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
)

print("\nSaved:", output)
print("Bootstrap resamples per comparison:", N_BOOT)
