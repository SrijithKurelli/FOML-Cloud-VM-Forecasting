import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
N_BOOT = 50000
SEED = 42
N_COMPARISONS = 18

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

test_ids = set(
    pd.read_csv("results/cross_vm_split_1139_v3.csv")
    .query("split == 'test'")["vm_id"].astype(str)
)

comparisons = []

for model, (path, model_col) in models.items():
    df = pd.read_csv(ROOT / path)
    df["vm_id"] = df["vm_id"].astype(str)

    for target in ["cpu_usage_pct", "memory_usage_gb"]:
        for horizon in [15, 30, 60]:
            sub = df[
                (df["split"] == "test")
                & (df["target"] == target)
                & (df["horizon_minutes"] == horizon)
            ].copy()

            sub = sub.sort_values("vm_id")

            if sub["vm_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate VMs: {model}, {target}, {horizon}"
                )

            if set(sub["vm_id"]) != test_ids:
                raise ValueError(
                    f"Test VM mismatch: {model}, {target}, {horizon}"
                )

            baseline = sub["baseline_MAE"].to_numpy(float)
            model_values = sub[model_col].to_numpy(float)

            if not (
                np.isfinite(baseline).all()
                and np.isfinite(model_values).all()
            ):
                raise ValueError("Non-finite per-VM MAE.")

            comparisons.append({
                "model": model,
                "target": target,
                "horizon": horizon,
                "baseline": baseline,
                "model_mae": model_values,
            })

assert len(comparisons) == N_COMPARISONS

# Paired bootstrap: sample the same VMs across every comparison.
rng = np.random.default_rng(SEED)
n_vms = len(test_ids)

bootstrap_indices = rng.integers(
    0, n_vms,
    size=(N_BOOT, n_vms),
    dtype=np.int16,
)

# Bonferroni-adjusted two-sided 95% family-wise intervals.
tail = 0.05 / (2 * N_COMPARISONS)
lower_percentile = 100 * tail
upper_percentile = 100 * (1 - tail)

results = []

for item in comparisons:
    baseline = item["baseline"]
    model_mae = item["model_mae"]

    difference = baseline - model_mae

    baseline_mean = baseline.mean()
    model_mean = model_mae.mean()

    observed_improvement = (
        100 * difference.mean() / baseline_mean
    )

    boot_difference = difference[bootstrap_indices].mean(axis=1)
    boot_baseline = baseline[bootstrap_indices].mean(axis=1)

    boot_improvement = (
        100 * boot_difference / np.maximum(boot_baseline, 1e-12)
    )

    ordinary_ci = np.percentile(
        boot_improvement, [2.5, 97.5]
    )

    adjusted_ci = np.percentile(
        boot_improvement,
        [lower_percentile, upper_percentile]
    )

    results.append({
        "model": item["model"],
        "target": item["target"],
        "horizon_minutes": item["horizon"],
        "VMs": n_vms,
        "baseline_macro_MAE": baseline_mean,
        "model_macro_MAE": model_mean,
        "improvement_pct": observed_improvement,
        "ordinary_95_CI_lower": ordinary_ci[0],
        "ordinary_95_CI_upper": ordinary_ci[1],
        "adjusted_CI_lower": adjusted_ci[0],
        "adjusted_CI_upper": adjusted_ci[1],
        "VMs_beating_baseline_pct": 100 * np.mean(difference > 0),
        "familywise_significant": adjusted_ci[0] > 0,
    })

result_df = pd.DataFrame(results)

output = (
    ROOT / "results/metrics/"
    / "cross_vm_multiple_comparison_bootstrap_1139_v3.csv"
)

result_df.to_csv(output, index=False)

print("=" * 105)
print("MULTIPLE-COMPARISON-ADJUSTED PAIRED BOOTSTRAP")
print("=" * 105)
print("Bootstrap repetitions:", N_BOOT)
print("Comparisons:", N_COMPARISONS)
print(
    f"Family-wise confidence level: 95% "
    f"(per-comparison CI: {100*(1-0.05/N_COMPARISONS):.4f}%)"
)

print("\nRESULTS")
print(
    result_df[
        [
            "model", "target", "horizon_minutes",
            "improvement_pct",
            "ordinary_95_CI_lower", "ordinary_95_CI_upper",
            "adjusted_CI_lower", "adjusted_CI_upper",
            "VMs_beating_baseline_pct",
            "familywise_significant",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nFamily-wise significant improvements:")
print(
    result_df[
        result_df["familywise_significant"]
    ][["model", "target", "horizon_minutes", "improvement_pct"]]
    .to_string(index=False)
)

print("\nSaved:", output)
