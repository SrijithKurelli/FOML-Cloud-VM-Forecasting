import numpy as np
import pandas as pd
from pathlib import Path

path = Path("results/metrics/partial36_memory_per_vm_metrics.csv")
df = pd.read_csv(path)

models = ["xgboost", "lstm", "itransformer"]
horizons = [15, 30, 60]

N_BOOT = 50000
N_TESTS = 9
rng = np.random.default_rng(42)

tail = 100 * 0.05 / (2 * N_TESTS)
results = []

for model in models:
    for horizon in horizons:
        sub = df[
            (df["model"] == model)
            & (df["horizon_minutes"] == horizon)
        ].sort_values("vm_id")

        assert len(sub) == 36
        assert sub["vm_id"].nunique() == 36

        baseline = sub["EWMA_MAE"].to_numpy(float)
        model_mae = sub["MAE"].to_numpy(float)

        # Positive difference means ML improves over EWMA.
        difference = baseline - model_mae

        n = len(difference)
        indices = rng.integers(0, n, size=(N_BOOT, n))

        boot_diff = difference[indices].mean(axis=1)
        boot_base = baseline[indices].mean(axis=1)

        boot_pct = 100 * boot_diff / boot_base

        ci = np.percentile(boot_pct, [tail, 100-tail])

        results.append({
            "model": model,
            "horizon_minutes": horizon,
            "mean_improvement_pct": (
                100 * difference.mean() / baseline.mean()
            ),
            "adjusted_CI_lower_pct": ci[0],
            "adjusted_CI_upper_pct": ci[1],
            "VMs_beating_EWMA_pct": 100 * np.mean(difference > 0),
            "significant_after_correction": ci[0] > 0,
        })

result = pd.DataFrame(results)

output = Path(
    "results/metrics/partial36_memory_corrected_bootstrap.csv"
)
result.to_csv(output, index=False)

print("=" * 85)
print("BONFERRONI-CORRECTED EXTERNAL VM BOOTSTRAP")
print("=" * 85)
print(result.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))
print("\nSaved:", output)
