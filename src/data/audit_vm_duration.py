from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

df = pd.read_csv(RESULTS / "grid_coverage_by_vm.csv")

df["active_days"] = df["active_hours"] / 24

thresholds = [1, 7, 14, 20, 25, 28, 29]

summary = {
    "total_vms": len(df),
    "duration_days": {
        f"at_least_{d}_days": int(
            (df["active_days"] >= d).sum()
        )
        for d in thresholds
    },
    "active_days_quantiles": {
        str(q): round(float(df["active_days"].quantile(q)), 2)
        for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    },
    "coverage_ge_99_5_pct": int(
        (df["coverage_percentage"] >= 99.5).sum()
    ),
    "vms_with_at_least_25_days_and_99_5_coverage": int(
        (
            (df["active_days"] >= 25) &
            (df["coverage_percentage"] >= 99.5)
        ).sum()
    )
}

df = df.sort_values(
    ["active_days", "coverage_percentage"],
    ascending=False
)

df.to_csv(
    RESULTS / "vm_duration_selection.csv",
    index=False
)

with open(RESULTS / "vm_duration_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== VM DURATION AUDIT ==========")
print(json.dumps(summary, indent=2))

print("\nTop 20 VMs:")
print(
    df[[
        "vm_id",
        "active_days",
        "coverage_percentage",
        "unique_timestamps"
    ]].head(20).to_string(index=False)
)

print("\nSaved:")
print("results/vm_duration_summary.json")
print("results/vm_duration_selection.csv")
