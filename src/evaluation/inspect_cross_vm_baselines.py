import pandas as pd
from pathlib import Path

p = pd.read_csv("results/predictions/cross_vm_statistical_predictions.csv")

group_cols = ["split", "vm_id", "target", "horizon_minutes"]

g = p.groupby(group_cols).agg(
    samples=("actual", "size"),
    actual_mean=("actual", "mean"),
    actual_std=("actual", "std"),
    persistence_mae=("persistence", lambda x: (x - p.loc[x.index, "actual"]).abs().mean()),
    moving_average_mae=("moving_average", lambda x: (x - p.loc[x.index, "actual"]).abs().mean()),
    ewma_mae=("ewma", lambda x: (x - p.loc[x.index, "actual"]).abs().mean()),
).reset_index()

print("\nVM COHORT CHARACTERISTICS")
for target in g["target"].unique():
    for split in ["validation", "test"]:
        subset = g[(g.target == target) & (g.split == split)]
        print(
            f"\n{split.upper()} | {target}: "
            f"median VM mean={subset.actual_mean.median():.4f}, "
            f"median VM std={subset.actual_std.median():.4f}"
        )

print("\nPER-VM ERRORS")
for target in g["target"].unique():
    for horizon in [15, 30, 60]:
        for split in ["validation", "test"]:
            subset = g[
                (g.target == target) &
                (g.horizon_minutes == horizon) &
                (g.split == split)
            ].sort_values("ewma_mae")

            print(f"\n{split.upper()} | {target} | {horizon} min")
            print(subset[
                ["vm_id", "samples", "actual_mean", "actual_std",
                 "persistence_mae", "moving_average_mae", "ewma_mae"]
            ].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nDiagnostic complete.")
