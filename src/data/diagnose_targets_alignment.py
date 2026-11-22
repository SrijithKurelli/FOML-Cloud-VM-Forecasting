from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
RESULTS = ROOT / "results"

selected = pd.read_csv(RESULTS / "selected_vms.csv")
GRID_START = 1376314846
STEP = 300

reports = []

for vm_id in selected["vm_id"].astype(str):

    df = pd.read_csv(
        DATA_DIR / f"{vm_id}.csv",
        sep=";",
        skipinitialspace=True
    )

    df.columns = [str(c).strip() for c in df.columns]

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Timestamp [ms]"])
    df = df.drop_duplicates()

    ts = df["Timestamp [ms]"].to_numpy(dtype=float)
    cap = df["Memory capacity provisioned [KB]"].to_numpy(dtype=float)
    used = df["Memory usage [KB]"].to_numpy(dtype=float)

    valid_ratio = (
        np.isfinite(cap) &
        np.isfinite(used) &
        (cap > 0)
    )

    ratio = np.full(len(df), np.nan)

    ratio[valid_ratio] = (
        used[valid_ratio] / cap[valid_ratio] * 100
    )

    positive_ratio = ratio[np.isfinite(ratio)]

    # Compare global-grid and VM-relative alignment.
    global_position = (ts - GRID_START) / STEP
    global_offset = np.abs(
        global_position - np.round(global_position)
    ) * STEP

    local_position = (ts - ts[0]) / STEP
    local_offset = np.abs(
        local_position - np.round(local_position)
    ) * STEP

    global_bins = np.rint(global_position).astype(int)
    local_bins = np.rint(local_position).astype(int)

    memory_gb = used / (1024 ** 2)
    memory_gb = memory_gb[np.isfinite(memory_gb)]

    reports.append({
        "vm_id": vm_id,
        "rows": len(df),
        "zero_memory_capacity_rows": int(np.sum(cap == 0)),
        "positive_memory_capacity_rows": int(np.sum(cap > 0)),
        "memory_ratio_valid_rows": int(valid_ratio.sum()),
        "memory_ratio_above_100": int(
            np.sum(positive_ratio > 100)
        ),
        "memory_ratio_above_200": int(
            np.sum(positive_ratio > 200)
        ),
        "memory_ratio_max": (
            float(np.max(positive_ratio))
            if len(positive_ratio) else None
        ),
        "memory_usage_gb_mean": (
            float(np.mean(memory_gb))
            if len(memory_gb) else None
        ),
        "memory_usage_gb_max": (
            float(np.max(memory_gb))
            if len(memory_gb) else None
        ),
        "cpu_pct_above_100": int(
            np.sum(df["CPU usage [%]"].to_numpy() > 100)
        ),
        "global_offset_p99_sec": float(
            np.quantile(global_offset, 0.99)
        ),
        "local_offset_p99_sec": float(
            np.quantile(local_offset, 0.99)
        ),
        "global_offset_within_60_pct": float(
            np.mean(global_offset <= 60) * 100
        ),
        "local_offset_within_60_pct": float(
            np.mean(local_offset <= 60) * 100
        ),
        "global_bin_collisions": int(
            len(global_bins) - len(np.unique(global_bins))
        ),
        "local_bin_collisions": int(
            len(local_bins) - len(np.unique(local_bins))
        )
    })

report = pd.DataFrame(reports)

report.to_csv(
    RESULTS / "target_alignment_diagnostic.csv",
    index=False
)

summary = {
    "vms_checked": len(report),
    "total_zero_memory_capacity_rows": int(
        report["zero_memory_capacity_rows"].sum()
    ),
    "total_memory_ratios_above_100": int(
        report["memory_ratio_above_100"].sum()
    ),
    "total_memory_ratios_above_200": int(
        report["memory_ratio_above_200"].sum()
    ),
    "vms_with_zero_memory_capacity": int(
        (report["zero_memory_capacity_rows"] > 0).sum()
    ),
    "mean_global_offset_p99": float(
        report["global_offset_p99_sec"].mean()
    ),
    "mean_local_offset_p99": float(
        report["local_offset_p99_sec"].mean()
    ),
    "mean_global_alignment_within_60_pct": float(
        report["global_offset_within_60_pct"].mean()
    ),
    "mean_local_alignment_within_60_pct": float(
        report["local_offset_within_60_pct"].mean()
    ),
    "total_global_bin_collisions": int(
        report["global_bin_collisions"].sum()
    ),
    "total_local_bin_collisions": int(
        report["local_bin_collisions"].sum()
    )
}

with open(RESULTS / "target_alignment_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== TARGET AND ALIGNMENT DIAGNOSTIC ==========")
print(json.dumps(summary, indent=2))

print("\nVMs with most invalid memory capacity:")
print(
    report.sort_values(
        "zero_memory_capacity_rows", ascending=False
    ).head(15).to_string(index=False)
)

print("\nVMs with highest memory ratios:")
print(
    report.sort_values(
        "memory_ratio_max", ascending=False
    ).head(15).to_string(index=False)
)

print("\nGenerated:")
print("results/target_alignment_summary.json")
print("results/target_alignment_diagnostic.csv")
