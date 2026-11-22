from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID_START = 1376314846
GRID_END = 1378906798
INTERVAL = 300
GRID_SIZE = 8640

files = sorted(DATA_DIR.glob("*.csv"), key=lambda p: int(p.stem))

results = []

for i, path in enumerate(files, 1):

    df = pd.read_csv(
        path,
        sep=";",
        skipinitialspace=True,
        encoding="utf-8-sig"
    )

    df.columns = [str(c).strip() for c in df.columns]

    ts_col = df.columns[0]
    df[ts_col] = pd.to_numeric(df[ts_col], errors="coerce")

    original_rows = len(df)

    df = df.drop_duplicates()

    ts = df[ts_col].dropna().to_numpy(dtype=np.float64)

    if len(ts) == 0:
        continue

    min_ts = float(ts.min())
    max_ts = float(ts.max())

    # Assign observations to the nearest five-minute grid point.
    slots = np.floor(
        (ts - GRID_START) / INTERVAL + 0.5
    ).astype(np.int64)

    # The official end is slightly after the last of 8640
    # expected grid positions. Map those final observations
    # to the last available grid slot.
    slots[slots == GRID_SIZE] = GRID_SIZE - 1

    valid = (slots >= 0) & (slots < GRID_SIZE)

    slots = slots[valid]

    if len(slots) == 0:
        continue

    first_slot = int(slots.min())
    last_slot = int(slots.max())

    active_expected = last_slot - first_slot + 1

    unique_slots = np.unique(slots)

    covered_active = int(
        np.sum(
            (unique_slots >= first_slot) &
            (unique_slots <= last_slot)
        )
    )

    coverage = covered_active / active_expected

    counts = df.groupby(ts_col).size()
    conflict_groups = int((counts > 1).sum())

    results.append({
        "vm_id": path.stem,
        "original_rows": original_rows,
        "rows_after_exact_dedup": len(df),
        "exact_duplicates_removed": original_rows - len(df),
        "conflicting_timestamp_groups": conflict_groups,
        "first_timestamp": min_ts,
        "last_timestamp": max_ts,
        "active_hours": (max_ts - min_ts) / 3600,
        "first_grid_slot": first_slot,
        "last_grid_slot": last_slot,
        "expected_active_slots": active_expected,
        "covered_slots": covered_active,
        "missing_active_slots": active_expected - covered_active,
        "coverage_percentage": coverage * 100
    })

    if i % 100 == 0:
        print(f"Processed {i}/{len(files)} VMs")

report = pd.DataFrame(results)

report.to_csv(
    OUT_DIR / "grid_coverage_by_vm.csv",
    index=False
)

coverage = report["coverage_percentage"]

summary = {
    "total_vms": len(report),
    "mean_coverage_pct": float(coverage.mean()),
    "median_coverage_pct": float(coverage.median()),
    "p10_coverage_pct": float(coverage.quantile(0.10)),
    "p90_coverage_pct": float(coverage.quantile(0.90)),
    "vms_coverage_ge_90": int((coverage >= 90).sum()),
    "vms_coverage_ge_95": int((coverage >= 95).sum()),
    "vms_coverage_ge_98": int((coverage >= 98).sum()),
    "vms_coverage_below_90": int((coverage < 90).sum()),
    "vms_coverage_below_80": int((coverage < 80).sum()),
    "mean_active_hours": float(report["active_hours"].mean())
}

with open(OUT_DIR / "grid_coverage_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== GRID COVERAGE SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("\nLowest coverage VMs:")
print(
    report.sort_values("coverage_percentage")
    .head(15)
    .to_string(index=False)
)

print("\nHighest coverage VMs:")
print(
    report.sort_values(
        "coverage_percentage", ascending=False
    ).head(10).to_string(index=False)
)

print("\nGenerated:")
print("results/grid_coverage_summary.json")
print("results/grid_coverage_by_vm.csv")
