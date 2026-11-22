from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"), key=lambda p: int(p.stem))

reports = []
conflict_frames = []

start = time.time()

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

    # Remove only completely identical records.
    cleaned = df.drop_duplicates().copy()
    exact_duplicates = original_rows - len(cleaned)

    # After exact duplicate removal, repeated timestamps
    # indicate genuinely different measurements at the same time.
    counts = cleaned.groupby(ts_col, dropna=False).size()
    conflict_timestamps = counts[counts > 1]

    conflict_groups = len(conflict_timestamps)
    conflict_extra_rows = int((conflict_timestamps - 1).sum())

    if conflict_groups:
        conflict_ts = conflict_timestamps.index

        subset = cleaned[cleaned[ts_col].isin(conflict_ts)].copy()
        subset.insert(0, "vm_id", path.stem)

        conflict_frames.append(subset)

    # Examine cadence using unique timestamps only.
    unique_ts = np.sort(cleaned[ts_col].dropna().unique())
    diffs = np.diff(unique_ts)

    reports.append({
        "vm_id": path.stem,
        "original_rows": original_rows,
        "exact_duplicate_rows": exact_duplicates,
        "rows_after_exact_dedup": len(cleaned),
        "unique_timestamps": len(unique_ts),
        "conflicting_timestamp_groups": conflict_groups,
        "conflicting_extra_rows": conflict_extra_rows,
        "intervals_299_to_301": int(
            np.sum((diffs >= 299) & (diffs <= 301))
        ),
        "intervals_280_to_320": int(
            np.sum((diffs >= 280) & (diffs <= 320))
        ),
        "intervals_below_280": int(np.sum(diffs < 280)),
        "intervals_above_320": int(np.sum(diffs > 320)),
        "median_interval": (
            float(np.median(diffs)) if len(diffs) else None
        ),
        "minimum_interval": (
            float(np.min(diffs)) if len(diffs) else None
        ),
        "maximum_interval": (
            float(np.max(diffs)) if len(diffs) else None
        )
    })

    if i % 100 == 0:
        print(f"Scanned {i}/{len(files)} VMs")

report = pd.DataFrame(reports)
report.to_csv(OUT_DIR / "full_duplicate_audit.csv", index=False)

if conflict_frames:
    conflicts = pd.concat(conflict_frames, ignore_index=True)
else:
    conflicts = pd.DataFrame()

conflicts.to_csv(
    OUT_DIR / "conflicting_timestamp_records.csv",
    index=False
)

summary = {
    "total_vms": len(report),
    "total_original_rows": int(report["original_rows"].sum()),
    "total_exact_duplicate_rows": int(
        report["exact_duplicate_rows"].sum()
    ),
    "total_rows_after_exact_dedup": int(
        report["rows_after_exact_dedup"].sum()
    ),
    "vms_with_exact_duplicates": int(
        (report["exact_duplicate_rows"] > 0).sum()
    ),
    "vms_with_conflicting_timestamps": int(
        (report["conflicting_timestamp_groups"] > 0).sum()
    ),
    "total_conflicting_timestamp_groups": int(
        report["conflicting_timestamp_groups"].sum()
    ),
    "total_conflicting_extra_rows": int(
        report["conflicting_extra_rows"].sum()
    ),
    "total_unique_timestamps": int(
        report["unique_timestamps"].sum()
    ),
    "intervals_299_to_301": int(
        report["intervals_299_to_301"].sum()
    ),
    "intervals_outside_280_to_320": int(
        report["intervals_below_280"].sum()
        + report["intervals_above_320"].sum()
    ),
    "elapsed_seconds": round(time.time() - start, 2)
}

with open(OUT_DIR / "full_duplicate_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== FULL DUPLICATE AUDIT ==========")
print(json.dumps(summary, indent=2))

print("\nVMs with most exact duplicates:")
print(
    report.sort_values(
        "exact_duplicate_rows", ascending=False
    ).head(15).to_string(index=False)
)

print("\nVMs with conflicting timestamp groups:")
print(
    report[
        report["conflicting_timestamp_groups"] > 0
    ].head(30).to_string(index=False)
)

print("\nGenerated:")
print("results/full_duplicate_summary.json")
print("results/full_duplicate_audit.csv")
print("results/conflicting_timestamp_records.csv")
