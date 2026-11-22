import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

RAW_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
ELIGIBLE_PATH = ROOT / "results/eligible_vms_full_grid.csv"

OUTPUT_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"

OUTPUT_PATH = OUTPUT_DIR / "bitbrains_faststorage_1139vm_v3.npz"
METADATA_PATH = RESULTS_DIR / "preprocessing_metadata_1139vm_v3.csv"
SUMMARY_PATH = RESULTS_DIR / "preprocessing_summary_1139vm_v3.json"

ANCHOR = 1376314846
INTERVAL = 300
N_STEPS = 8640

FEATURE_NAMES = [
    "cpu_usage_pct",
    "memory_usage_gb",
    "disk_read_log1p",
    "disk_write_log1p",
    "network_rx_log1p",
    "network_tx_log1p",
    "cpu_cores",
    "cpu_capacity_mhz",
    "memory_capacity_gb",
]

TARGET_NAMES = ["cpu_usage_pct", "memory_usage_gb"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

eligible_df = pd.read_csv(ELIGIBLE_PATH)

assert len(eligible_df) == 1139, (
    f"Expected 1139 full-grid VMs, got {len(eligible_df)}"
)

vm_ids = eligible_df["vm_id"].astype(int).tolist()

# Match raw CSV files to VM IDs without assuming a specific filename prefix.
file_map = {}
for path in RAW_DIR.glob("*.csv"):
    match = re.search(r"(\d+)$", path.stem)
    if match:
        file_map[int(match.group(1))] = path

missing_files = [vm_id for vm_id in vm_ids if vm_id not in file_map]
if missing_files:
    raise FileNotFoundError(
        f"Missing CSV files for VM IDs: {missing_files[:20]}"
    )

required_columns = [
    "Timestamp [ms]",
    "CPU cores",
    "CPU capacity provisioned [MHZ]",
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]",
]

# The raw header contains an additional CPU usage [MHZ] column.
# We do not need it in the final feature set.
data_array = np.full(
    (len(vm_ids), N_STEPS, len(FEATURE_NAMES)),
    np.nan,
    dtype=np.float32,
)

metadata_rows = []
start_time = time.time()

print("=" * 70)
print("EXPANDED BITBRAINS PREPROCESSING")
print("=" * 70)
print("VMs:", len(vm_ids))
print("Raw files:", len(file_map))
print("Output shape:", data_array.shape)

for i, vm_id in enumerate(vm_ids):
    path = file_map[vm_id]

    df = pd.read_csv(
        path,
        sep=";",
        skipinitialspace=True,
        low_memory=False,
    )

    df.columns = df.columns.str.strip()

    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"VM {vm_id}: missing columns {missing_columns}"
        )

    original_rows = len(df)

    # Remove exact duplicate records.
    df = df.drop_duplicates().copy()
    deduplicated_rows = len(df)

    # Convert columns to numeric.
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # The timestamp header says milliseconds, but the audited values
    # are Unix timestamps in seconds.
    timestamps = df["Timestamp [ms]"].to_numpy(dtype=float)

    valid_timestamp = np.isfinite(timestamps)
    df = df.loc[valid_timestamp].copy()
    timestamps = timestamps[valid_timestamp]

    bucket_ids = np.floor(
        (timestamps - ANCHOR) / INTERVAL
    ).astype(np.int64)

    in_grid = (bucket_ids >= 0) & (bucket_ids < N_STEPS)
    outside_grid_count = int((~in_grid).sum())

    df = df.loc[in_grid].copy()
    timestamps_in_grid = timestamps[in_grid]
    bucket_ids = bucket_ids[in_grid]

    df["_bucket"] = bucket_ids

    # Median aggregation handles multiple observations falling into
    # the same five-minute bucket, including conflicting duplicates.
    numeric_columns = [
        "CPU cores",
        "CPU capacity provisioned [MHZ]",
        "CPU usage [%]",
        "Memory capacity provisioned [KB]",
        "Memory usage [KB]",
        "Disk read throughput [KB/s]",
        "Disk write throughput [KB/s]",
        "Network received throughput [KB/s]",
        "Network transmitted throughput [KB/s]",
    ]

    grouped = df.groupby("_bucket")[numeric_columns].median()

    # Preserve empty buckets as NaN; do not interpolate.
    grouped = grouped.reindex(np.arange(N_STEPS))

    def values(column):
        return grouped[column].to_numpy(dtype=np.float64)

    cpu_usage = values("CPU usage [%]")
    memory_usage_kb = values("Memory usage [KB]")

    disk_read = values("Disk read throughput [KB/s]")
    disk_write = values("Disk write throughput [KB/s]")
    network_rx = values("Network received throughput [KB/s]")
    network_tx = values("Network transmitted throughput [KB/s]")

    cpu_cores = values("CPU cores")
    cpu_capacity = values("CPU capacity provisioned [MHZ]")
    memory_capacity_kb = values("Memory capacity provisioned [KB]")

    def log_nonnegative(array):
        return np.log1p(np.maximum(array, 0))

    # Preserve the exact feature order used in the 50-VM pilot.
    features = np.column_stack([
        cpu_usage,
        memory_usage_kb / (1024.0 * 1024.0),
        log_nonnegative(disk_read),
        log_nonnegative(disk_write),
        log_nonnegative(network_rx),
        log_nonnegative(network_tx),
        cpu_cores,
        cpu_capacity,
        memory_capacity_kb / (1024.0 * 1024.0),
    ])

    data_array[i] = features.astype(np.float32)

    occupied_buckets = int(grouped.dropna(how="all").shape[0])
    empty_buckets = N_STEPS - occupied_buckets

    capacity_rows = df["Memory capacity provisioned [KB]"].to_numpy()
    usage_rows = df["Memory usage [KB]"].to_numpy()
    valid_capacity = (
        np.isfinite(capacity_rows) &
        (capacity_rows > 0) &
        np.isfinite(usage_rows)
    )

    ratios = (
        usage_rows[valid_capacity] /
        capacity_rows[valid_capacity] * 100.0
    )

    offsets = (
        timestamps_in_grid -
        (ANCHOR + bucket_ids * INTERVAL)
    )

    metadata_rows.append({
        "vm_id": vm_id,
        "original_rows": original_rows,
        "rows_after_exact_dedup": deduplicated_rows,
        "duplicate_rows_removed": original_rows - deduplicated_rows,
        "observations_outside_grid": outside_grid_count,
        "occupied_buckets": occupied_buckets,
        "empty_buckets": empty_buckets,
        "aggregated_extra_observations": len(df) - occupied_buckets,
        "zero_memory_capacity_rows": int(
            (capacity_rows == 0).sum()
        ),
        "memory_ratio_above_100_count": int(
            (ratios > 100).sum()
        ),
        "max_memory_ratio_pct": (
            float(ratios.max()) if len(ratios) else np.nan
        ),
        "cpu_values_above_100": int(
            (df["CPU usage [%]"] > 100).sum()
        ),
        "mean_bucket_offset_seconds": (
            float(np.mean(offsets)) if len(offsets) else np.nan
        ),
        "max_bucket_offset_seconds": (
            float(np.max(offsets)) if len(offsets) else np.nan
        ),
        "missing_feature_cells": int(
            np.isnan(features).sum()
        ),
        "missing_cpu_target": int(
            np.isnan(features[:, 0]).sum()
        ),
        "missing_memory_target": int(
            np.isnan(features[:, 1]).sum()
        ),
    })

    if (i + 1) % 50 == 0 or i + 1 == len(vm_ids):
        print(
            f"Processed {i + 1}/{len(vm_ids)} VMs | "
            f"elapsed={time.time() - start_time:.1f}s"
        )

metadata = pd.DataFrame(metadata_rows)

# Final structural checks.
assert data_array.shape == (1139, 8640, 9)
assert np.isfinite(data_array[:, :, 0]).sum() > 0
assert np.isfinite(data_array[:, :, 1]).sum() > 0

assert np.all(metadata["occupied_buckets"] > 0)
assert np.all(metadata["empty_buckets"] < 8640)

canonical_timestamps = (
    ANCHOR + np.arange(N_STEPS, dtype=np.int64) * INTERVAL
)

np.savez_compressed(
    OUTPUT_PATH,
    data=data_array,
    vm_ids=np.asarray(vm_ids, dtype=str),
    feature_names=np.asarray(FEATURE_NAMES, dtype=str),
    target_names=np.asarray(TARGET_NAMES, dtype=str),
    timestamps=canonical_timestamps,
)

metadata.to_csv(METADATA_PATH, index=False)

summary = {
    "dataset": "Bitbrains FastStorage",
    "number_of_vms": len(vm_ids),
    "time_steps_per_vm": N_STEPS,
    "features": FEATURE_NAMES,
    "targets": TARGET_NAMES,
    "interval_seconds": INTERVAL,
    "timestamp_anchor": ANCHOR,
    "array_shape": list(data_array.shape),
    "total_values": int(data_array.size),
    "total_missing_values": int(np.isnan(data_array).sum()),
    "cpu_missing_values": int(np.isnan(data_array[:, :, 0]).sum()),
    "memory_missing_values": int(np.isnan(data_array[:, :, 1]).sum()),
    "mean_empty_buckets_per_vm": float(metadata["empty_buckets"].mean()),
    "max_empty_buckets_per_vm": int(metadata["empty_buckets"].max()),
    "total_duplicate_rows_removed": int(
        metadata["duplicate_rows_removed"].sum()
    ),
    "processing_seconds": time.time() - start_time,
    "preprocessing": (
        "Exact duplicate removal, fixed 300-second floor buckets, "
        "median aggregation, empty buckets preserved as NaN, "
        "no interpolation."
    ),
}

with open(SUMMARY_PATH, "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)
print(json.dumps(summary, indent=4))
print("\nFeature ranges:")
for j, name in enumerate(FEATURE_NAMES):
    values = data_array[:, :, j]
    finite = values[np.isfinite(values)]
    print(
        f"{name:<25} min={finite.min():.5f} "
        f"max={finite.max():.5f} "
        f"mean={finite.mean():.5f}"
    )

print("\nSaved dataset:", OUTPUT_PATH)
print("Saved metadata:", METADATA_PATH)
print("Saved summary:", SUMMARY_PATH)
