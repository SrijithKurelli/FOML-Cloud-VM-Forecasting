from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data/processed"

GRID_START = 1376314846
INTERVAL = 300
GRID_SIZE = 8640

FEATURES = [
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

TARGETS = [
    "cpu_usage_pct",
    "memory_usage_gb",
]

RAW_COLUMNS = [
    "Timestamp [ms]",
    "CPU cores",
    "CPU capacity provisioned [MHZ]",
    "CPU usage [MHZ]",
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]",
]


def process_vm(vm_id):
    path = DATA_DIR / f"{vm_id}.csv"

    df = pd.read_csv(
        path,
        sep=";",
        skipinitialspace=True,
        encoding="utf-8-sig"
    )

    df.columns = [str(c).strip() for c in df.columns]

    missing_columns = set(RAW_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"VM {vm_id}: missing {missing_columns}")

    for col in RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    original_rows = len(df)

    df = df.dropna(subset=["Timestamp [ms]"])
    df = df.drop_duplicates()

    ts = df["Timestamp [ms]"].to_numpy(dtype=np.float64)

    # Timestamp values are Unix seconds in the supplied trace.
    # Assign each observation to its containing 300-second bucket.
    slots = np.floor(
        (ts - GRID_START) / INTERVAL
    ).astype(np.int64)

    valid = (slots >= 0) & (slots < GRID_SIZE)

    df = df.loc[valid].copy()
    slots = slots[valid]
    ts = ts[valid]

    if df.empty:
        raise ValueError(f"VM {vm_id}: no observations in time grid")

    features = pd.DataFrame(index=df.index)

    features["cpu_usage_pct"] = df["CPU usage [%]"]

    # Direct measured memory consumption. No division by capacity.
    features["memory_usage_gb"] = (
        df["Memory usage [KB]"] / (1024.0 ** 2)
    )

    features["disk_read_log1p"] = np.log1p(
        df["Disk read throughput [KB/s]"].clip(lower=0)
    )
    features["disk_write_log1p"] = np.log1p(
        df["Disk write throughput [KB/s]"].clip(lower=0)
    )
    features["network_rx_log1p"] = np.log1p(
        df["Network received throughput [KB/s]"].clip(lower=0)
    )
    features["network_tx_log1p"] = np.log1p(
        df["Network transmitted throughput [KB/s]"].clip(lower=0)
    )

    features["cpu_cores"] = df["CPU cores"]
    features["cpu_capacity_mhz"] = (
        df["CPU capacity provisioned [MHZ]"]
    )
    features["memory_capacity_gb"] = (
        df["Memory capacity provisioned [KB]"] /
        (1024.0 ** 2)
    )

    features = features.replace(
        [np.inf, -np.inf], np.nan
    )

    features["grid_slot"] = slots

    # Robustly aggregate observations within each 5-minute interval.
    grouped = features.groupby("grid_slot")[FEATURES].median()

    aligned = grouped.reindex(np.arange(GRID_SIZE))

    matrix = aligned[FEATURES].to_numpy(dtype=np.float32)

    # Diagnostics
    zero_capacity = int(
        (df["Memory capacity provisioned [KB]"] == 0).sum()
    )

    memory_ratio_valid = (
        df["Memory capacity provisioned [KB]"] > 0
    )

    memory_ratio = (
        df.loc[memory_ratio_valid, "Memory usage [KB]"] /
        df.loc[memory_ratio_valid, "Memory capacity provisioned [KB]"]
    ) * 100

    offsets_from_bucket_start = (
        ts - (GRID_START + slots * INTERVAL)
    )

    return matrix, {
        "vm_id": str(vm_id),
        "original_rows": original_rows,
        "rows_after_dedup": len(df),
        "duplicate_rows_removed": original_rows - len(df),
        "observations_outside_grid": int((~valid).sum()),
        "occupied_buckets": int(len(grouped)),
        "empty_buckets": int(GRID_SIZE - len(grouped)),
        "aggregated_extra_observations": int(
            len(df) - len(grouped)
        ),
        "zero_memory_capacity_rows": zero_capacity,
        "memory_ratio_above_100_count": int(
            (memory_ratio > 100).sum()
        ),
        "max_memory_ratio_pct": (
            float(memory_ratio.max())
            if len(memory_ratio) else None
        ),
        "cpu_values_above_100": int(
            (df["CPU usage [%]"] > 100).sum()
        ),
        "mean_bucket_offset_seconds": float(
            np.mean(offsets_from_bucket_start)
        ),
        "max_bucket_offset_seconds": float(
            np.max(offsets_from_bucket_start)
        ),
        "missing_feature_cells": int(np.isnan(matrix).sum()),
        "missing_cpu_target": int(np.isnan(matrix[:, 0]).sum()),
        "missing_memory_target": int(np.isnan(matrix[:, 1]).sum()),
    }


def main():
    start = time.time()

    selection_path = RESULTS_DIR / "selected_vms.csv"
    if not selection_path.exists():
        raise FileNotFoundError(selection_path)

    selected = pd.read_csv(selection_path)
    vm_ids = selected["vm_id"].astype(str).tolist()

    arrays = []
    metadata = []
    failures = []

    print(f"Processing {len(vm_ids)} selected VMs")

    for i, vm_id in enumerate(vm_ids, 1):
        try:
            matrix, info = process_vm(vm_id)
            arrays.append(matrix)
            metadata.append(info)

            if i % 10 == 0:
                print(f"Processed {i}/{len(vm_ids)}")

        except Exception as exc:
            failures.append({
                "vm_id": vm_id,
                "error": str(exc)
            })
            print(f"Failed VM {vm_id}: {exc}")

    if not arrays:
        raise RuntimeError("No VMs successfully processed.")

    data = np.stack(arrays, axis=0)
    vm_ids_success = np.array(
        [m["vm_id"] for m in metadata]
    )

    # The index denotes the end of each five-minute bucket.
    timestamps = (
        GRID_START +
        (np.arange(GRID_SIZE, dtype=np.int64) + 1) * INTERVAL
    )

    output_path = (
        PROCESSED_DIR / "bitbrains_faststorage_50vm_v2.npz"
    )

    np.savez_compressed(
        output_path,
        data=data,
        vm_ids=vm_ids_success,
        feature_names=np.array(FEATURES),
        target_names=np.array(TARGETS),
        timestamps=timestamps
    )

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        RESULTS_DIR / "preprocessing_metadata_v2.csv",
        index=False
    )

    summary = {
        "dataset": "Bitbrains FastStorage",
        "alignment": "Global fixed 300-second buckets",
        "aggregation": "Median per bucket",
        "selected_vms": len(vm_ids),
        "processed_vms": len(arrays),
        "failed_vms": failures,
        "shape": list(data.shape),
        "features": FEATURES,
        "targets": TARGETS,
        "missing_values": int(np.isnan(data).sum()),
        "missing_percentage": float(np.isnan(data).mean() * 100),
        "missing_cpu_targets": int(
            np.isnan(data[:, :, 0]).sum()
        ),
        "missing_memory_targets": int(
            np.isnan(data[:, :, 1]).sum()
        ),
        "zero_memory_capacity_rows": int(
            metadata_df["zero_memory_capacity_rows"].sum()
        ),
        "output_file": str(output_path),
        "elapsed_seconds": round(time.time() - start, 2)
    }

    with open(
        RESULTS_DIR / "preprocessing_summary_v2.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n========== PREPROCESSING V2 COMPLETE ==========")
    print(json.dumps(summary, indent=2))

    print("\nPer-VM diagnostics:")
    print(metadata_df.describe().to_string())


if __name__ == "__main__":
    main()
