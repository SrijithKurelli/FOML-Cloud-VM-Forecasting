from pathlib import Path
import json
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data/processed"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Dataset-wide five-minute grid
GRID_START = 1376314846
GRID_END = 1378906798
INTERVAL = 300
GRID_SIZE = 8640

# Initial development subset
MAX_VMS = 50
SEED = 42

FEATURES = [
    "cpu_usage_pct",
    "memory_usage_pct",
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
    "memory_usage_pct",
]

GRID_TIMESTAMPS = (
    GRID_START + np.arange(GRID_SIZE, dtype=np.int64) * INTERVAL
)


def select_vms():
    selection_path = RESULTS_DIR / "vm_duration_selection.csv"

    if not selection_path.exists():
        raise FileNotFoundError(
            "Run audit_vm_duration.py before preprocessing."
        )

    df = pd.read_csv(selection_path)

    candidates = df[
        (df["active_days"] >= 29) &
        (df["coverage_percentage"] >= 99.5) &
        (df["first_grid_slot"] == 0) &
        (df["last_grid_slot"] == GRID_SIZE - 1)
    ].copy()

    if len(candidates) < 30:
        raise RuntimeError(
            f"Only {len(candidates)} VMs qualify. "
            "Review the selection criteria."
        )

    selected = candidates.sample(
        n=min(MAX_VMS, len(candidates)),
        random_state=SEED
    )

    selected["vm_id"] = selected["vm_id"].astype(str)

    selected = selected.sort_values(
        "vm_id",
        key=lambda x: x.astype(int)
    )

    selected.to_csv(
        RESULTS_DIR / "selected_vms.csv",
        index=False
    )

    return selected


def process_vm(vm_id):
    path = DATA_DIR / f"{vm_id}.csv"

    df = pd.read_csv(
        path,
        sep=";",
        skipinitialspace=True,
        encoding="utf-8-sig"
    )

    df.columns = [str(c).strip() for c in df.columns]

    required = [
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

    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"VM {vm_id}: missing columns {missing_columns}"
        )

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    original_rows = len(df)

    df = df.dropna(subset=["Timestamp [ms]"])
    df = df.drop_duplicates()

    timestamps = df["Timestamp [ms]"].to_numpy(dtype=np.float64)

    # Map observations to nearest common 5-minute grid point.
    # Last endpoint observations are retained in the final slot.
    raw_slots = np.floor(
        (timestamps - GRID_START) / INTERVAL + 0.5
    ).astype(np.int64)

    slots = raw_slots.copy()

    final_slot_mapping = int(np.sum(slots == GRID_SIZE))
    slots[slots == GRID_SIZE] = GRID_SIZE - 1

    valid = (slots >= 0) & (slots < GRID_SIZE)

    df = df.loc[valid].copy()
    timestamps = timestamps[valid]
    slots = slots[valid]

    if len(df) == 0:
        raise ValueError(f"VM {vm_id}: no observations on grid")

    # Measure distance from the assigned grid positions.
    assigned_grid_times = GRID_START + slots * INTERVAL

    offsets = np.abs(timestamps - assigned_grid_times)

    # Construct model features.
    cpu_capacity = df["CPU capacity provisioned [MHZ]"]
    memory_capacity = df["Memory capacity provisioned [KB]"]

    features = pd.DataFrame(index=df.index)

    features["cpu_usage_pct"] = df["CPU usage [%]"]

    features["memory_usage_pct"] = (
        df["Memory usage [KB]"] /
        memory_capacity.where(memory_capacity > 0)
    ) * 100.0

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
    features["cpu_capacity_mhz"] = cpu_capacity
    features["memory_capacity_gb"] = (
        memory_capacity / (1024.0 ** 2)
    )

    features = features.replace(
        [np.inf, -np.inf], np.nan
    )

    features["grid_slot"] = slots

    # Multiple observations mapped to the same grid position
    # are consolidated using median aggregation.
    grouped = features.groupby("grid_slot")[FEATURES].median()

    # Create the complete common time grid.
    aligned = grouped.reindex(
        np.arange(GRID_SIZE)
    )

    matrix = aligned[FEATURES].to_numpy(dtype=np.float32)

    # Verify raw CPU percentage against usage / provisioned capacity.
    calculated_cpu_pct = (
        df["CPU usage [MHZ]"] /
        cpu_capacity.where(cpu_capacity > 0)
    ) * 100.0

    cpu_difference = (
        df["CPU usage [%]"] - calculated_cpu_pct
    ).abs()

    return matrix, {
        "vm_id": vm_id,
        "original_rows": original_rows,
        "rows_after_exact_dedup": len(df),
        "grid_slots_with_observations": int(
            grouped.shape[0]
        ),
        "missing_grid_slots": int(
            aligned[FEATURES].isna().any(axis=1).sum()
        ),
        "grid_collision_extra_rows": int(
            len(df) - len(grouped)
        ),
        "final_endpoint_mappings": final_slot_mapping,
        "max_grid_offset_seconds": float(offsets.max()),
        "p99_grid_offset_seconds": float(
            np.quantile(offsets, 0.99)
        ),
        "mean_cpu_percentage_consistency_error": float(
            cpu_difference.mean()
        ),
        "max_cpu_percentage_consistency_error": float(
            cpu_difference.max()
        ),
        "missing_feature_values": int(
            np.isnan(matrix).sum()
        ),
    }


def main():
    start_time = time.time()

    print("=" * 65)
    print("BITBRAINS PREPROCESSING")
    print("=" * 65)

    selected = select_vms()

    print(f"Qualifying VMs: {len(selected)}")
    print(f"Selected VMs: {len(selected)}")

    arrays = []
    metadata = []
    failures = []

    for i, vm_id in enumerate(selected["vm_id"], 1):
        try:
            matrix, info = process_vm(vm_id)

            arrays.append(matrix)
            metadata.append(info)

            if i % 10 == 0:
                print(f"Processed {i}/{len(selected)} VMs")

        except Exception as exc:
            failures.append({
                "vm_id": vm_id,
                "error": str(exc)
            })
            print(f"ERROR on VM {vm_id}: {exc}")

    if not arrays:
        raise RuntimeError("No VMs were successfully processed.")

    data = np.stack(arrays, axis=0)

    vm_ids = np.array(
        [m["vm_id"] for m in metadata]
    )

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        RESULTS_DIR / "preprocessing_metadata.csv",
        index=False
    )

    output_path = PROCESSED_DIR / "bitbrains_faststorage_50vm.npz"

    np.savez_compressed(
        output_path,
        data=data,
        vm_ids=vm_ids,
        feature_names=np.array(FEATURES),
        target_names=np.array(TARGETS),
        timestamps=GRID_TIMESTAMPS,
    )

    summary = {
        "selected_vms": len(selected),
        "successfully_processed_vms": len(arrays),
        "failed_vms": failures,
        "data_shape": list(data.shape),
        "feature_names": FEATURES,
        "target_names": TARGETS,
        "missing_values": int(np.isnan(data).sum()),
        "missing_percentage": float(
            np.isnan(data).mean() * 100
        ),
        "mean_grid_collisions_per_vm": float(
            metadata_df["grid_collision_extra_rows"].mean()
        ),
        "mean_missing_slots_per_vm": float(
            metadata_df["missing_grid_slots"].mean()
        ),
        "output_file": str(output_path),
        "elapsed_seconds": round(time.time() - start_time, 2)
    }

    with open(
        RESULTS_DIR / "preprocessing_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETE")
    print("=" * 65)

    print(json.dumps(summary, indent=2))
    print("\nMetadata:")
    print(metadata_df.describe().to_string())


if __name__ == "__main__":
    main()
