from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT / "data" / "raw" / "bitbrains" /
    "fastStorage" / "2013-8"
)

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(
    DATA_DIR.glob("*.csv"),
    key=lambda p: int(p.stem)
)

if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

print("=" * 65)
print("BITBRAINS FASTSTORAGE DATASET AUDIT")
print("=" * 65)
print(f"Data directory: {DATA_DIR}")
print(f"VM files found: {len(files)}")

start_time = time.time()

feature_stats = {}
vm_results = []
interval_counts = Counter()
correlation_samples = []
errors = []

total_rows = 0
total_missing = 0
total_invalid_values = 0
total_duplicates = 0
total_non_monotonic = 0
total_non_300_intervals = 0

column_names = None

for index, path in enumerate(files, 1):

    try:
        df = pd.read_csv(
            path,
            sep=";",
            skipinitialspace=True,
            encoding="utf-8-sig",
            low_memory=False
        )

        df.columns = [
            str(c).replace("\ufeff", "").strip()
            for c in df.columns
        ]

        if column_names is None:
            column_names = list(df.columns)

            for col in column_names:
                feature_stats[col] = {
                    "count": 0,
                    "missing": 0,
                    "sum": 0.0,
                    "sum_sq": 0.0,
                    "min": np.inf,
                    "max": -np.inf,
                    "negative": 0
                }

        if len(df.columns) != 11:
            errors.append({
                "file": path.name,
                "error": f"Expected 11 columns, got {len(df.columns)}"
            })
            continue

        df = df.apply(
            lambda col: pd.to_numeric(
                col.astype(str).str.strip(),
                errors="coerce"
            )
        )

        total_rows += len(df)
        total_missing += int(df.isna().sum().sum())

        vm_id = path.stem

        for col in column_names:

            series = df[col]
            values = series.dropna().to_numpy(dtype=np.float64)

            stats = feature_stats[col]

            stats["count"] += len(values)
            stats["missing"] += int(series.isna().sum())

            if len(values):
                stats["sum"] += float(np.sum(values))
                stats["sum_sq"] += float(np.sum(values ** 2))
                stats["min"] = min(stats["min"], float(values.min()))
                stats["max"] = max(stats["max"], float(values.max()))
                stats["negative"] += int(np.sum(values < 0))

        # Timestamp analysis
        timestamps = df.iloc[:, 0].to_numpy(dtype=np.float64)
        timestamps = timestamps[np.isfinite(timestamps)]

        if len(timestamps) > 1:

            differences = np.diff(timestamps)

            duplicate_count = int(np.sum(differences == 0))
            non_monotonic_count = int(np.sum(differences < 0))

            positive_diffs = differences[differences > 0]

            duplicate_rows = duplicate_count
            total_duplicates += duplicate_count
            total_non_monotonic += non_monotonic_count

            if len(positive_diffs):
                rounded_diffs = np.rint(positive_diffs).astype(int)

                interval_counts.update(rounded_diffs.tolist())

                non_300 = int(np.sum(rounded_diffs != 300))
                total_non_300_intervals += non_300

                median_interval = float(np.median(positive_diffs))
                minimum_interval = float(np.min(positive_diffs))
                maximum_interval = float(np.max(positive_diffs))
                gap_count = int(np.sum(positive_diffs > 300))

            else:
                median_interval = None
                minimum_interval = None
                maximum_interval = None
                gap_count = 0

            vm_results.append({
                "vm_id": vm_id,
                "rows": len(df),
                "start_timestamp": float(timestamps[0]),
                "end_timestamp": float(timestamps[-1]),
                "time_span_hours": float(
                    (timestamps[-1] - timestamps[0]) / 3600
                ),
                "median_interval_seconds": median_interval,
                "minimum_interval": minimum_interval,
                "maximum_interval": maximum_interval,
                "gaps_over_300_units": gap_count,
                "non_300_intervals": (
                    non_300 if len(positive_diffs) else 0
                ),
                "duplicate_timestamps": duplicate_count,
                "non_monotonic_intervals": non_monotonic_count
            })

        # Collect a small, evenly spaced sample for correlation analysis
        feature_cols = column_names[1:]

        if len(df) > 0:
            sample_size = min(200, len(df))

            sample_indices = np.linspace(
                0, len(df) - 1, sample_size, dtype=int
            )

            sample = df.iloc[sample_indices][feature_cols]

            correlation_samples.append(sample)

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(files)} VMs | "
                f"Rows: {total_rows:,}"
            )

    except Exception as exc:
        errors.append({
            "file": path.name,
            "error": str(exc)
        })


# Feature statistics
feature_rows = []

for col, stats in feature_stats.items():

    count = stats["count"]

    if count:
        mean = stats["sum"] / count
        variance = max(
            stats["sum_sq"] / count - mean ** 2,
            0.0
        )
        std = np.sqrt(variance)

        minimum = stats["min"]
        maximum = stats["max"]
    else:
        mean = std = minimum = maximum = np.nan

    feature_rows.append({
        "feature": col,
        "valid_count": count,
        "missing_count": stats["missing"],
        "missing_percentage": (
            stats["missing"] /
            max(total_rows, 1) * 100
        ),
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "std": std,
        "negative_count": stats["negative"]
    })


feature_df = pd.DataFrame(feature_rows)
vm_df = pd.DataFrame(vm_results)

feature_df.to_csv(
    OUTPUT_DIR / "feature_summary.csv",
    index=False
)

vm_df.to_csv(
    OUTPUT_DIR / "vm_audit.csv",
    index=False
)

# Correlation on an evenly sampled subset of each VM
if correlation_samples:
    correlation_data = pd.concat(
        correlation_samples,
        ignore_index=True
    )

    correlation_matrix = correlation_data.corr()

    correlation_matrix.to_csv(
        OUTPUT_DIR / "feature_correlation.csv"
    )

# Timestamp interpretation
first_timestamp = (
    vm_df["start_timestamp"].dropna().iloc[0]
    if not vm_df.empty else None
)

median_interval_all = (
    float(vm_df["median_interval_seconds"].median())
    if not vm_df.empty else None
)

if first_timestamp and 1e9 < first_timestamp < 1e10:
    timestamp_interpretation = (
        "Likely Unix seconds, despite the header saying [ms]"
    )
    first_date = datetime.fromtimestamp(
        first_timestamp,
        tz=timezone.utc
    ).isoformat()
else:
    timestamp_interpretation = "Requires manual verification"
    first_date = None

summary = {
    "dataset": "Bitbrains FastStorage",
    "vm_files_found": len(files),
    "successfully_audited_vms": len(vm_df),
    "total_observations": total_rows,
    "total_missing_cells": total_missing,
    "duplicate_timestamps": total_duplicates,
    "non_monotonic_intervals": total_non_monotonic,
    "intervals_not_equal_to_300": total_non_300_intervals,
    "median_vm_interval": median_interval_all,
    "first_timestamp": first_timestamp,
    "interpreted_first_timestamp_utc": first_date,
    "timestamp_interpretation": timestamp_interpretation,
    "most_common_intervals": [
        {
            "interval": int(k),
            "count": int(v)
        }
        for k, v in interval_counts.most_common(10)
    ],
    "column_names": column_names,
    "audit_errors": errors,
    "elapsed_seconds": round(time.time() - start_time, 2)
}

with open(
    OUTPUT_DIR / "audit_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print(json.dumps(summary, indent=2))

print("\nFeature summary:")
print(feature_df.to_string(index=False))

print("\nFirst 10 VM records:")
print(vm_df.head(10).to_string(index=False))

print("\nGenerated files:")
print("results/audit_summary.json")
print("results/feature_summary.csv")
print("results/vm_audit.csv")
print("results/feature_correlation.csv")
