from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = (
    ROOT / "data" / "raw" / "bitbrains" /
    "fastStorage" / "2013-8"
)

VM_IDS = ["1", "2", "3", "4", "5", "10", "100", "1000"]

for vm_id in VM_IDS:
    path = DATA_DIR / f"{vm_id}.csv"

    if not path.exists():
        continue

    df = pd.read_csv(path, sep=";", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]

    timestamp_col = df.columns[0]

    timestamps = pd.to_numeric(
        df[timestamp_col], errors="coerce"
    )

    duplicate_mask = timestamps.duplicated(keep=False)
    duplicate_rows = df.loc[duplicate_mask].copy()

    extra_timestamp_rows = int(
        timestamps.duplicated(keep="first").sum()
    )

    exact_duplicate_rows = int(df.duplicated().sum())

    conflicting_groups = 0
    duplicate_groups = 0

    for _, group in duplicate_rows.groupby(timestamp_col):
        if len(group) > 1:
            duplicate_groups += 1

            distinct_measurements = group.iloc[:, 1:].drop_duplicates()

            if len(distinct_measurements) > 1:
                conflicting_groups += 1

    differences = np.diff(timestamps.dropna().to_numpy())
    interval_counts = Counter(
        differences.astype(int).tolist()
    )

    print("\n" + "=" * 60)
    print(f"VM {vm_id}")
    print("=" * 60)

    print("Total rows:", len(df))
    print("Unique timestamps:", timestamps.nunique())
    print("Extra rows at duplicate timestamps:", extra_timestamp_rows)
    print("Exact duplicate rows:", exact_duplicate_rows)
    print("Duplicate timestamp groups:", duplicate_groups)
    print("Groups with conflicting measurements:", conflicting_groups)
    print("Most common intervals:", interval_counts.most_common(8))

    if len(duplicate_rows):
        print("\nExample repeated-timestamp records:")

        columns = [
            timestamp_col,
            "CPU usage [%]",
            "Memory usage [KB]",
            "Disk read throughput [KB/s]",
            "Network received throughput [KB/s]"
        ]

        print(
            duplicate_rows[columns]
            .sort_values(timestamp_col)
            .head(12)
            .to_string(index=False)
        )

print("\nDiagnostic completed.")
