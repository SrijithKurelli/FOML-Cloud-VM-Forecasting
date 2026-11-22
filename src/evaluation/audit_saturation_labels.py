import re
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
RAW_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"

d = np.load(
    ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz",
    allow_pickle=True
)
vm_ids = d["vm_ids"].astype(int)

ANCHOR = 1376314846
INTERVAL = 300
N_STEPS = 8640

files = {}
for p in RAW_DIR.glob("*.csv"):
    m = re.search(r"(\d+)$", p.stem)
    if m:
        files[int(m.group(1))] = p

thresholds = [0.70, 0.80, 0.90]

summary = {
    "cpu": {t: [] for t in thresholds},
    "memory": {t: [] for t in thresholds},
}

event_summary = {
    "cpu": {t: [] for t in thresholds},
    "memory": {t: [] for t in thresholds},
}

zero_capacity = {"cpu": 0, "memory": 0}
total_rows = 0

print("=" * 70)
print("RESOURCE SATURATION LABEL FEASIBILITY AUDIT")
print("=" * 70)

for i, vm_id in enumerate(vm_ids):
    # Match CSV headers robustly, ignoring spaces, punctuation and case.
    canonical_columns = {
        "timestampms": "Timestamp [ms]",
        "cpucapacityprovisionedmhz": "CPU capacity provisioned [MHZ]",
        "cpuusagemhz": "CPU usage [MHZ]",
        "memorycapacityprovisionedkb": "Memory capacity provisioned [KB]",
        "memoryusagekb": "Memory usage [KB]",
    }

    def normalize_column(name):
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    df = pd.read_csv(
        files[int(vm_id)],
        sep=";",
        skipinitialspace=True,
        usecols=lambda c: normalize_column(c) in canonical_columns,
    )

    df.columns = [
        canonical_columns[normalize_column(c)]
        for c in df.columns
    ]

    if set(df.columns) != set(canonical_columns.values()):
        raise ValueError(
            f"VM {vm_id}: unexpected CSV columns: {df.columns.tolist()}"
        )
    df = df.drop_duplicates()

    cols = [
        "Timestamp [ms]",
        "CPU capacity provisioned [MHZ]",
        "CPU usage [MHZ]",
        "Memory capacity provisioned [KB]",
        "Memory usage [KB]",
    ]

    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")

    ts = df["Timestamp [ms]"].to_numpy(float)
    buckets = np.floor(
        (ts - ANCHOR) / INTERVAL
    ).astype(np.int64)

    valid = (
        np.isfinite(ts)
        & (buckets >= 0)
        & (buckets < N_STEPS)
    )

    df = df.loc[valid].copy()
    df["_bucket"] = buckets[valid]

    grouped = df.groupby("_bucket").median()
    grouped = grouped.reindex(np.arange(N_STEPS))

    cpu_cap = grouped[
        "CPU capacity provisioned [MHZ]"
    ].to_numpy()

    cpu_use = grouped[
        "CPU usage [MHZ]"
    ].to_numpy()

    mem_cap = grouped[
        "Memory capacity provisioned [KB]"
    ].to_numpy()

    mem_use = grouped[
        "Memory usage [KB]"
    ].to_numpy()

    zero_capacity["cpu"] += int(
        np.sum(np.isfinite(cpu_cap) & (cpu_cap <= 0))
    )
    zero_capacity["memory"] += int(
        np.sum(np.isfinite(mem_cap) & (mem_cap <= 0))
    )

    cpu_ratio = np.divide(
        cpu_use, cpu_cap,
        out=np.full(N_STEPS, np.nan),
        where=np.isfinite(cpu_cap) & (cpu_cap > 0),
    )

    mem_ratio = np.divide(
        mem_use, mem_cap,
        out=np.full(N_STEPS, np.nan),
        where=np.isfinite(mem_cap) & (mem_cap > 0),
    )

    for name, ratio in [
        ("cpu", cpu_ratio),
        ("memory", mem_ratio),
    ]:
        for threshold in thresholds:
            valid_ratio = np.isfinite(ratio)

            # Positive utilisation slots.
            flags = valid_ratio & (ratio >= threshold)

            prevalence = (
                flags.sum() / valid_ratio.sum()
                if valid_ratio.sum() else np.nan
            )

            # Consecutive positive buckets form a pressure episode.
            starts = flags & ~np.r_[False, flags[:-1]]
            ends = flags & ~np.r_[flags[1:], False]

            runs = np.where(starts)[0]
            run_ends = np.where(ends)[0]

            episode_count = 0
            for a, b in zip(runs, run_ends):
                if b - a + 1 >= 2:
                    episode_count += 1

            summary[name][threshold].append(prevalence)
            event_summary[name][threshold].append(
                episode_count
            )

    if (i + 1) % 100 == 0 or i + 1 == len(vm_ids):
        print(f"Processed {i+1}/{len(vm_ids)} VMs")

print("\n" + "=" * 70)
print("UTILISATION PREVALENCE")
print("=" * 70)

for name in ["cpu", "memory"]:
    print(f"\n{name.upper()}")

    for threshold in thresholds:
        values = np.asarray(summary[name][threshold])
        valid_values = values[np.isfinite(values)]

        print(
            f"Threshold {threshold:.0%} | "
            f"VMs with observations: {len(valid_values)} | "
            f"Median positive rate: "
            f"{np.median(valid_values)*100:.3f}% | "
            f"Total positive rate: "
            f"{np.mean(valid_values)*100:.3f}% | "
            f"VMs with at least one positive: "
            f"{np.sum(valid_values > 0)}"
        )

        episodes = np.asarray(event_summary[name][threshold])

        print(
            f"  Sustained episodes (2+ buckets): "
            f"{episodes.sum()} | "
            f"VMs with episodes: {np.sum(episodes > 0)}"
        )

print("\nZero/invalid capacity observations:")
print(zero_capacity)

print("\nAudit complete.")
