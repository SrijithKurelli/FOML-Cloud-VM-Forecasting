import re
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
RAW_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"

OUTPUT = ROOT / "results/metrics/saturation_early_warning_feasibility_1139.csv"

ANCHOR = 1376314846
INTERVAL = 300
N_STEPS = 8640
LOOKBACK = 12
TRAIN_END = 6048
HORIZONS = [3, 6]
THRESHOLDS = [0.70, 0.80, 0.90]
STRIDE = 3

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"]
vm_ids = d["vm_ids"].astype(str)

with open(SPLIT_PATH) as f:
    cfg = json.load(f)

groups = {
    "train": cfg["train_indices"],
    "validation": cfg["validation_indices"],
    "test": cfg["test_indices"],
}

assert X.shape == (1139, 8640, 9)

# Locate raw VM files.
files = {}
for p in RAW_DIR.glob("*.csv"):
    m = re.search(r"(\d+)$", p.stem)
    if m:
        files[int(m.group(1))] = p

# Raw capacity-normalised utilisation.
ratios = {
    "cpu": np.full((len(vm_ids), N_STEPS), np.nan, dtype=np.float32),
    "memory": np.full((len(vm_ids), N_STEPS), np.nan, dtype=np.float32),
}

canonical = {
    "timestampms": "Timestamp [ms]",
    "cpucapacityprovisionedmhz": "CPU capacity provisioned [MHZ]",
    "cpuusagemhz": "CPU usage [MHZ]",
    "memorycapacityprovisionedkb": "Memory capacity provisioned [KB]",
    "memoryusagekb": "Memory usage [KB]",
}

def normalise(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

print("=" * 70)
print("EARLY-WARNING LABEL FEASIBILITY")
print("=" * 70)

for i, vm_id in enumerate(vm_ids):
    df = pd.read_csv(
        files[int(vm_id)],
        sep=";",
        skipinitialspace=True,
        usecols=lambda c: normalise(c) in canonical,
    )

    df.columns = [canonical[normalise(c)] for c in df.columns]
    df = df.drop_duplicates()

    columns = list(canonical.values())
    df[columns] = df[columns].apply(pd.to_numeric, errors="coerce")

    ts = df["Timestamp [ms]"].to_numpy(float)
    buckets = np.floor((ts - ANCHOR) / INTERVAL).astype(np.int64)

    inside = (
        np.isfinite(ts)
        & (buckets >= 0)
        & (buckets < N_STEPS)
    )

    df = df.loc[inside].copy()
    df["_bucket"] = buckets[inside]

    grouped = df.groupby("_bucket").median().reindex(
        np.arange(N_STEPS)
    )

    cpu_cap = grouped["CPU capacity provisioned [MHZ]"].to_numpy()
    cpu_use = grouped["CPU usage [MHZ]"].to_numpy()

    mem_cap = grouped["Memory capacity provisioned [KB]"].to_numpy()
    mem_use = grouped["Memory usage [KB]"].to_numpy()

    ratios["cpu"][i] = np.divide(
        cpu_use, cpu_cap,
        out=np.full(N_STEPS, np.nan),
        where=np.isfinite(cpu_cap) & (cpu_cap > 0),
    )

    ratios["memory"][i] = np.divide(
        mem_use, mem_cap,
        out=np.full(N_STEPS, np.nan),
        where=np.isfinite(mem_cap) & (mem_cap > 0),
    )

    if (i + 1) % 200 == 0 or i + 1 == len(vm_ids):
        print(f"Processed {i+1}/{len(vm_ids)} VMs")


def sustained_episode_onsets(values, threshold, segment_start, segment_end):
    """Return full-timeline onset and high-utilisation masks."""
    segment = values[segment_start:segment_end]
    valid = np.isfinite(segment)
    segment_high = valid & (segment >= threshold)

    starts = np.where(
        segment_high & ~np.r_[False, segment_high[:-1]]
    )[0]

    ends = np.where(
        segment_high & ~np.r_[segment_high[1:], False]
    )[0]

    # Both arrays use absolute timeline indexing.
    onset = np.zeros(len(values), dtype=bool)
    high = np.zeros(len(values), dtype=bool)

    high[segment_start:segment_end] = segment_high

    episode_count = 0

    for a, b in zip(starts, ends):
        if b - a + 1 >= 2:
            absolute_start = segment_start + a
            onset[absolute_start] = True
            episode_count += 1

    return onset, high, episode_count


rows = []

for resource in ["cpu", "memory"]:
    print(f"\nAnalysing {resource.upper()}...")

    for threshold in THRESHOLDS:
        for split, indices in groups.items():

            segment_start = 0 if split == "train" else TRAIN_END
            segment_end = TRAIN_END if split == "train" else N_STEPS

            total_episodes = 0
            vms_with_episodes = 0
            positive_samples_by_horizon = {h: 0 for h in HORIZONS}
            eligible_samples_by_horizon = {h: 0 for h in HORIZONS}
            positive_vms_by_horizon = {h: 0 for h in HORIZONS}

            for vm_idx in indices:
                values = ratios[resource][vm_idx]

                onset, high, episode_count = (
                    sustained_episode_onsets(
                        values, threshold,
                        segment_start, segment_end
                    )
                )

                total_episodes += episode_count
                vms_with_episodes += int(episode_count > 0)

                # Only consider origins where a new event could be warned
                # about; do not treat an already-active event as a new one.
                for horizon in HORIZONS:
                    if split == "train":
                        origins = np.arange(
                            LOOKBACK - 1,
                            segment_end - horizon,
                            STRIDE,
                        )
                    else:
                        origins = np.arange(
                            segment_start,
                            segment_end - horizon,
                            STRIDE,
                        )

                    # Must have valid current utilisation below threshold.
                    current_valid = np.isfinite(values[origins])
                    currently_not_high = ~high[origins]

                    # All 9 input features must have complete histories.
                    history_valid = np.ones(len(origins), dtype=bool)

                    for j, origin in enumerate(origins):
                        history = X[
                            vm_idx,
                            origin - LOOKBACK + 1:origin + 1,
                            :
                        ]
                        history_valid[j] = (
                            history.shape == (LOOKBACK, X.shape[2])
                            and np.isfinite(history).all()
                        )

                    eligible = (
                        current_valid
                        & currently_not_high
                        & history_valid
                    )

                    # Any new sustained-event onset in the next horizon.
                    prefix = np.concatenate([
                        [0],
                        np.cumsum(onset.astype(np.int32))
                    ])

                    future_events = (
                        prefix[origins + horizon + 1]
                        - prefix[origins + 1]
                    ) > 0

                    labels = future_events[eligible]

                    eligible_samples_by_horizon[horizon] += len(labels)
                    positive_samples_by_horizon[horizon] += int(labels.sum())

                    if labels.any():
                        positive_vms_by_horizon[horizon] += 1

            for horizon in HORIZONS:
                eligible_count = eligible_samples_by_horizon[horizon]
                positive_count = positive_samples_by_horizon[horizon]

                rows.append({
                    "resource": resource,
                    "threshold": threshold,
                    "split": split,
                    "horizon_minutes": horizon * 5,
                    "sustained_episodes": total_episodes,
                    "VMs_with_episodes": vms_with_episodes,
                    "eligible_origins": eligible_count,
                    "positive_origins": positive_count,
                    "negative_origins": eligible_count - positive_count,
                    "positive_prevalence_pct": (
                        100 * positive_count / eligible_count
                        if eligible_count else np.nan
                    ),
                    "VMs_with_positive_forecasts": (
                        positive_vms_by_horizon[horizon]
                    ),
                })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT, index=False)

print("\n" + "=" * 70)
print("EARLY-WARNING LABEL COUNTS")
print("=" * 70)

print(
    result[
        [
            "resource", "threshold", "split",
            "horizon_minutes", "sustained_episodes",
            "VMs_with_episodes", "eligible_origins",
            "positive_origins", "positive_prevalence_pct",
            "VMs_with_positive_forecasts",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved:", OUTPUT)
print("\nEARLY-WARNING FEASIBILITY AUDIT COMPLETE")
