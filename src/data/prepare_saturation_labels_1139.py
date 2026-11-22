import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
RAW_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"

OUTPUT_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"

RATIO_PATH = OUTPUT_DIR / "bitbrains_saturation_ratios_1139_v1.npz"
LABEL_PATH = OUTPUT_DIR / "bitbrains_saturation_labels_1139_v1.npz"
SUMMARY_PATH = METRICS_DIR / "saturation_label_summary_1139_v1.csv"
CONFIG_PATH = RESULTS_DIR / "saturation_label_config_1139_v1.json"

ANCHOR = 1376314846
INTERVAL = 300
N_STEPS = 8640
LOOKBACK = 12
HORIZONS = [3, 6]
STRIDE = 3
THRESHOLD = 0.80
MIN_EPISODE_LENGTH = 2

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load processed features and split
# --------------------------------------------------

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

assert X.shape == (1139, N_STEPS, 9)
assert len(groups["train"]) == 797
assert len(groups["validation"]) == 171
assert len(groups["test"]) == 171

# --------------------------------------------------
# Match raw files
# --------------------------------------------------

files = {}

for path in RAW_DIR.glob("*.csv"):
    match = re.search(r"(\d+)$", path.stem)
    if match:
        files[int(match.group(1))] = path

if len(files) != 1250:
    raise RuntimeError(f"Expected 1250 raw CSVs, found {len(files)}")

canonical = {
    "timestampms": "Timestamp [ms]",
    "cpucapacityprovisionedmhz":
        "CPU capacity provisioned [MHZ]",
    "cpuusagemhz": "CPU usage [MHZ]",
    "memorycapacityprovisionedkb":
        "Memory capacity provisioned [KB]",
    "memoryusagekb": "Memory usage [KB]",
}

def normalize_column(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


cpu_ratio = np.full(
    (len(vm_ids), N_STEPS), np.nan, dtype=np.float32
)

memory_ratio = np.full_like(cpu_ratio, np.nan)

start_time = time.time()

print("=" * 70)
print("BUILDING SATURATION LABEL DATASET")
print("=" * 70)
print("VMs:", len(vm_ids))
print("Threshold:", THRESHOLD)
print("Minimum episode length:", MIN_EPISODE_LENGTH, "buckets")

# --------------------------------------------------
# Derive capacity-normalised utilisation
# --------------------------------------------------

for i, vm_id in enumerate(vm_ids):

    df = pd.read_csv(
        files[int(vm_id)],
        sep=";",
        skipinitialspace=True,
        usecols=lambda c: normalize_column(c) in canonical,
    )

    df.columns = [
        canonical[normalize_column(c)] for c in df.columns
    ]

    df = df.drop_duplicates()

    columns = list(canonical.values())
    df[columns] = df[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    ts = df["Timestamp [ms]"].to_numpy(dtype=float)

    safe_ts = np.where(np.isfinite(ts), ts, ANCHOR)

    buckets = np.floor(
        (safe_ts - ANCHOR) / INTERVAL
    ).astype(np.int64)

    inside = (
        np.isfinite(ts)
        & (buckets >= 0)
        & (buckets < N_STEPS)
    )

    df = df.loc[inside].copy()
    df["_bucket"] = buckets[inside]

    grouped = (
        df.groupby("_bucket")[
            columns[1:]
        ]
        .median()
        .reindex(np.arange(N_STEPS))
    )

    cpu_use = grouped[
        "CPU usage [MHZ]"
    ].to_numpy(dtype=float)

    cpu_capacity = grouped[
        "CPU capacity provisioned [MHZ]"
    ].to_numpy(dtype=float)

    memory_use = grouped[
        "Memory usage [KB]"
    ].to_numpy(dtype=float)

    memory_capacity = grouped[
        "Memory capacity provisioned [KB]"
    ].to_numpy(dtype=float)

    cpu_ratio[i] = np.divide(
        cpu_use,
        cpu_capacity,
        out=np.full(N_STEPS, np.nan),
        where=(
            np.isfinite(cpu_use)
            & np.isfinite(cpu_capacity)
            & (cpu_capacity > 0)
        ),
    )

    memory_ratio[i] = np.divide(
        memory_use,
        memory_capacity,
        out=np.full(N_STEPS, np.nan),
        where=(
            np.isfinite(memory_use)
            & np.isfinite(memory_capacity)
            & (memory_capacity > 0)
        ),
    )

    if (i + 1) % 200 == 0 or i + 1 == len(vm_ids):
        print(f"Processed {i+1}/{len(vm_ids)} VMs")

# Save the raw utilisation ratios for future use.
np.savez_compressed(
    RATIO_PATH,
    vm_ids=vm_ids,
    cpu_ratio=cpu_ratio,
    memory_ratio=memory_ratio,
    threshold=np.asarray(THRESHOLD),
)

# --------------------------------------------------
# Detect sustained episode onsets
# --------------------------------------------------

def detect_onsets(ratio, start, end):
    high = np.zeros(N_STEPS, dtype=bool)

    segment = ratio[start:end]

    high[start:end] = (
        np.isfinite(segment)
        & (segment >= THRESHOLD)
    )

    starts = np.where(
        high & ~np.r_[False, high[:-1]]
    )[0]

    ends = np.where(
        high & ~np.r_[high[1:], False]
    )[0]

    onset = np.zeros(N_STEPS, dtype=bool)
    episodes = 0

    for a, b in zip(starts, ends):

        if b - a + 1 >= MIN_EPISODE_LENGTH:
            onset[a] = True
            episodes += 1

    return high, onset, episodes


# --------------------------------------------------
# Create labels and evaluation sample indices
# --------------------------------------------------

label_archive = {}
summary_rows = []

resource = "cpu"
ratios = cpu_ratio

for split_name, indices in groups.items():

    if split_name == "train":
        segment_start = 0
        segment_end = 6048
    else:
        segment_start = 6048
        segment_end = N_STEPS

    print(f"\nCreating {split_name} labels...")

    high_masks = {}
    onset_masks = {}
    episode_counts = {}

    for vm_idx in indices:
        high, onset, episodes = detect_onsets(
            ratios[vm_idx],
            segment_start,
            segment_end,
        )

        high_masks[vm_idx] = high
        onset_masks[vm_idx] = onset
        episode_counts[vm_idx] = episodes

    for horizon in HORIZONS:

        vm_records = []
        origin_records = []
        label_records = []
        current_ratio_records = []

        total_positive = 0
        eligible_count = 0
        vms_with_positive = 0

        origins_all = np.arange(
            max(segment_start, LOOKBACK - 1),
            segment_end - horizon,
            STRIDE,
            dtype=np.int32,
        )

        offsets = np.arange(-LOOKBACK + 1, 1)

        for vm_idx in indices:

            ratio = ratios[vm_idx]
            high = high_masks[vm_idx]
            onset = onset_masks[vm_idx]

            origins = origins_all

            history_indices = (
                origins[:, None] + offsets[None, :]
            )

            histories = X[
                vm_idx, history_indices, :
            ]

            history_valid = np.isfinite(
                histories
            ).all(axis=(1, 2))

            current_valid = (
                np.isfinite(ratio[origins])
                & (ratio[origins] < THRESHOLD)
            )

            # Require fully observed utilisation throughout
            # the forecast horizon to avoid false negatives.
            future_indices = (
                origins[:, None]
                + np.arange(1, horizon + 1)[None, :]
            )

            future_observed = np.isfinite(
                ratio[future_indices]
            ).all(axis=1)

            eligible = (
                history_valid
                & current_valid
                & future_observed
            )

            selected_origins = origins[eligible]

            if len(selected_origins) == 0:
                continue

            prefix = np.concatenate([
                [0],
                np.cumsum(onset.astype(np.int32))
            ])

            labels = (
                prefix[selected_origins + horizon + 1]
                - prefix[selected_origins + 1]
            ) > 0

            # Defensive check: no sample may start during
            # an already-active saturation period.
            assert not high[selected_origins].any()

            eligible_count += len(labels)
            total_positive += int(labels.sum())

            if labels.any():
                vms_with_positive += 1

            vm_records.append(
                np.full(len(labels), vm_idx, dtype=np.int16)
            )

            origin_records.append(
                selected_origins.astype(np.int16)
            )

            label_records.append(
                labels.astype(np.uint8)
            )

            current_ratio_records.append(
                ratio[selected_origins].astype(np.float32)
            )

        vm_arr = np.concatenate(vm_records)
        origin_arr = np.concatenate(origin_records)
        label_arr = np.concatenate(label_records)
        current_arr = np.concatenate(current_ratio_records)

        key = f"{split_name}_{horizon * 5}m"

        label_archive[f"{key}_vm_index"] = vm_arr
        label_archive[f"{key}_origin"] = origin_arr
        label_archive[f"{key}_label"] = label_arr
        label_archive[f"{key}_current_cpu_ratio"] = current_arr

        event_count = sum(
            episode_counts.values()
        )

        positive_vm_count = len(
            np.unique(vm_arr[label_arr == 1])
        )

        summary_rows.append({
            "resource": resource,
            "threshold": THRESHOLD,
            "split": split_name,
            "horizon_minutes": horizon * 5,
            "VMs": len(indices),
            "sustained_episodes": event_count,
            "VMs_with_saturation_episodes": sum(
                count > 0 for count in episode_counts.values()
            ),
            "eligible_samples": eligible_count,
            "positive_samples": total_positive,
            "negative_samples": eligible_count - total_positive,
            "positive_prevalence_pct": (
                100.0 * total_positive / eligible_count
            ),
            "VMs_with_positive_forecasts": positive_vm_count,
        })

        print(
            f"{key}: samples={eligible_count:,} | "
            f"positive={total_positive:,} | "
            f"prevalence="
            f"{100*total_positive/eligible_count:.4f}% | "
            f"positive VMs={positive_vm_count}"
        )

# --------------------------------------------------
# Save final arrays and configuration
# --------------------------------------------------

np.savez_compressed(
    LABEL_PATH,
    **label_archive,
)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(SUMMARY_PATH, index=False)

label_config = {
    "dataset": "Bitbrains FastStorage",
    "vm_count": len(vm_ids),
    "threshold": THRESHOLD,
    "resource": resource,
    "minimum_episode_length_buckets": MIN_EPISODE_LENGTH,
    "minimum_episode_length_minutes": MIN_EPISODE_LENGTH * 5,
    "lookback_steps": LOOKBACK,
    "lookback_minutes": LOOKBACK * 5,
    "horizons_steps": HORIZONS,
    "horizons_minutes": [h * 5 for h in HORIZONS],
    "sample_stride": STRIDE,
    "event_definition": (
        "A new onset where CPU usage / provisioned CPU capacity "
        "crosses 80% and remains at or above the threshold for "
        "at least two consecutive five-minute buckets."
    ),
    "label_definition": (
        "Positive if a new sustained event onset occurs within "
        "the forecast horizon. Origins already at or above the "
        "threshold are excluded."
    ),
    "missing_data_policy": (
        "Require a complete 12-step multivariate input history "
        "and fully observed utilisation throughout the forecast "
        "horizon. No interpolation."
    ),
    "split_policy": (
        "797 training VMs in first 70% of timeline; "
        "171 validation and 171 test VMs in final 30%."
    ),
    "ratio_path": str(RATIO_PATH),
    "label_path": str(LABEL_PATH),
}

with open(CONFIG_PATH, "w") as f:
    json.dump(label_config, f, indent=4)

print("\n" + "=" * 70)
print("SATURATION CLASSIFICATION DATASET COMPLETE")
print("=" * 70)

print(summary_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.5f}"
))

print("\nRatio dataset:", RATIO_PATH)
print("Label dataset:", LABEL_PATH)
print("Summary:", SUMMARY_PATH)
print("Configuration:", CONFIG_PATH)
print("Total runtime:", round(time.time() - start_time, 2), "seconds")
