import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
ELIGIBLE_PATH = ROOT / "results/eligible_vms_full_grid.csv"
OUTPUT_JSON = ROOT / "results/cross_vm_split_1139_v3.json"
OUTPUT_CSV = ROOT / "results/cross_vm_split_1139_v3.csv"

SEED = 42
N_CLUSTERS = 20
TRAIN_END = 6048
N_STEPS = 8640

data = np.load(DATA_PATH, allow_pickle=True)
X = data["data"]
vm_ids = data["vm_ids"].astype(str)
feature_names = [str(v) for v in data["feature_names"]]

eligible = pd.read_csv(ELIGIBLE_PATH)
eligible_ids = set(eligible["vm_id"].astype(str))

assert X.shape == (1139, 8640, 9)
assert len(vm_ids) == 1139
assert set(vm_ids) == eligible_ids

# Create workload profiles using only the first 70% of the timeline.
# This is split construction, not supervised model training.
profile_names = []
profiles = []

for i, vm_id in enumerate(vm_ids):
    row = []

    for feature_idx, name in [(0, "cpu"), (1, "memory")]:
        values = X[i, :TRAIN_END, feature_idx]
        values = values[np.isfinite(values)]

        if len(values) == 0:
            raise ValueError(f"No valid {name} observations for VM {vm_id}")

        stats = [
            np.mean(values),
            np.std(values),
            np.quantile(values, 0.90),
            np.quantile(values, 0.99),
        ]

        row.extend([
            np.log1p(max(float(v), 0.0))
            for v in stats
        ])

    profiles.append(row)

profile_names = [
    "cpu_mean", "cpu_std", "cpu_p90", "cpu_p99",
    "memory_mean", "memory_std", "memory_p90", "memory_p99",
]

profiles = np.asarray(profiles, dtype=np.float64)

scaler = StandardScaler()
Z = scaler.fit_transform(profiles)

# Cluster VMs with similar resource profiles.
kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=SEED,
    n_init=10,
)
cluster_labels = kmeans.fit_predict(Z)

indices = np.arange(len(vm_ids))

# First split: 797 training VMs and 342 held-out VMs.
train_idx, heldout_idx = train_test_split(
    indices,
    test_size=342,
    random_state=SEED,
    stratify=cluster_labels,
)

# Second split: 171 validation and 171 test VMs.
# The held-out group can contain singleton clusters.
# The first split already stratifies training vs held-out VMs.
# Randomly divide the held-out group into equal validation and test sets.
val_idx, test_idx = train_test_split(
    heldout_idx,
    test_size=171,
    random_state=SEED + 1,
)

train_idx = sorted(train_idx.tolist())
val_idx = sorted(val_idx.tolist())
test_idx = sorted(test_idx.tolist())

assert len(train_idx) == 797
assert len(val_idx) == 171
assert len(test_idx) == 171

assert set(train_idx).isdisjoint(val_idx)
assert set(train_idx).isdisjoint(test_idx)
assert set(val_idx).isdisjoint(test_idx)

assignment = {}
for i in train_idx:
    assignment[i] = "train"
for i in val_idx:
    assignment[i] = "validation"
for i in test_idx:
    assignment[i] = "test"

split_df = pd.DataFrame([
    {
        "array_index": i,
        "vm_id": str(vm_ids[i]),
        "split": assignment[i],
        "workload_cluster": int(cluster_labels[i]),
    }
    for i in range(len(vm_ids))
])

split_df.to_csv(OUTPUT_CSV, index=False)

config = {
    "dataset": "Bitbrains FastStorage",
    "dataset_version": "1139vm_v3",
    "random_seed": SEED,
    "split_method": "KMeans workload-profile clustering and stratified allocation",
    "number_of_clusters": N_CLUSTERS,
    "number_of_vms": len(vm_ids),
    "time_steps_per_vm": N_STEPS,
    "number_of_features": X.shape[2],
    "train_vm_count": len(train_idx),
    "validation_vm_count": len(val_idx),
    "test_vm_count": len(test_idx),
    "train_indices": train_idx,
    "validation_indices": val_idx,
    "test_indices": test_idx,
    "train_vm_ids": [str(vm_ids[i]) for i in train_idx],
    "validation_vm_ids": [str(vm_ids[i]) for i in val_idx],
    "test_vm_ids": [str(vm_ids[i]) for i in test_idx],
    "train_target_range": [0, TRAIN_END],
    "validation_target_range": [TRAIN_END, N_STEPS],
    "test_target_range": [TRAIN_END, N_STEPS],
    "lookback_steps": 12,
    "forecast_horizons_steps": [3, 6, 12],
    "forecast_horizons_minutes": [15, 30, 60],
    "profile_features": profile_names,
    "split_policy": (
        "VM-disjoint split. Workload profiles are derived from the first "
        "70% of each VM's time series solely for stratified allocation. "
        "Models are fitted only on training VMs. Validation and test "
        "evaluate the final 30% of separate VM cohorts."
    ),
}

with open(OUTPUT_JSON, "w") as f:
    json.dump(config, f, indent=4)

print("=" * 70)
print("EXPANDED CROSS-VM SPLIT CREATED")
print("=" * 70)

print("Training VMs:", len(train_idx))
print("Validation VMs:", len(val_idx))
print("Test VMs:", len(test_idx))

print("\nCluster distribution:")
print(pd.crosstab(
    split_df["workload_cluster"],
    split_df["split"]
).to_string())

print("\nWorkload profile comparison:")
profile_df = pd.DataFrame(profiles, columns=profile_names)
profile_df["split"] = split_df["split"].values

for split in ["train", "validation", "test"]:
    subset = profile_df[profile_df["split"] == split]
    print(f"\n{split.upper()} ({len(subset)} VMs)")
    print(subset[profile_names].mean().round(4).to_string())

print("\nVM overlap checks: PASSED")
print("Dataset ID checks: PASSED")
print("Training period: 0–6047")
print("Validation period: 6048–8639")
print("Test period: 6048–8639")

print("\nSaved:", OUTPUT_JSON)
print("Saved:", OUTPUT_CSV)
