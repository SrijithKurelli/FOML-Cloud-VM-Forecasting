import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split.json"
SPLIT_CSV = ROOT / "results/cross_vm_split.csv"

METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

SEED = 42
SEARCH_ITERATIONS = 50000

data = np.load(DATA_PATH, allow_pickle=True)
X = data["data"]
vm_ids = data["vm_ids"].astype(str)

n_vms, n_steps, n_features = X.shape
train_end = int(n_steps * 0.70)

assert n_vms == 50

# Preserve the previous random-split results.
backup_files = [
    (SPLIT_PATH, ROOT / "results/cross_vm_split_random.json"),
    (SPLIT_CSV, ROOT / "results/cross_vm_split_random.csv"),
    (
        METRICS_DIR / "cross_vm_statistical_metrics.csv",
        METRICS_DIR / "cross_vm_statistical_metrics_random_split.csv"
    ),
    (
        METRICS_DIR / "cross_vm_statistical_per_vm_metrics.csv",
        METRICS_DIR / "cross_vm_statistical_per_vm_metrics_random_split.csv"
    ),
    (
        PRED_DIR / "cross_vm_statistical_predictions.csv",
        PRED_DIR / "cross_vm_statistical_predictions_random_split.csv"
    ),
]

for source, destination in backup_files:
    if source.exists() and not destination.exists():
        shutil.copy2(source, destination)
        print("Backed up:", destination.name)

# Generate workload profiles from only the first 70% of each VM.
# These are used for stratification, not model fitting.
profile_names = []
profiles = []

for vm_idx in range(n_vms):
    vm_profiles = []

    for feature_idx, prefix in [(0, "cpu"), (1, "memory")]:
        values = X[vm_idx, :train_end, feature_idx]
        values = values[np.isfinite(values)]

        if len(values) == 0:
            raise ValueError(f"No valid values for VM {vm_ids[vm_idx]}")

        vm_profiles.extend([
            np.log1p(max(float(np.mean(values)), 0)),
            np.log1p(max(float(np.std(values)), 0)),
            np.log1p(max(float(np.quantile(values, 0.90)), 0)),
            np.log1p(max(float(np.quantile(values, 0.99)), 0)),
        ])

    profiles.append(vm_profiles)

profile_names = [
    "cpu_mean", "cpu_std", "cpu_p90", "cpu_p99",
    "memory_mean", "memory_std", "memory_p90", "memory_p99"
]

profiles = np.asarray(profiles, dtype=float)

# Standardise profiles so CPU and memory statistics contribute
# comparably to the balancing objective.
center = profiles.mean(axis=0)
scale = profiles.std(axis=0)
scale[scale < 1e-10] = 1.0

Z = (profiles - center) / scale

# Search for an exact 35/7/8 partition that minimises workload
# profile differences between the three groups.
rng = np.random.default_rng(SEED)

best_score = float("inf")
best_groups = None

sizes = [35, 7, 8]

for iteration in range(SEARCH_ITERATIONS):
    permutation = rng.permutation(n_vms)

    groups = [
        permutation[:35],
        permutation[35:42],
        permutation[42:]
    ]

    score = 0.0

    for group in groups:
        group_z = Z[group]
        mean_difference = group_z.mean(axis=0)
        variance_difference = group_z.var(axis=0) - 1.0

        score += len(group) * (
            np.sum(mean_difference ** 2)
            + 0.15 * np.sum(variance_difference ** 2)
        )

    if score < best_score:
        best_score = score
        best_groups = groups

train_idx, val_idx, test_idx = [
    sorted(group.tolist()) for group in best_groups
]

# Verify exact group sizes and disjointness.
assert len(train_idx) == 35
assert len(val_idx) == 7
assert len(test_idx) == 8

assert set(train_idx).isdisjoint(val_idx)
assert set(train_idx).isdisjoint(test_idx)
assert set(val_idx).isdisjoint(test_idx)

split_map = {}
for i in train_idx:
    split_map[i] = "train"
for i in val_idx:
    split_map[i] = "validation"
for i in test_idx:
    split_map[i] = "test"

split_df = pd.DataFrame([
    {
        "array_index": i,
        "vm_id": str(vm_ids[i]),
        "split": split_map[i]
    }
    for i in range(n_vms)
])

split_df.to_csv(SPLIT_CSV, index=False)

config = {
    "random_seed": SEED,
    "split_method": "random_search_stratified_by_workload_profile",
    "stratification_period": [0, train_end],
    "stratification_features": profile_names,
    "stratification_search_iterations": SEARCH_ITERATIONS,
    "best_balance_score": float(best_score),
    "dataset": "Bitbrains FastStorage",
    "number_of_vms": n_vms,
    "time_steps_per_vm": n_steps,
    "number_of_features": n_features,
    "train_vm_count": 35,
    "validation_vm_count": 7,
    "test_vm_count": 8,
    "train_indices": train_idx,
    "validation_indices": val_idx,
    "test_indices": test_idx,
    "train_vm_ids": [str(vm_ids[i]) for i in train_idx],
    "validation_vm_ids": [str(vm_ids[i]) for i in val_idx],
    "test_vm_ids": [str(vm_ids[i]) for i in test_idx],
    "train_target_range": [0, train_end],
    "validation_target_range": [train_end, n_steps],
    "test_target_range": [train_end, n_steps],
    "lookback_steps": 12,
    "forecast_horizons_steps": [3, 6, 12],
    "forecast_horizons_minutes": [15, 30, 60],
    "split_policy": (
        "VM-disjoint split. Workload profiles from the initial 70% "
        "are used only to balance cohort allocation. Models are fitted "
        "only on training VMs. Validation and test evaluate the final "
        "30% of entirely separate VMs."
    )
}

with open(SPLIT_PATH, "w") as f:
    json.dump(config, f, indent=4)

print("\n" + "=" * 65)
print("BALANCED CROSS-VM SPLIT")
print("=" * 65)

print("Training VMs:", config["train_vm_ids"])
print("Validation VMs:", config["validation_vm_ids"])
print("Test VMs:", config["test_vm_ids"])

print("\nWORKLOAD PROFILE COMPARISON")
for name, group in [
    ("TRAIN", train_idx),
    ("VALIDATION", val_idx),
    ("TEST", test_idx)
]:
    print(f"\n{name} ({len(group)} VMs)")
    print(f"{'Profile':<18} {'Mean':>12} {'Std':>12}")

    for j, profile_name in enumerate(profile_names):
        print(
            f"{profile_name:<18}"
            f"{profiles[group, j].mean():>12.4f}"
            f"{profiles[group, j].std():>12.4f}"
        )

print("\nTime ranges:")
print("Training:", [0, train_end])
print("Validation:", [train_end, n_steps])
print("Testing:", [train_end, n_steps])

print("\nVM overlap check: PASSED")
print("Balance score:", best_score)
print("Saved:", SPLIT_PATH)
print("Saved:", SPLIT_CSV)
