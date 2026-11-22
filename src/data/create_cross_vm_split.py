import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "bitbrains_faststorage_50vm_v2.npz"
METADATA_PATH = ROOT / "results" / "preprocessing_metadata_v2.csv"
OUTPUT_CSV = ROOT / "results" / "cross_vm_split.csv"
OUTPUT_JSON = ROOT / "results" / "cross_vm_split.json"

SEED = 42

data = np.load(DATA_PATH, allow_pickle=True)
vm_ids = data["vm_ids"].astype(str)
timestamps = data["timestamps"]

n_vms, n_steps, n_features = data["data"].shape

assert n_vms == 50, f"Expected 50 VMs, found {n_vms}"
assert n_steps == 8640, f"Expected 8640 time steps, found {n_steps}"

# Reproducible random VM-level split.
rng = np.random.default_rng(SEED)
permutation = rng.permutation(n_vms)

train_idx = sorted(permutation[:35].tolist())
val_idx = sorted(permutation[35:42].tolist())
test_idx = sorted(permutation[42:].tolist())

split_map = {}
for idx in train_idx:
    split_map[idx] = "train"
for idx in val_idx:
    split_map[idx] = "validation"
for idx in test_idx:
    split_map[idx] = "test"

rows = []
for idx, vm_id in enumerate(vm_ids):
    rows.append({
        "array_index": idx,
        "vm_id": str(vm_id),
        "split": split_map[idx]
    })

split_df = pd.DataFrame(rows)
split_df.to_csv(OUTPUT_CSV, index=False)

train_end = int(n_steps * 0.70)
val_end = int(n_steps * 0.85)

config = {
    "random_seed": SEED,
    "dataset": "Bitbrains FastStorage",
    "number_of_vms": n_vms,
    "time_steps_per_vm": n_steps,
    "number_of_features": n_features,
    "train_vm_count": len(train_idx),
    "validation_vm_count": len(val_idx),
    "test_vm_count": len(test_idx),
    "train_indices": train_idx,
    "validation_indices": val_idx,
    "test_indices": test_idx,
    "train_vm_ids": [str(vm_ids[i]) for i in train_idx],
    "validation_vm_ids": [str(vm_ids[i]) for i in val_idx],
    "test_vm_ids": [str(vm_ids[i]) for i in test_idx],
    "train_target_range": [0, train_end],
    "validation_target_range": [train_end, val_end],
    "test_target_range": [val_end, n_steps],
    "lookback_steps": 12,
    "forecast_horizons_steps": [3, 6, 12],
    "forecast_horizons_minutes": [15, 30, 60],
    "split_policy": (
        "VM-disjoint split. Train on first 70% of time from training VMs; "
        "validate on the next 15% of validation VMs; test on final 15% "
        "of test VMs. Earlier observations from held-out VMs may be used "
        "only as historical forecast inputs, never for model fitting."
    )
}

# Verify disjointness.
assert set(train_idx).isdisjoint(val_idx)
assert set(train_idx).isdisjoint(test_idx)
assert set(val_idx).isdisjoint(test_idx)
assert len(train_idx) + len(val_idx) + len(test_idx) == n_vms

with open(OUTPUT_JSON, "w") as f:
    json.dump(config, f, indent=4)

print("=" * 65)
print("CROSS-VM EXPERIMENT SPLIT CREATED")
print("=" * 65)
print(f"Dataset shape: {data['data'].shape}")
print(f"Timestamp range: {timestamps[0]} to {timestamps[-1]}")
print(f"\nTraining VMs ({len(train_idx)}):")
print(config["train_vm_ids"])
print(f"\nValidation VMs ({len(val_idx)}):")
print(config["validation_vm_ids"])
print(f"\nTest VMs ({len(test_idx)}):")
print(config["test_vm_ids"])
print("\nTarget time ranges:")
print(f"Training:   0 to {train_end - 1}")
print(f"Validation: {train_end} to {val_end - 1}")
print(f"Testing:    {val_end} to {n_steps - 1}")

metadata = pd.read_csv(METADATA_PATH)
assert set(metadata["vm_id"].astype(str)) == set(vm_ids)
print("\nMetadata VM IDs verified.")
print("VM overlap check: PASSED")
print(f"\nSaved: {OUTPUT_CSV}")
print(f"Saved: {OUTPUT_JSON}")
