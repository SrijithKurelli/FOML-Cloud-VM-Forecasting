"""Replay six archived 120-minute TCNs on non-overlapping hourly blocks.

From repo root, after extracting the verified prepared dataset ZIP:
    python src/management/generate_predictions.py

No fitting. All origins are common across methods, horizons and seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
MANIFEST = ROOT / "results/metrics/context_prepared_sha256.txt"
SELECTION = ROOT / "results/metrics/memory_context_seed_selection_1139_v1.json"
OUTPUT = ROOT / "results/predictions/resource_management_blocks_1139_v1.npz"
SEEDS = (7, 21, 42, 84, 123, 2026)
CONTEXT = 24
STEPS = 12


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_inputs() -> dict:
    selection = json.loads(SELECTION.read_text())
    if selection["selected_context_steps"] != CONTEXT or tuple(selection["seeds"]) != SEEDS:
        raise ValueError("Unexpected selected context or seed list")
    if sha256(MANIFEST) != selection["prepared_manifest_sha256"]:
        raise ValueError("Prepared manifest does not match archived experiment")
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Prepared input hash differs: {name}")
    for seed in SEEDS:
        filename = ROOT / f"artifacts/context_trials/context-train-{seed}-{CONTEXT}/model.pt"
        if sha256(filename) != selection["selected_checkpoint_sha256_by_seed"][str(seed)]:
            raise ValueError(f"Archived checkpoint hash differs: {seed}")
    return selection


def block_origins(start: int, stop: int) -> np.ndarray:
    """At origin t, predict t+1,...,t+12. Each target bucket occurs once."""
    return np.arange(start - 1, stop - STEPS, STEPS, dtype=np.int32)


def eligible_origins(scaled: np.ndarray, raw: np.ndarray, memory: int,
                     capacity: int, start: int, stop: int) -> np.ndarray:
    origins = block_origins(start, stop)
    if len(origins) == 0:
        return origins
    if origins[0] < CONTEXT - 1:
        raise ValueError("Insufficient historical context")
    history = scaled[origins[:, None] + np.arange(1 - CONTEXT, 1)]
    target = raw[origins[:, None] + np.arange(1, STEPS + 1), memory]
    # Capacity is finite because it is part of the full origin history.
    keep = (np.isfinite(history).all(axis=(1, 2)) &
            np.isfinite(target).all(axis=1) &
            (target >= 0).all(axis=1))
    return origins[keep]


def main(threads: int) -> None:
    # Imports are delayed so eligibility can be tested without PyTorch.
    import torch
    sys.path.insert(0, str(ROOT / "src/models"))
    import train_memory_feature_ablation_1139 as ablation

    verify_inputs()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    data = ablation.load_project_data()
    raw = np.load(ablation.DATA_PATH, allow_pickle=True)["data"]
    capacity_index = data["feature_names"].index("memory_capacity_gb")
    mi = data["memory_index"]
    features = ablation.FEATURE_SETS["all_usage_features"]
    models = []
    for seed in SEEDS:
        model = ablation.MemoryOnlyTCN(n_features=len(features), lookback=CONTEXT, forecast_steps=STEPS)
        path = ROOT / f"artifacts/context_trials/context-train-{seed}-{CONTEXT}/model.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval())

    pieces: dict[str, list[np.ndarray]] = {k: [] for k in (
        "split", "vm_id", "origin", "actual", "capacity", "ewma", "persistence",
        "mean_history", "std_history", "range_history", "trend_history", "seed_predictions")}
    missing: dict[str, list[str]] = {}
    with torch.inference_mode():
        for split, indices, start, stop in (
                ("validation", data["val_indices"], data["val_start"], data["val_end"]),
                ("test", data["test_indices"], data["test_start"], data["test_end"])):
            missing[split] = []
            for k, vm in enumerate(indices):
                origins = eligible_origins(data["X"][vm], raw[vm], mi, capacity_index, start, stop)
                vid = str(data["vm_ids"][vm])
                if not len(origins):
                    missing[split].append(vid)
                    continue
                hi = origins[:, None] + np.arange(1 - CONTEXT, 1)
                fi = origins[:, None] + np.arange(1, STEPS + 1)
                h = np.ascontiguousarray(data["X"][vm, hi][:, :, features], dtype=np.float32)
                hr = raw[vm, hi, mi]
                current = raw[vm, origins, mi]
                # Match the committed EWMA definition, using its last 12 observations.
                ewma_history = ablation.inverse_memory(data["X"][vm, hi[:, -12:], mi], mi,
                                                        data["medians"], data["scales"])
                ewma = ablation.calculate_ewma(ewma_history)
                batch = torch.from_numpy(h)
                seed_preds = np.stack([
                    ablation.inverse_memory(model(batch).cpu().numpy(), mi, data["medians"], data["scales"])
                    for model in models], axis=1)
                values = dict(split=np.repeat(split, len(origins)), vm_id=np.repeat(vid, len(origins)),
                              origin=origins, actual=raw[vm, fi, mi], capacity=raw[vm, origins, capacity_index],
                              ewma=ewma, persistence=current, mean_history=hr.mean(1),
                              std_history=hr.std(1), range_history=np.ptp(hr, axis=1),
                              trend_history=hr[:, -1] - hr[:, 0], seed_predictions=seed_preds)
                for name, arr in values.items():
                    pieces[name].append(arr)
                if (k + 1) % 25 == 0 or k + 1 == len(indices):
                    print(f"{split}: {k+1}/{len(indices)} VMs processed", flush=True)
    arrays = {k: np.concatenate(v, axis=0) for k, v in pieces.items()}
    for key, arr in arrays.items():
        if key not in {"split", "vm_id"} and not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite replay data: {key}")
    for split in ("validation", "test"):
        print(split, int((arrays["split"] == split).sum()), "blocks;",
              len(set(arrays["vm_id"][arrays["split"] == split])), "VMs; excluded", missing[split])
        positive = (arrays["split"] == split) & (arrays["capacity"] > 0)
        print(split, int(positive.sum()), "positive-capacity blocks;", len(set(arrays["vm_id"][positive])), "positive-capacity VMs")
    if any(missing.values()):
        raise ValueError("At least one held-out VM has no eligible hourly block; audit required")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays, seeds=np.array(SEEDS),
                        manifest_sha256=np.array(sha256(MANIFEST)),
                        selection_sha256=np.array(sha256(SELECTION)))
    print(f"Saved {len(arrays['origin'])} aligned hourly blocks to {OUTPUT}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    main(p.parse_args().threads)
