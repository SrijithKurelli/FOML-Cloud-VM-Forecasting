"""Train TCN or TSMixer on the existing cross-VM Bitbrains experiment.

Examples (from the project root):
    python src/models/train_cross_vm_encoder_1139.py --model tcn
    python src/models/train_cross_vm_encoder_1139.py --model tsmixer
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from encoder_architectures_1139 import build_forecaster


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tcn", "tsmixer"], required=True)
    return parser.parse_args()


ARGS = parse_args()
MODEL_NAME = ARGS.model
ROOT = Path.cwd()
DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
LSTM_CHECKPOINT_PATH = ROOT / "checkpoints/cross_vm_lstm_1139/lstm_best.pt"
MODEL_DIR = ROOT / f"checkpoints/cross_vm_{MODEL_NAME}_1139"
METRICS_DIR = ROOT / "results/metrics"

for directory in (MODEL_DIR, METRICS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
LOOKBACK = 12
FORECAST_STEPS = 12
HORIZONS = [3, 6, 12]
TRAIN_STRIDE = 12
BATCH_SIZE = 512
MAX_EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
NUM_THREADS = 6
DEVICE = torch.device("cpu")

ARCH_CONFIGS = {
    "tcn": {
        "channels": 64,
        "kernel_size": 3,
        "dropout": 0.1,
    },
    "tsmixer": {
        "n_blocks": 4,
        "time_hidden": 32,
        "feature_hidden": 64,
        "head_hidden": 128,
        "dropout": 0.1,
    },
}

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(NUM_THREADS)

for required in (DATA_PATH, SPLIT_PATH, WINDOW_PATH, LSTM_CHECKPOINT_PATH):
    if not required.exists():
        raise FileNotFoundError(f"Required project file not found: {required}")

print("=" * 76)
print(f"CROSS-VM {MODEL_NAME.upper()} FORECASTER")
print("=" * 76)

# ---------------------------------------------------------------------------
# Load the exact existing data split, evaluation mask and LSTM-fitted scaler.
# ---------------------------------------------------------------------------

data_file = np.load(DATA_PATH, allow_pickle=True)
X = data_file["data"].astype(np.float32, copy=True)
vm_ids = data_file["vm_ids"].astype(str)
feature_names = [str(v) for v in data_file["feature_names"]]

with open(SPLIT_PATH, encoding="utf-8") as f:
    split_config = json.load(f)

window_file = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = window_file["valid_mask"]

lstm_checkpoint = torch.load(
    LSTM_CHECKPOINT_PATH, map_location="cpu", weights_only=False
)
medians = np.asarray(lstm_checkpoint["medians"], dtype=np.float32)
scales = np.asarray(lstm_checkpoint["scales"], dtype=np.float32)
del lstm_checkpoint

if X.shape != (1139, 8640, 9):
    raise ValueError(f"Unexpected data shape: {X.shape}")
if valid_mask.shape != (2, 171, 3, 2592, 2):
    raise ValueError(f"Unexpected evaluation-mask shape: {valid_mask.shape}")
if len(medians) != X.shape[2] or len(scales) != X.shape[2]:
    raise ValueError("Saved LSTM scaler does not match the feature count.")

train_indices = split_config["train_indices"]
val_indices = split_config["validation_indices"]
train_end = int(split_config["train_target_range"][1])
val_start, val_end = map(int, split_config["validation_target_range"])

target_names = ["cpu_usage_pct", "memory_usage_gb"]

# Preserve the transformation used by the completed LSTM/iTransformer runs.
# In particular, this intentionally applies log1p to all nine stored features.
np.maximum(X, 0, out=X)
np.log1p(X, out=X)
for feature_idx in range(X.shape[2]):
    X[:, :, feature_idx] = (
        X[:, :, feature_idx] - medians[feature_idx]
    ) / scales[feature_idx]

print("Dataset:", X.shape)
print("Training / validation VMs:", len(train_indices), len(val_indices))
print("Lookback / forecast steps:", LOOKBACK, FORECAST_STEPS)
print("Using the saved LSTM training-only medians and IQR scales.")
print("Feature order:", feature_names)

# ---------------------------------------------------------------------------
# Training samples: follow the existing LSTM pipeline exactly. A sample is
# retained only if its full 12x9 history and 12x2 future target are finite.
# ---------------------------------------------------------------------------

def build_training_sequences():
    input_batches = []
    target_batches = []
    origins = np.arange(
        LOOKBACK - 1,
        train_end - FORECAST_STEPS,
        TRAIN_STRIDE,
        dtype=np.int32,
    )
    history_offsets = np.arange(-LOOKBACK + 1, 1)
    future_offsets = np.arange(1, FORECAST_STEPS + 1)

    print("\nBuilding training sequences...")
    print("Candidate origins per VM:", len(origins))

    for count, vm_idx in enumerate(train_indices, 1):
        history_indices = origins[:, None] + history_offsets[None, :]
        future_indices = origins[:, None] + future_offsets[None, :]
        histories = X[vm_idx, history_indices, :]
        future_targets = X[vm_idx, future_indices, :2]
        keep = (
            np.isfinite(histories).all(axis=(1, 2))
            & np.isfinite(future_targets).all(axis=(1, 2))
        )
        if keep.any():
            input_batches.append(
                np.ascontiguousarray(histories[keep], dtype=np.float32)
            )
            target_batches.append(
                np.ascontiguousarray(future_targets[keep], dtype=np.float32)
            )
        if count % 100 == 0 or count == len(train_indices):
            print(f"Processed training VMs: {count}/{len(train_indices)}")

    if not input_batches:
        raise RuntimeError("No valid training sequences were produced.")
    train_X = np.concatenate(input_batches, axis=0)
    train_y = np.concatenate(target_batches, axis=0)
    del input_batches, target_batches
    gc.collect()
    return train_X, train_y


# Validation monitor uses the same selected target times, horizon leads,
# stride, and joint CPU+memory finite checks as the original LSTM run.
def build_validation_monitor():
    input_batches = []
    target_batches = []
    horizon_batches = []
    sample_positions = np.arange(0, val_end - val_start, 12)
    history_offsets = np.arange(-LOOKBACK + 1, 1)

    print("\nBuilding validation monitor...")
    for local_vm_idx, vm_idx in enumerate(val_indices):
        for horizon_pos, horizon in enumerate(HORIZONS):
            positions = sample_positions
            valid = (
                valid_mask[0, local_vm_idx, horizon_pos, positions, 0]
                & valid_mask[0, local_vm_idx, horizon_pos, positions, 1]
            )
            positions = positions[valid]
            if len(positions) == 0:
                continue

            target_times = val_start + positions
            origins = target_times - horizon
            history_indices = origins[:, None] + history_offsets[None, :]
            histories = X[vm_idx, history_indices, :]
            targets = X[vm_idx, target_times, :2]
            finite = (
                np.isfinite(histories).all(axis=(1, 2))
                & np.isfinite(targets).all(axis=1)
            )
            if finite.any():
                input_batches.append(
                    np.ascontiguousarray(histories[finite], dtype=np.float32)
                )
                target_batches.append(
                    np.ascontiguousarray(targets[finite], dtype=np.float32)
                )
                horizon_batches.append(
                    np.full(int(finite.sum()), horizon - 1, dtype=np.int64)
                )

    if not input_batches:
        raise RuntimeError("No valid validation-monitor sequences were produced.")
    return (
        np.concatenate(input_batches, axis=0),
        np.concatenate(target_batches, axis=0),
        np.concatenate(horizon_batches, axis=0),
    )


# ---------------------------------------------------------------------------
# Train with the same optimizer, loss, schedule and early stopping used by LSTM.
# ---------------------------------------------------------------------------

training_started = time.time()
train_X, train_y = build_training_sequences()
val_X, val_y, val_horizons = build_validation_monitor()

print("\nTraining input:", train_X.shape)
print("Training target:", train_y.shape)
print("Validation monitor:", val_X.shape)

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=False,
)

model = build_forecaster(
    MODEL_NAME,
    n_features=X.shape[2],
    lookback=LOOKBACK,
    forecast_steps=FORECAST_STEPS,
    config=ARCH_CONFIGS[MODEL_NAME],
).to(DEVICE)
parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Trainable parameters:", f"{parameter_count:,}")

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=1
)
criterion = nn.SmoothL1Loss()
val_tensor_X = torch.from_numpy(val_X)
val_tensor_y = torch.from_numpy(val_y)
val_tensor_h = torch.from_numpy(val_horizons)

best_val_loss = float("inf")
best_state = None
best_epoch = 0
no_improvement = 0

print("\n" + "=" * 76)
print(f"{MODEL_NAME.upper()} TRAINING")
print("=" * 76)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    epoch_losses = []
    epoch_started = time.time()

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch_X)
        loss = criterion(prediction, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_losses.append(float(loss.detach()))

    model.eval()
    validation_loss_sum = 0.0
    validation_count = 0
    with torch.no_grad():
        for start in range(0, len(val_tensor_X), 1024):
            end = min(start + 1024, len(val_tensor_X))
            batch_X = val_tensor_X[start:end].to(DEVICE)
            batch_y = val_tensor_y[start:end].to(DEVICE)
            batch_h = val_tensor_h[start:end].to(DEVICE)
            output = model(batch_X)
            rows = torch.arange(len(batch_X), device=DEVICE)
            selected = output[rows, batch_h, :]
            loss = nn.functional.smooth_l1_loss(
                selected, batch_y, reduction="sum"
            )
            validation_loss_sum += float(loss)
            validation_count += batch_y.numel()

    validation_loss = validation_loss_sum / validation_count
    training_loss = float(np.mean(epoch_losses))
    scheduler.step(validation_loss)
    elapsed = time.time() - epoch_started

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train={training_loss:.6f} | val={validation_loss:.6f} | "
        f"lr={optimizer.param_groups[0]['lr']:.6f} | "
        f"time={elapsed:.1f}s"
    )

    if validation_loss < best_val_loss:
        best_val_loss = validation_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        no_improvement = 0
        torch.save(
            {
                "model_name": MODEL_NAME,
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "training_seconds_at_checkpoint": time.time() - training_started,
                "trainable_parameters": parameter_count,
                "architecture_config": ARCH_CONFIGS[MODEL_NAME],
                "medians": medians,
                "scales": scales,
                "feature_names": feature_names,
                "target_names": target_names,
                "lookback": LOOKBACK,
                "forecast_steps": FORECAST_STEPS,
                "seed": SEED,
                "training_stride": TRAIN_STRIDE,
                "batch_size": BATCH_SIZE,
            },
            MODEL_DIR / f"{MODEL_NAME}_best.pt",
        )
    else:
        no_improvement += 1

    if no_improvement >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("Training failed to produce a best checkpoint.")

training_seconds = time.time() - training_started
print("\nBest epoch:", best_epoch)
print("Best validation loss:", f"{best_val_loss:.6f}")
print("Training time:", f"{training_seconds:.2f}s")
print("Checkpoint:", MODEL_DIR / f"{MODEL_NAME}_best.pt")

summary = pd.DataFrame([{
    "model": MODEL_NAME,
    "best_epoch": best_epoch,
    "best_validation_loss": best_val_loss,
    "training_seconds": training_seconds,
    "trainable_parameters": parameter_count,
    "training_examples": len(train_X),
    "validation_monitor_examples": len(val_X),
    "lookback_steps": LOOKBACK,
    "forecast_steps": FORECAST_STEPS,
    "training_stride": TRAIN_STRIDE,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
}])
summary_path = METRICS_DIR / f"cross_vm_{MODEL_NAME}_training_summary_1139_v3.csv"
summary.to_csv(summary_path, index=False)
print("Training summary:", summary_path)

# Explicitly release large arrays and loader objects.
del train_X, train_y, val_X, val_y, val_horizons
del val_tensor_X, val_tensor_y, val_tensor_h, train_loader
gc.collect()
print(f"\n{MODEL_NAME.upper()} TRAINING COMPLETED")
