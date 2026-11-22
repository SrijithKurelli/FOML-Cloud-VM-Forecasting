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

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
SELECTION_PATH = ROOT / "results/metrics/cross_vm_baseline_selection_1139_v3.json"
BASELINE_PATH = ROOT / "results/metrics/cross_vm_statistical_metrics_1139_v3.csv"
LSTM_CHECKPOINT = ROOT / "checkpoints/cross_vm_lstm_1139/lstm_best.pt"

MODEL_DIR = ROOT / "checkpoints/cross_vm_itransformer_1139"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

for p in [MODEL_DIR, METRICS_DIR, PRED_DIR]:
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
LOOKBACK = 12
FORECAST_STEPS = 12
HORIZONS = [3, 6, 12]
TRAIN_STRIDE = 12
BATCH_SIZE = 512
MAX_EPOCHS = 10
PATIENCE = 3
D_MODEL = 48
N_HEADS = 4
N_LAYERS = 2

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(6)

DEVICE = torch.device("cpu")

# --------------------------------------------------
# Load dataset and experiment configuration
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)

X = d["data"].copy()
vm_ids = d["vm_ids"].astype(str)
timestamps = d["timestamps"]
feature_names = [str(v) for v in d["feature_names"]]

with open(SPLIT_PATH) as f:
    cfg = json.load(f)

with open(SELECTION_PATH) as f:
    baseline_selection = json.load(f)

window_file = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = window_file["valid_mask"]
history_valid_mask = window_file["history_valid_mask"]

baseline_metrics = pd.read_csv(BASELINE_PATH)

train_indices = cfg["train_indices"]
val_indices = cfg["validation_indices"]
test_indices = cfg["test_indices"]

train_end = cfg["train_target_range"][1]
val_start, val_end = cfg["validation_target_range"]
test_start, test_end = cfg["test_target_range"]

target_names = ["cpu_usage_pct", "memory_usage_gb"]
target_indices = [
    feature_names.index(name) for name in target_names
]

mase_scales = {
    target_names[i]: float(window_file["mase_scales"][i])
    for i in range(2)
}

assert X.shape == (1139, 8640, 9)
assert len(train_indices) == 797
assert len(val_indices) == 171
assert len(test_indices) == 171
assert valid_mask.shape == (2, 171, 3, 2592, 2)

# Reuse exactly the training-only robust transformation used by LSTM.
lstm_checkpoint = torch.load(
    LSTM_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

medians = np.asarray(
    lstm_checkpoint["medians"], dtype=np.float32
)
scales = np.asarray(
    lstm_checkpoint["scales"], dtype=np.float32
)

# Apply the same nonnegative log1p transform and training-only scaling.
np.maximum(X, 0, out=X)
np.log1p(X, out=X)

for j in range(X.shape[2]):
    X[:, :, j] = (X[:, :, j] - medians[j]) / scales[j]

del lstm_checkpoint
gc.collect()

print("=" * 70)
print("CROSS-VM iTRANSFORMER")
print("=" * 70)
print("Dataset:", X.shape)
print("Training / validation / test VMs:", 797, 171, 171)
print("Architecture: inverted variable-token Transformer")
print("Embedding:", D_MODEL)
print("Attention heads:", N_HEADS)
print("Encoder layers:", N_LAYERS)
print("Forecast steps:", FORECAST_STEPS)

# --------------------------------------------------
# Build training sequences
# --------------------------------------------------

def build_training_sequences():
    input_batches = []
    target_batches = []
    mask_batches = []

    offsets = np.arange(-LOOKBACK + 1, 1)
    future_offsets = np.arange(1, FORECAST_STEPS + 1)

    print("\nBuilding training sequences...")

    for count, vm_idx in enumerate(train_indices, 1):

        origins = np.arange(
            LOOKBACK - 1,
            train_end - FORECAST_STEPS,
            TRAIN_STRIDE,
            dtype=np.int32,
        )

        history_indices = origins[:, None] + offsets[None, :]
        future_indices = origins[:, None] + future_offsets[None, :]

        histories = X[vm_idx, history_indices, :]
        targets = X[vm_idx, future_indices, :2]

        input_valid = np.isfinite(histories).all(axis=(1, 2))
        target_valid = np.isfinite(targets)

        valid = input_valid & target_valid.any(axis=(1, 2))

        if valid.any():
            h = np.ascontiguousarray(
                histories[valid], dtype=np.float32
            )
            y = targets[valid].copy()
            mask = np.isfinite(y)

            # Masked target positions contribute zero loss.
            y[~mask] = 0.0

            input_batches.append(h)
            target_batches.append(
                np.ascontiguousarray(y, dtype=np.float32)
            )
            mask_batches.append(
                np.ascontiguousarray(mask, dtype=bool)
            )

        if count % 100 == 0 or count == len(train_indices):
            print(
                f"Processed {count}/{len(train_indices)} training VMs"
            )

    train_X = np.concatenate(input_batches, axis=0)
    train_y = np.concatenate(target_batches, axis=0)
    train_mask = np.concatenate(mask_batches, axis=0)

    del input_batches, target_batches, mask_batches
    gc.collect()

    return train_X, train_y, train_mask


# --------------------------------------------------
# Build validation monitor
# Each sample monitors its corresponding 15/30/60-min lead.
# --------------------------------------------------

def build_validation_monitor():
    input_batches = []
    target_batches = []
    mask_batches = []
    horizon_batches = []

    history_offsets = np.arange(-LOOKBACK + 1, 1)
    candidate_positions = np.arange(0, val_end - val_start, 12)

    print("\nBuilding validation monitor...")

    for local_vm_idx, vm_idx in enumerate(val_indices):

        for hpos, horizon in enumerate(HORIZONS):

            positions = candidate_positions

            history_valid = history_valid_mask[
                0, local_vm_idx, hpos, positions
            ]

            valid_targets = valid_mask[
                0, local_vm_idx, hpos, positions, :
            ]

            positions = positions[
                history_valid & valid_targets.any(axis=1)
            ]

            if len(positions) == 0:
                continue

            target_times = val_start + positions
            origins = target_times - horizon
            history_indices = (
                origins[:, None] + history_offsets[None, :]
            )

            histories = X[vm_idx, history_indices, :]
            targets = X[vm_idx, target_times, :2]

            mask = np.isfinite(targets)

            finite_input = np.isfinite(histories).all(axis=(1, 2))
            keep = finite_input & mask.any(axis=1)

            if not keep.any():
                continue

            histories = histories[keep]
            targets = targets[keep]
            mask = mask[keep]

            targets = targets.copy()
            targets[~mask] = 0.0

            input_batches.append(
                np.ascontiguousarray(histories, dtype=np.float32)
            )
            target_batches.append(
                np.ascontiguousarray(targets, dtype=np.float32)
            )
            mask_batches.append(
                np.ascontiguousarray(mask, dtype=bool)
            )
            horizon_batches.append(
                np.full(
                    len(targets),
                    horizon - 1,
                    dtype=np.int64,
                )
            )

    return (
        np.concatenate(input_batches, axis=0),
        np.concatenate(target_batches, axis=0),
        np.concatenate(mask_batches, axis=0),
        np.concatenate(horizon_batches, axis=0),
    )


# --------------------------------------------------
# iTransformer architecture
# --------------------------------------------------

class InvertedTransformer(nn.Module):
    def __init__(self, n_features):
        super().__init__()

        self.input_projection = nn.Linear(
            LOOKBACK, D_MODEL
        )

        # Learnable embeddings identify individual resource variables.
        self.variable_embedding = nn.Parameter(
            torch.randn(1, n_features, D_MODEL) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=N_LAYERS,
            norm=nn.LayerNorm(D_MODEL),
        )

        self.output_projection = nn.Linear(
            D_MODEL, FORECAST_STEPS
        )

    def forward(self, x):
        # x: [batch, time, variables]
        # Convert variables into tokens:
        # [batch, variables, time]
        x = x.transpose(1, 2)

        # Each variable's entire historical series becomes a token.
        tokens = self.input_projection(x)

        tokens = tokens + self.variable_embedding

        # Attention is performed across resource variables.
        encoded = self.encoder(tokens)

        # Forecast each variable independently from its contextual token.
        output = self.output_projection(encoded)

        # [batch, variables, horizon]
        # -> [batch, horizon, variables]
        return output.transpose(1, 2)


# --------------------------------------------------
# Training
# --------------------------------------------------

overall_start = time.time()

train_X, train_y, train_mask = build_training_sequences()
val_X, val_y, val_mask, val_horizons = build_validation_monitor()

print("\nTraining input:", train_X.shape)
print("Training target:", train_y.shape)
print("Training valid target entries:", int(train_mask.sum()))
print("Validation monitor:", val_X.shape)

train_dataset = TensorDataset(
    torch.from_numpy(train_X),
    torch.from_numpy(train_y),
    torch.from_numpy(train_mask),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=False,
)

model = InvertedTransformer(X.shape[2]).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1,
)

def masked_huber(prediction, target, mask):
    element_loss = nn.functional.smooth_l1_loss(
        prediction, target, reduction="none"
    )

    mask_float = mask.to(element_loss.dtype)
    denominator = mask_float.sum().clamp_min(1.0)

    return (element_loss * mask_float).sum() / denominator


val_tensor_X = torch.from_numpy(val_X)
val_tensor_y = torch.from_numpy(val_y)
val_tensor_mask = torch.from_numpy(val_mask)
val_tensor_horizons = torch.from_numpy(val_horizons)

best_val_loss = float("inf")
best_epoch = 0
best_state = None
epochs_without_improvement = 0

print("\n" + "=" * 70)
print("iTRANSFORMER TRAINING")
print("=" * 70)

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()
    train_losses = []
    epoch_start = time.time()

    for batch_X, batch_y, batch_mask in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)
        batch_mask = batch_mask.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        prediction = model(batch_X)

        # Optimise only CPU and memory targets.
        loss = masked_huber(
            prediction[:, :, :2],
            batch_y,
            batch_mask,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )
        optimizer.step()

        train_losses.append(float(loss.detach()))

    # Validation monitor: evaluate the requested forecast lead.
    model.eval()

    total_loss = 0.0
    total_entries = 0

    with torch.no_grad():
        for start in range(0, len(val_tensor_X), 1024):
            end = min(start + 1024, len(val_tensor_X))

            batch_X = val_tensor_X[start:end].to(DEVICE)
            batch_y = val_tensor_y[start:end].to(DEVICE)
            batch_mask = val_tensor_mask[start:end].to(DEVICE)
            batch_h = val_tensor_horizons[start:end].to(DEVICE)

            output = model(batch_X)

            rows = torch.arange(
                len(batch_X), device=DEVICE
            )

            selected = output[rows, batch_h, :2]

            element_loss = nn.functional.smooth_l1_loss(
                selected,
                batch_y,
                reduction="none",
            )

            weights = batch_mask.float()

            total_loss += float((element_loss * weights).sum())
            total_entries += int(weights.sum())

    val_loss = total_loss / max(total_entries, 1)
    train_loss = float(np.mean(train_losses))

    scheduler.step(val_loss)

    elapsed = time.time() - epoch_start

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train={train_loss:.6f} | "
        f"validation={val_loss:.6f} | "
        f"lr={optimizer.param_groups[0]['lr']:.6f} | "
        f"time={elapsed:.1f}s"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "d_model": D_MODEL,
                "n_heads": N_HEADS,
                "n_layers": N_LAYERS,
                "medians": medians,
                "scales": scales,
                "feature_names": feature_names,
                "target_names": target_names,
                "lookback": LOOKBACK,
                "forecast_steps": FORECAST_STEPS,
            },
            MODEL_DIR / "itransformer_best.pt",
        )
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping.")
        break

model.load_state_dict(best_state)
model.eval()

training_seconds = time.time() - overall_start

print("\nBest epoch:", best_epoch)
print("Best validation loss:", best_val_loss)
print("Training time:", round(training_seconds, 2), "seconds")

# Release training memory.
del train_X, train_y, train_mask
del train_dataset, train_loader
del val_X, val_y, val_mask, val_horizons
del val_tensor_X, val_tensor_y, val_tensor_mask, val_tensor_horizons
gc.collect()

# --------------------------------------------------
# Evaluation utilities
# --------------------------------------------------

def inverse_target(values, target_position):
    transformed = (
        values * scales[target_position]
        + medians[target_position]
    )
    return np.expm1(np.maximum(transformed, 0.0))


def calculate_metrics(actual, predicted, target):
    errors = predicted - actual

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_total = float(np.sum((actual - actual.mean()) ** 2))
    ss_residual = float(np.sum(errors ** 2))

    r2 = (
        float(1.0 - ss_residual / ss_total)
        if ss_total > 0 else np.nan
    )

    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mae / mase_scales[target],
        "R2": r2,
    }


def predict_batches(histories, forecast_step):
    predictions = []

    with torch.no_grad():
        for start in range(0, len(histories), 1024):
            batch = torch.from_numpy(
                np.ascontiguousarray(
                    histories[start:start + 1024],
                    dtype=np.float32,
                )
            ).to(DEVICE)

            output = model(batch)

            predictions.append(
                output[:, forecast_step - 1, :2].cpu().numpy()
            )

    return np.concatenate(predictions, axis=0)


metric_rows = []
per_vm_rows = []
prediction_archive = {}

# --------------------------------------------------
# Validation and final test
# --------------------------------------------------

split_configs = [
    ("validation", 0, val_indices, val_start, val_end),
    ("test", 1, test_indices, test_start, test_end),
]

for split_name, split_position, indices, start, end in split_configs:

    print(f"\n{'=' * 20} {split_name.upper()} {'=' * 20}")

    for hpos, horizon in enumerate(HORIZONS):
        horizon_minutes = horizon * 5

        for local_vm_idx, vm_idx in enumerate(indices):

            # Union of target-valid positions: run inference once per VM.
            positions = np.flatnonzero(
                valid_mask[
                    split_position,
                    local_vm_idx,
                    hpos,
                ].any(axis=1)
            )

            if len(positions) == 0:
                continue

            target_times = start + positions
            origins = target_times - horizon

            offsets = np.arange(-LOOKBACK + 1, 1)
            history_indices = origins[:, None] + offsets[None, :]

            histories = X[vm_idx, history_indices, :]

            if not np.isfinite(histories).all():
                raise RuntimeError("Non-finite evaluation history.")

            predicted_scaled = predict_batches(histories, horizon)

            predicted_raw = np.column_stack([
                inverse_target(predicted_scaled[:, j], j)
                for j in range(2)
            ])

            actual_scaled = X[vm_idx, target_times, :2]

            actual_raw = np.column_stack([
                inverse_target(actual_scaled[:, j], j)
                for j in range(2)
            ])

            # Reconstruct raw target history for statistical baselines.
            history_log = (
                histories[:, :, :2] * scales[:2][None, None, :]
                + medians[:2][None, None, :]
            )

            history_raw = np.expm1(
                np.maximum(history_log, 0.0)
            )

            persistence = history_raw[:, -1, :]

            moving_average = history_raw.mean(axis=1)

            ewma = history_raw[:, 0, :].copy()

            for step in range(1, LOOKBACK):
                ewma = (
                    0.3 * history_raw[:, step, :]
                    + 0.7 * ewma
                )

            baseline_predictions = {
                "persistence": persistence,
                "moving_average": moving_average,
                "ewma": ewma,
            }

            for target_position, target in enumerate(target_names):

                valid = valid_mask[
                    split_position,
                    local_vm_idx,
                    hpos,
                    positions,
                    target_position,
                ]

                if not valid.any():
                    continue

                actual = actual_raw[valid, target_position]
                predicted = predicted_raw[valid, target_position]

                selected_baseline = baseline_selection[
                    f"{target}_{horizon_minutes}m"
                ]["selected_baseline"]

                baseline = baseline_predictions[
                    selected_baseline
                ][valid, target_position]

                result = calculate_metrics(
                    actual, predicted, target
                )

                baseline_result = calculate_metrics(
                    actual, baseline, target
                )

                improvement = (
                    100.0 *
                    (baseline_result["MAE"] - result["MAE"])
                    / baseline_result["MAE"]
                    if baseline_result["MAE"] > 1e-12
                    else np.nan
                )

                macro_arrays = {
                    "actual": actual,
                    "predicted": predicted,
                    "baseline": baseline,
                }

                per_vm_rows.append({
                    "split": split_name,
                    "target": target,
                    "horizon_minutes": horizon_minutes,
                    "vm_id": str(vm_ids[vm_idx]),
                    "samples": len(actual),
                    "itransformer_MAE": result["MAE"],
                    "itransformer_RMSE": result["RMSE"],
                    "baseline_MAE": baseline_result["MAE"],
                    "MAE_improvement_pct": improvement,
                })

                # Store predictions for aggregate macro-VM calculation.
                key = (split_name, target, horizon_minutes)

                if key not in prediction_archive:
                    prediction_archive[key] = {
                        "actual": [],
                        "predicted": [],
                        "baseline": [],
                        "vm_ids": [],
                    }

                record = prediction_archive[key]
                record["actual"].append(actual)
                record["predicted"].append(predicted)
                record["baseline"].append(baseline)
                record["vm_ids"].append(
                    np.full(
                        len(actual),
                        str(vm_ids[vm_idx]),
                        dtype=object,
                    )
                )

    # Aggregate results after processing every VM in this split.
    for target in target_names:
        for horizon_minutes in [15, 30, 60]:

            record = prediction_archive.get(
                (split_name, target, horizon_minutes)
            )

            if record is None:
                continue

            actual = np.concatenate(record["actual"])
            predicted = np.concatenate(record["predicted"])
            baseline = np.concatenate(record["baseline"])
            vm_labels = np.concatenate(record["vm_ids"])

            result = calculate_metrics(
                actual, predicted, target
            )

            baseline_result = calculate_metrics(
                actual, baseline, target
            )

            improvement = (
                100.0 *
                (baseline_result["MAE"] - result["MAE"])
                / baseline_result["MAE"]
            )

            macro_mae = np.mean([
                np.mean(np.abs(
                    predicted[vm_labels == vm] -
                    actual[vm_labels == vm]
                ))
                for vm in np.unique(vm_labels)
            ])

            baseline_macro_mae = np.mean([
                np.mean(np.abs(
                    baseline[vm_labels == vm] -
                    actual[vm_labels == vm]
                ))
                for vm in np.unique(vm_labels)
            ])

            macro_improvement = (
                100.0 *
                (baseline_macro_mae - macro_mae)
                / baseline_macro_mae
            )

            expected = baseline_metrics[
                (baseline_metrics["split"] == split_name)
                & (baseline_metrics["target"] == target)
                & (baseline_metrics["horizon_minutes"] == horizon_minutes)
            ]["samples"].iloc[0]

            assert len(actual) == int(expected), (
                f"Sample mismatch: {split_name}, {target}, "
                f"{horizon_minutes}m"
            )

            metric_rows.append({
                "split": split_name,
                "target": target,
                "horizon_minutes": horizon_minutes,
                "model": "itransformer",
                **result,
                "macro_VM_MAE": float(macro_mae),
                "selected_baseline": baseline_selection[
                    f"{target}_{horizon_minutes}m"
                ]["selected_baseline"],
                "baseline_MAE": baseline_result["MAE"],
                "baseline_RMSE": baseline_result["RMSE"],
                "baseline_macro_VM_MAE": float(baseline_macro_mae),
                "MAE_improvement_pct": improvement,
                "macro_VM_MAE_improvement_pct": float(macro_improvement),
                "best_epoch": best_epoch,
                "training_seconds": training_seconds,
            })

            print(
                f"{target} | {horizon_minutes}m | "
                f"MAE={result['MAE']:.5f} | "
                f"baseline={baseline_result['MAE']:.5f} | "
                f"improvement={improvement:.2f}% | "
                f"macro improvement={macro_improvement:.2f}% | "
                f"R2={result['R2']:.5f}"
            )

# --------------------------------------------------
# Save results
# --------------------------------------------------

metrics_df = pd.DataFrame(metric_rows)
per_vm_df = pd.DataFrame(per_vm_rows)

metrics_path = METRICS_DIR / "cross_vm_itransformer_metrics_1139_v3.csv"
per_vm_path = METRICS_DIR / "cross_vm_itransformer_per_vm_metrics_1139_v3.csv"
pred_path = PRED_DIR / "cross_vm_itransformer_predictions_1139_v3.npz"

metrics_df.to_csv(metrics_path, index=False)
per_vm_df.to_csv(per_vm_path, index=False)

archive = {}

for (split, target, horizon), record in prediction_archive.items():
    prefix = f"{split}_{target}_{horizon}m"

    archive[f"{prefix}_actual"] = np.concatenate(record["actual"])
    archive[f"{prefix}_predicted"] = np.concatenate(record["predicted"])
    archive[f"{prefix}_baseline"] = np.concatenate(record["baseline"])
    archive[f"{prefix}_vm_ids"] = np.concatenate(record["vm_ids"])

np.savez_compressed(pred_path, **archive)

print("\n" + "=" * 70)
print("EXPANDED iTRANSFORMER RESULTS")
print("=" * 70)

print(metrics_df[
    [
        "target", "horizon_minutes", "split",
        "samples", "MAE", "RMSE", "macro_VM_MAE",
        "MASE_train_scale", "R2",
        "selected_baseline", "baseline_MAE",
        "MAE_improvement_pct",
        "macro_VM_MAE_improvement_pct",
    ]
].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

print("\nBest epoch:", best_epoch)
print("Best validation loss:", best_val_loss)
print("Training time:", round(training_seconds, 2), "seconds")
print("Metrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
print("Predictions:", pred_path)
print("\nAll sample-count checks passed.")
print("EXPANDED iTRANSFORMER COMPLETED")
