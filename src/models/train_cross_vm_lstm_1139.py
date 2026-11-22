import gc
import copy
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

MODEL_DIR = ROOT / "checkpoints/cross_vm_lstm_1139"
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
HIDDEN_SIZE = 64

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(6)

DEVICE = torch.device("cpu")

# --------------------------------------------------
# Load data and configuration
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"]
vm_ids = d["vm_ids"].astype(str)
timestamps = d["timestamps"]
feature_names = [str(v) for v in d["feature_names"]]

with open(SPLIT_PATH) as f:
    cfg = json.load(f)

with open(SELECTION_PATH) as f:
    baseline_selection = json.load(f)

window_data = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = window_data["valid_mask"]

train_indices = cfg["train_indices"]
val_indices = cfg["validation_indices"]
test_indices = cfg["test_indices"]

train_end = cfg["train_target_range"][1]
val_start, val_end = cfg["validation_target_range"]
test_start, test_end = cfg["test_target_range"]

target_names = ["cpu_usage_pct", "memory_usage_gb"]
target_indices = [feature_names.index(v) for v in target_names]

assert X.shape == (1139, 8640, 9)
assert valid_mask.shape == (2, 171, 3, 2592, 2)
assert len(train_indices) == 797
assert len(val_indices) == 171
assert len(test_indices) == 171

# --------------------------------------------------
# Log transformation and training-only robust scaling
# --------------------------------------------------

print("=" * 70)
print("CROSS-VM LSTM")
print("=" * 70)
print("Applying log1p transformation...")

np.maximum(X, 0, out=X)
np.log1p(X, out=X)

medians = np.zeros(X.shape[2], dtype=np.float32)
scales = np.ones(X.shape[2], dtype=np.float32)

print("Fitting robust scaling on training VMs only...")

for j in range(X.shape[2]):
    values = X[train_indices, :train_end, j].reshape(-1)
    values = values[np.isfinite(values)]

    q25, median, q75 = np.quantile(values, [0.25, 0.50, 0.75])
    scale = q75 - q25

    if scale < 1e-6:
        scale = float(np.std(values))
    if scale < 1e-6:
        scale = 1.0

    medians[j] = median
    scales[j] = scale

    X[:, :, j] = (X[:, :, j] - median) / scale

print("Feature medians:", medians)
print("Feature scales:", scales)

# --------------------------------------------------
# Build training sequences
# --------------------------------------------------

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
    print("Origins per VM:", len(origins))

    for count, vm_idx in enumerate(train_indices, 1):
        history_indices = origins[:, None] + history_offsets[None, :]
        future_indices = origins[:, None] + future_offsets[None, :]

        histories = X[vm_idx, history_indices, :]
        future_targets = X[vm_idx, future_indices, :2]

        valid = (
            np.isfinite(histories).all(axis=(1, 2))
            & np.isfinite(future_targets).all(axis=(1, 2))
        )

        if valid.any():
            input_batches.append(
                np.ascontiguousarray(histories[valid], dtype=np.float32)
            )
            target_batches.append(
                np.ascontiguousarray(future_targets[valid], dtype=np.float32)
            )

        if count % 100 == 0 or count == len(train_indices):
            print(f"Processed training VMs: {count}/{len(train_indices)}")

    train_X = np.concatenate(input_batches, axis=0)
    train_y = np.concatenate(target_batches, axis=0)

    del input_batches, target_batches
    gc.collect()

    return train_X, train_y


# --------------------------------------------------
# Construct a small validation monitor set
# --------------------------------------------------

def build_validation_monitor():
    input_batches = []
    target_batches = []
    horizon_batches = []

    sample_positions = np.arange(0, val_end - val_start, 12)
    history_offsets = np.arange(-LOOKBACK + 1, 1)

    print("\nBuilding validation monitor sequences...")

    for local_vm_idx, vm_idx in enumerate(val_indices):
        for hpos, horizon in enumerate(HORIZONS):
            positions = sample_positions

            valid = (
                valid_mask[
                    0, local_vm_idx, hpos, positions, 0
                ]
                & valid_mask[
                    0, local_vm_idx, hpos, positions, 1
                ]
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

            histories = histories[finite]
            targets = targets[finite]

            if len(histories) == 0:
                continue

            input_batches.append(
                np.ascontiguousarray(histories, dtype=np.float32)
            )
            target_batches.append(
                np.ascontiguousarray(targets, dtype=np.float32)
            )
            horizon_batches.append(
                np.full(len(targets), horizon - 1, dtype=np.int64)
            )

    return (
        np.concatenate(input_batches, axis=0),
        np.concatenate(target_batches, axis=0),
        np.concatenate(horizon_batches, axis=0),
    )


# --------------------------------------------------
# Model
# --------------------------------------------------

class LSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=X.shape[2],
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )

        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, FORECAST_STEPS * 2),
        )

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        context = hidden[-1]
        output = self.head(context)

        return output.reshape(-1, FORECAST_STEPS, 2)


# --------------------------------------------------
# Training and early stopping
# --------------------------------------------------

overall_start = time.time()

train_X, train_y = build_training_sequences()
val_X, val_y, val_horizons = build_validation_monitor()

print("\nTraining data:", train_X.shape)
print("Training targets:", train_y.shape)
print("Validation monitor:", val_X.shape)

train_dataset = TensorDataset(
    torch.from_numpy(train_X),
    torch.from_numpy(train_y),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=False,
)

model = LSTMForecaster().to(DEVICE)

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

criterion = nn.SmoothL1Loss()

val_tensor_X = torch.from_numpy(val_X)
val_tensor_y = torch.from_numpy(val_y)
val_tensor_h = torch.from_numpy(val_horizons)

best_val_loss = float("inf")
best_state = None
best_epoch = 0
epochs_without_improvement = 0

print("\n" + "=" * 70)
print("LSTM TRAINING")
print("=" * 70)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    epoch_losses = []

    epoch_start = time.time()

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

            batch_range = torch.arange(len(batch_X))
            selected = output[batch_range, batch_h, :]

            loss = nn.functional.smooth_l1_loss(
                selected,
                batch_y,
                reduction="sum",
            )

            validation_loss_sum += float(loss)
            validation_count += batch_y.numel()

    val_loss = validation_loss_sum / validation_count
    train_loss = float(np.mean(epoch_losses))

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
                "medians": medians,
                "scales": scales,
                "hidden_size": HIDDEN_SIZE,
                "lookback": LOOKBACK,
                "forecast_steps": FORECAST_STEPS,
                "feature_names": feature_names,
                "target_names": target_names,
            },
            MODEL_DIR / "lstm_best.pt",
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
print("Total training time:", round(training_seconds, 2), "seconds")

# Free training and monitoring arrays before full evaluation.
del train_X, train_y, train_dataset, train_loader
del val_X, val_y, val_horizons
del val_tensor_X, val_tensor_y, val_tensor_h
gc.collect()

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def calculate_metrics(actual, prediction, target):
    errors = prediction - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_total = float(np.sum((actual - actual.mean()) ** 2))
    ss_res = float(np.sum(errors ** 2))

    r2 = (
        float(1.0 - ss_res / ss_total)
        if ss_total > 0 else np.nan
    )

    scale = float(
        np.mean(
            np.abs(
                np.diff(
                    np.expm1(
                        X[train_indices, :train_end,
                          target_indices[target]] *
                        scales[target_indices[target]]
                        + medians[target_indices[target]]
                    ),
                    axis=1,
                )
            )
        )
    )

    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MASE_train_scale": mae / scale,
        "R2": r2,
    }


# Use raw-unit MASE scales from the saved baseline experiment.
raw_mase_scales = {
    "cpu_usage_pct": float(window_data["mase_scales"][0]),
    "memory_usage_gb": float(window_data["mase_scales"][1]),
}


def metrics_with_scale(actual, predicted, target):
    result = calculate_metrics(actual, predicted, target)
    result["MASE_train_scale"] = (
        result["MAE"] / raw_mase_scales[target]
    )
    return result


prediction_archive = {}
metric_rows = []
per_vm_rows = []

def inverse_target(values, target_position):
    transformed = (
        values * scales[target_position]
        + medians[target_position]
    )
    return np.expm1(np.maximum(transformed, 0.0))


def predict_batches(histories, horizon_position):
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
            selected = output[:, horizon_position, :]

            predictions.append(selected.cpu().numpy())

    return np.concatenate(predictions, axis=0)


def evaluate_split(split_name, split_position, indices, start, end):
    split_collect = {}

    for target in target_names:
        for horizon in HORIZONS:
            key = (target, horizon * 5)
            split_collect[key] = {
                "actual": [],
                "predicted": [],
                "baseline": [],
                "vm_index": [],
                "target_time": [],
            }

    print(f"\nEvaluating {split_name.upper()}...")

    for horizon_position, horizon in enumerate(HORIZONS):
        print(f"  Horizon {horizon * 5} minutes")

        for local_vm_idx, vm_idx in enumerate(indices):
            target_mask = valid_mask[
                split_position, local_vm_idx, horizon_position
            ]

            positions = np.flatnonzero(target_mask.any(axis=1))

            if len(positions) == 0:
                continue

            target_times = start + positions
            origins = target_times - horizon

            history_offsets = np.arange(-LOOKBACK + 1, 1)
            history_indices = (
                origins[:, None] + history_offsets[None, :]
            )

            histories = X[vm_idx, history_indices, :]

            if not np.isfinite(histories).all():
                raise RuntimeError(
                    f"Non-finite input history for VM {vm_ids[vm_idx]}"
                )

            pred_scaled = predict_batches(
                histories, horizon_position
            )

            pred_raw = np.column_stack([
                inverse_target(pred_scaled[:, j], j)
                for j in range(2)
            ])

            history_log = (
                histories[:, :, :2]
                * scales[:2][None, None, :]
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

            baseline_dict = {
                "persistence": persistence,
                "moving_average": moving_average,
                "ewma": ewma,
            }

            actual_scaled = X[vm_idx, target_times, :2]

            actual_raw = np.column_stack([
                inverse_target(actual_scaled[:, j], j)
                for j in range(2)
            ])

            for target_position, target in enumerate(target_names):
                valid = target_mask[positions, target_position]

                if not valid.any():
                    continue

                actual = actual_raw[valid, target_position]
                predicted = pred_raw[valid, target_position]

                selected_baseline = baseline_selection[
                    f"{target}_{horizon * 5}m"
                ]["selected_baseline"]

                baseline_prediction = baseline_dict[
                    selected_baseline
                ][valid, target_position]

                record = split_collect[(target, horizon * 5)]

                record["actual"].append(actual)
                record["predicted"].append(predicted)
                record["baseline"].append(baseline_prediction)

                record["vm_index"].append(
                    np.full(len(actual), vm_idx, dtype=np.int32)
                )
                record["target_time"].append(
                    target_times[valid].astype(np.int32)
                )

                vm_result = metrics_with_scale(
                    actual, predicted, target
                )
                baseline_result = metrics_with_scale(
                    actual, baseline_prediction, target
                )

                per_vm_rows.append({
                    "split": split_name,
                    "target": target,
                    "horizon_minutes": horizon * 5,
                    "vm_id": str(vm_ids[vm_idx]),
                    "samples": len(actual),
                    "lstm_MAE": vm_result["MAE"],
                    "lstm_RMSE": vm_result["RMSE"],
                    "baseline_MAE": baseline_result["MAE"],
                    "MAE_improvement_pct": (
                        100.0 *
                        (baseline_result["MAE"] - vm_result["MAE"])
                        / baseline_result["MAE"]
                        if baseline_result["MAE"] > 1e-12
                        else np.nan
                    ),
                })

    for (target, horizon_minutes), record in split_collect.items():
        actual = np.concatenate(record["actual"])
        predicted = np.concatenate(record["predicted"])
        baseline = np.concatenate(record["baseline"])
        vm_index = np.concatenate(record["vm_index"])
        target_time = np.concatenate(record["target_time"])

        result = metrics_with_scale(actual, predicted, target)
        baseline_result = metrics_with_scale(actual, baseline, target)

        improvement = (
            100.0 *
            (baseline_result["MAE"] - result["MAE"])
            / baseline_result["MAE"]
        )

        vm_maes = []
        baseline_vm_maes = []

        for vm_idx in np.unique(vm_index):
            mask = vm_index == vm_idx

            vm_maes.append(
                np.mean(np.abs(predicted[mask] - actual[mask]))
            )
            baseline_vm_maes.append(
                np.mean(np.abs(baseline[mask] - actual[mask]))
            )

        macro_vm_mae = float(np.mean(vm_maes))
        macro_baseline_mae = float(np.mean(baseline_vm_maes))

        metric_rows.append({
            "split": split_name,
            "target": target,
            "horizon_minutes": horizon_minutes,
            "model": "lstm",
            **result,
            "macro_VM_MAE": macro_vm_mae,
            "selected_baseline": baseline_selection[
                f"{target}_{horizon_minutes}m"
            ]["selected_baseline"],
            "baseline_MAE": baseline_result["MAE"],
            "baseline_RMSE": baseline_result["RMSE"],
            "baseline_macro_VM_MAE": macro_baseline_mae,
            "MAE_improvement_pct": improvement,
            "macro_VM_MAE_improvement_pct": (
                100.0 *
                (macro_baseline_mae - macro_vm_mae)
                / macro_baseline_mae
            ),
            "best_epoch": best_epoch,
            "training_seconds": training_seconds,
        })

        prefix = f"{split_name}_{target}_{horizon_minutes}m"

        prediction_archive[f"{prefix}_actual"] = actual
        prediction_archive[f"{prefix}_predicted"] = predicted
        prediction_archive[f"{prefix}_baseline"] = baseline
        prediction_archive[f"{prefix}_vm_index"] = vm_index
        prediction_archive[f"{prefix}_target_time"] = target_time

        print(
            f"{target} | {horizon_minutes}m | "
            f"MAE={result['MAE']:.5f} | "
            f"baseline={baseline_result['MAE']:.5f} | "
            f"improvement={improvement:.2f}% | "
            f"macro improvement="
            f"{100*(macro_baseline_mae-macro_vm_mae)/macro_baseline_mae:.2f}%"
        )


evaluate_split(
    "validation", 0, val_indices, val_start, val_end
)

evaluate_split(
    "test", 1, test_indices, test_start, test_end
)

# --------------------------------------------------
# Save model, metrics and predictions
# --------------------------------------------------

metrics_df = pd.DataFrame(metric_rows)
per_vm_df = pd.DataFrame(per_vm_rows)

metrics_path = METRICS_DIR / "cross_vm_lstm_metrics_1139_v3.csv"
per_vm_path = METRICS_DIR / "cross_vm_lstm_per_vm_metrics_1139_v3.csv"
prediction_path = PRED_DIR / "cross_vm_lstm_predictions_1139_v3.npz"

metrics_df.to_csv(metrics_path, index=False)
per_vm_df.to_csv(per_vm_path, index=False)

np.savez_compressed(
    prediction_path,
    **prediction_archive,
)

print("\n" + "=" * 70)
print("EXPANDED CROSS-VM LSTM RESULTS")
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
print("Training time:", round(training_seconds, 2), "seconds")
print("Metrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
print("Predictions:", prediction_path)
print("\nEXPANDED CROSS-VM LSTM COMPLETED")
