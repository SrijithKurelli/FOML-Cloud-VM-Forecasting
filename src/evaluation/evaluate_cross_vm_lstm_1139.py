import json
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
WINDOW_PATH = ROOT / "results/predictions/cross_vm_eval_windows_1139_v3.npz"
SELECTION_PATH = ROOT / "results/metrics/cross_vm_baseline_selection_1139_v3.json"
BASELINE_PATH = ROOT / "results/metrics/cross_vm_statistical_metrics_1139_v3.csv"

CHECKPOINT_PATH = ROOT / "checkpoints/cross_vm_lstm_1139/lstm_best.pt"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

LOOKBACK = 12
HORIZONS = [3, 6, 12]
HIDDEN_SIZE = 64
DEVICE = torch.device("cpu")

torch.set_num_threads(6)

# --------------------------------------------------
# Load configuration and checkpoint
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"].copy()
vm_ids = d["vm_ids"].astype(str)
feature_names = [str(v) for v in d["feature_names"]]

with open(SPLIT_PATH) as f:
    cfg = json.load(f)

with open(SELECTION_PATH) as f:
    baseline_selection = json.load(f)

window_file = np.load(WINDOW_PATH, allow_pickle=True)
valid_mask = window_file["valid_mask"]

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False,
)

medians = np.asarray(checkpoint["medians"], dtype=np.float32)
scales = np.asarray(checkpoint["scales"], dtype=np.float32)

best_epoch = int(checkpoint["best_epoch"])
best_val_loss = float(checkpoint["best_validation_loss"])

train_indices = cfg["train_indices"]
val_indices = cfg["validation_indices"]
test_indices = cfg["test_indices"]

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

# --------------------------------------------------
# Apply exactly the same transformation as training
# --------------------------------------------------

np.maximum(X, 0, out=X)
np.log1p(X, out=X)

for j in range(X.shape[2]):
    X[:, :, j] = (X[:, :, j] - medians[j]) / scales[j]


def inverse_target(values, target_position):
    transformed = (
        values * scales[target_position]
        + medians[target_position]
    )
    return np.expm1(np.maximum(transformed, 0.0))


# --------------------------------------------------
# Recreate exact model architecture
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
            nn.Linear(128, 24),
        )

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        output = self.head(hidden[-1])
        return output.reshape(-1, 12, 2)


model = LSTMForecaster().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(actual, predicted, target):
    errors = predicted - actual

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted))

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

            # IMPORTANT:
            # 15 minutes = output index 2
            # 30 minutes = output index 5
            # 60 minutes = output index 11
            predictions.append(
                output[:, forecast_step - 1, :].cpu().numpy()
            )

    return np.concatenate(predictions, axis=0)


# --------------------------------------------------
# Exact-window validation and test evaluation
# --------------------------------------------------

baseline_metrics = pd.read_csv(BASELINE_PATH)

metric_rows = []
per_vm_rows = []
prediction_archive = {}

split_configs = [
    ("validation", 0, val_indices, val_start, val_end),
    ("test", 1, test_indices, test_start, test_end),
]

print("=" * 70)
print("CROSS-VM LSTM CHECKPOINT EVALUATION")
print("=" * 70)
print("Checkpoint epoch:", best_epoch)
print("Best validation loss:", best_val_loss)
print("Training VMs:", len(train_indices))
print("Validation VMs:", len(val_indices))
print("Test VMs:", len(test_indices))

for split_name, split_position, indices, start, end in split_configs:

    print(f"\n{'=' * 20} {split_name.upper()} {'=' * 20}")

    for hpos, horizon in enumerate(HORIZONS):
        horizon_minutes = horizon * 5

        # Each target has exactly the saved valid-window mask.
        for target_position, target in enumerate(target_names):

            selected_baseline = baseline_selection[
                f"{target}_{horizon_minutes}m"
            ]["selected_baseline"]

            all_actual = []
            all_predicted = []
            all_baseline = []
            all_vm_ids = []

            for local_vm_idx, vm_idx in enumerate(indices):

                positions = np.flatnonzero(
                    valid_mask[
                        split_position,
                        local_vm_idx,
                        hpos,
                        :,
                        target_position,
                    ]
                )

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
                    raise RuntimeError("Invalid input history detected.")

                # Correct forecast output step: horizon - 1.
                predicted_scaled = predict_batches(histories, horizon)

                predicted = inverse_target(
                    predicted_scaled[:, target_position],
                    target_position,
                )

                actual_scaled = X[
                    vm_idx,
                    target_times,
                    target_indices[target_position],
                ]

                actual = inverse_target(
                    actual_scaled,
                    target_position,
                )

                # Reconstruct raw target histories for statistical baselines.
                history_log = (
                    histories[:, :, :2] * scales[:2][None, None, :]
                    + medians[:2][None, None, :]
                )

                history_raw = np.expm1(
                    np.maximum(history_log, 0.0)
                )

                if selected_baseline == "persistence":
                    baseline = history_raw[
                        :, -1, target_position
                    ]

                elif selected_baseline == "moving_average":
                    baseline = history_raw[
                        :, :, target_position
                    ].mean(axis=1)

                elif selected_baseline == "ewma":
                    ewma = history_raw[
                        :, 0, target_position
                    ].copy()

                    for step in range(1, LOOKBACK):
                        ewma = (
                            0.3 * history_raw[
                                :, step, target_position
                            ]
                            + 0.7 * ewma
                        )

                    baseline = ewma

                else:
                    raise ValueError(
                        f"Unknown baseline: {selected_baseline}"
                    )

                if not (
                    np.isfinite(actual).all()
                    and np.isfinite(predicted).all()
                    and np.isfinite(baseline).all()
                ):
                    raise RuntimeError("Non-finite evaluation value.")

                all_actual.append(actual)
                all_predicted.append(predicted)
                all_baseline.append(baseline)

                all_vm_ids.append(
                    np.full(len(actual), str(vm_ids[vm_idx]), dtype=object)
                )

                vm_result = calculate_metrics(
                    actual, predicted, target
                )

                baseline_vm = calculate_metrics(
                    actual, baseline, target
                )

                per_vm_rows.append({
                    "split": split_name,
                    "target": target,
                    "horizon_minutes": horizon_minutes,
                    "vm_id": str(vm_ids[vm_idx]),
                    "samples": len(actual),
                    "lstm_MAE": vm_result["MAE"],
                    "lstm_RMSE": vm_result["RMSE"],
                    "baseline_MAE": baseline_vm["MAE"],
                    "MAE_improvement_pct": (
                        100.0 *
                        (baseline_vm["MAE"] - vm_result["MAE"])
                        / baseline_vm["MAE"]
                        if baseline_vm["MAE"] > 1e-12
                        else np.nan
                    ),
                })

            actual = np.concatenate(all_actual)
            predicted = np.concatenate(all_predicted)
            baseline = np.concatenate(all_baseline)
            vm_labels = np.concatenate(all_vm_ids)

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

            macro_vm_mae = np.mean([
                np.mean(np.abs(
                    predicted[vm_labels == vm] -
                    actual[vm_labels == vm]
                ))
                for vm in np.unique(vm_labels)
            ])

            baseline_macro_vm_mae = np.mean([
                np.mean(np.abs(
                    baseline[vm_labels == vm] -
                    actual[vm_labels == vm]
                ))
                for vm in np.unique(vm_labels)
            ])

            macro_improvement = (
                100.0 *
                (baseline_macro_vm_mae - macro_vm_mae)
                / baseline_macro_vm_mae
            )

            # Verify exact sample count against statistical baseline.
            expected = baseline_metrics[
                (baseline_metrics["split"] == split_name)
                & (baseline_metrics["target"] == target)
                & (baseline_metrics["horizon_minutes"] == horizon_minutes)
            ]["samples"].iloc[0]

            assert len(actual) == int(expected), (
                f"Sample mismatch for {split_name}, {target}, "
                f"{horizon_minutes}m: {len(actual)} vs {expected}"
            )

            metric_rows.append({
                "split": split_name,
                "target": target,
                "horizon_minutes": horizon_minutes,
                "model": "lstm",
                **result,
                "macro_VM_MAE": float(macro_vm_mae),
                "selected_baseline": selected_baseline,
                "baseline_MAE": baseline_result["MAE"],
                "baseline_RMSE": baseline_result["RMSE"],
                "baseline_macro_VM_MAE": float(baseline_macro_vm_mae),
                "MAE_improvement_pct": improvement,
                "macro_VM_MAE_improvement_pct": macro_improvement,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
            })

            prefix = f"{split_name}_{target}_{horizon_minutes}m"

            prediction_archive[f"{prefix}_actual"] = actual
            prediction_archive[f"{prefix}_predicted"] = predicted
            prediction_archive[f"{prefix}_baseline"] = baseline
            prediction_archive[f"{prefix}_vm_ids"] = vm_labels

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

metrics_path = METRICS_DIR / "cross_vm_lstm_metrics_1139_v3.csv"
per_vm_path = METRICS_DIR / "cross_vm_lstm_per_vm_metrics_1139_v3.csv"
pred_path = PRED_DIR / "cross_vm_lstm_predictions_1139_v3.npz"

metrics_df.to_csv(metrics_path, index=False)
per_vm_df.to_csv(per_vm_path, index=False)

np.savez_compressed(pred_path, **prediction_archive)

print("\n" + "=" * 70)
print("LSTM EVALUATION COMPLETED")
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
].to_string(index=False, float_format=lambda x: f"{x:.5f}"))

print("\nMetrics:", metrics_path)
print("Per-VM metrics:", per_vm_path)
print("Predictions:", pred_path)
print("\nAll evaluation sample-count checks passed.")
