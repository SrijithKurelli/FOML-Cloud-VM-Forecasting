import re
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()

RAW_DIR = ROOT / "data/raw/bitbrains/fastStorage/2013-8"
DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"

ELIGIBLE_PATH = ROOT / "results/eligible_vms_full.csv"
FULL_GRID_PATH = ROOT / "results/eligible_vms_full_grid.csv"

XGB_DIR = ROOT / "checkpoints/cross_vm_xgboost_1139"
LSTM_PATH = ROOT / "checkpoints/cross_vm_lstm_1139/lstm_best.pt"
ITRANSFORMER_PATH = ROOT / "checkpoints/cross_vm_itransformer_1139/itransformer_best.pt"

OUTPUT_DIR = ROOT / "data/processed"
RESULT_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

for p in [OUTPUT_DIR, RESULT_DIR, PRED_DIR]:
    p.mkdir(parents=True, exist_ok=True)

OUTPUT_DATA = OUTPUT_DIR / "bitbrains_faststorage_partial36_v1.npz"
OUTPUT_METADATA = RESULT_DIR / "partial36_preprocessing_metadata.csv"
OUTPUT_METRICS = RESULT_DIR / "partial36_memory_forecasting_metrics.csv"
OUTPUT_PER_VM = RESULT_DIR / "partial36_memory_per_vm_metrics.csv"
OUTPUT_BOOTSTRAP = RESULT_DIR / "partial36_memory_bootstrap.csv"
OUTPUT_PREDICTIONS = PRED_DIR / "partial36_memory_predictions.npz"

ANCHOR = 1376314846
INTERVAL = 300
N_STEPS = 8640
LOOKBACK = 12
HORIZONS = [3, 6, 12]
EWMA_ALPHA = 0.3

SEED = 42
N_BOOT = 20000
DEVICE = torch.device("cpu")

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(6)

start_time = time.time()

# ============================================================
# 1. Identify the 36 previously excluded VMs
# ============================================================

eligible = pd.read_csv(ELIGIBLE_PATH)
full_grid = pd.read_csv(FULL_GRID_PATH)

eligible_ids = set(eligible["vm_id"].astype(int))
full_grid_ids = set(full_grid["vm_id"].astype(int))

partial_ids = sorted(eligible_ids - full_grid_ids)

assert len(eligible_ids) == 1175
assert len(full_grid_ids) == 1139
assert len(partial_ids) == 36

pilot = np.load(DATA_PATH, allow_pickle=True)
pilot_vm_ids = set(pilot["vm_ids"].astype(int))

assert not (set(partial_ids) & pilot_vm_ids)

print("=" * 75)
print("INDEPENDENT 36-VM MEMORY FORECASTING EVALUATION")
print("=" * 75)
print("New VMs:", len(partial_ids))
print("Overlap with 1139-VM training population:", 0)
print("Forecast horizons:", [h * 5 for h in HORIZONS], "minutes")

# ============================================================
# 2. Locate raw VM CSVs
# ============================================================

file_map = {}

for path in RAW_DIR.glob("*.csv"):
    match = re.search(r"(\d+)$", path.stem)
    if match:
        file_map[int(match.group(1))] = path

missing = [vm for vm in partial_ids if vm not in file_map]

if missing:
    raise FileNotFoundError(f"Missing raw files: {missing}")

# ============================================================
# 3. Reproduce the original preprocessing exactly
# ============================================================

FEATURE_NAMES = [
    "cpu_usage_pct",
    "memory_usage_gb",
    "disk_read_log1p",
    "disk_write_log1p",
    "network_rx_log1p",
    "network_tx_log1p",
    "cpu_cores",
    "cpu_capacity_mhz",
    "memory_capacity_gb",
]

required_columns = [
    "Timestamp [ms]",
    "CPU cores",
    "CPU capacity provisioned [MHZ]",
    "CPU usage [%]",
    "Memory capacity provisioned [KB]",
    "Memory usage [KB]",
    "Disk read throughput [KB/s]",
    "Disk write throughput [KB/s]",
    "Network received throughput [KB/s]",
    "Network transmitted throughput [KB/s]",
]

new_X = np.full(
    (36, N_STEPS, 9),
    np.nan,
    dtype=np.float32,
)

metadata_rows = []

print("\nPreprocessing independent VMs...")

for i, vm_id in enumerate(partial_ids):

    df = pd.read_csv(
        file_map[vm_id],
        sep=";",
        skipinitialspace=True,
        low_memory=False,
    )

    df.columns = df.columns.str.strip()

    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"VM {vm_id}: missing columns {missing_cols}"
        )

    original_rows = len(df)

    df = df.drop_duplicates().copy()

    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    timestamps = df["Timestamp [ms]"].to_numpy(dtype=float)

    valid_timestamp = np.isfinite(timestamps)

    df = df.loc[valid_timestamp].copy()
    timestamps = timestamps[valid_timestamp]

    bucket_ids = np.floor(
        (timestamps - ANCHOR) / INTERVAL
    ).astype(np.int64)

    inside = (
        (bucket_ids >= 0)
        & (bucket_ids < N_STEPS)
    )

    df = df.loc[inside].copy()
    bucket_ids = bucket_ids[inside]
    timestamps = timestamps[inside]

    df["_bucket"] = bucket_ids

    numeric_columns = [
        "CPU cores",
        "CPU capacity provisioned [MHZ]",
        "CPU usage [%]",
        "Memory capacity provisioned [KB]",
        "Memory usage [KB]",
        "Disk read throughput [KB/s]",
        "Disk write throughput [KB/s]",
        "Network received throughput [KB/s]",
        "Network transmitted throughput [KB/s]",
    ]

    grouped = (
        df.groupby("_bucket")[numeric_columns]
        .median()
        .reindex(np.arange(N_STEPS))
    )

    def get_values(column):
        return grouped[column].to_numpy(dtype=np.float64)

    cpu_usage = get_values("CPU usage [%]")
    memory_usage = get_values("Memory usage [KB]")

    disk_read = get_values("Disk read throughput [KB/s]")
    disk_write = get_values("Disk write throughput [KB/s]")
    network_rx = get_values("Network received throughput [KB/s]")
    network_tx = get_values("Network transmitted throughput [KB/s]")

    cpu_cores = get_values("CPU cores")
    cpu_capacity = get_values("CPU capacity provisioned [MHZ]")
    memory_capacity = get_values("Memory capacity provisioned [KB]")

    def log_nonnegative(values):
        return np.log1p(np.maximum(values, 0))

    features = np.column_stack([
        cpu_usage,
        memory_usage / (1024.0 * 1024.0),
        log_nonnegative(disk_read),
        log_nonnegative(disk_write),
        log_nonnegative(network_rx),
        log_nonnegative(network_tx),
        cpu_cores,
        cpu_capacity,
        memory_capacity / (1024.0 * 1024.0),
    ])

    new_X[i] = features.astype(np.float32)

    metadata_rows.append({
        "vm_id": vm_id,
        "original_rows": original_rows,
        "rows_after_dedup": len(df),
        "occupied_buckets": int(grouped.notna().any(axis=1).sum()),
        "missing_memory_targets": int(
            np.isnan(features[:, 1]).sum()
        ),
        "missing_feature_cells": int(
            np.isnan(features).sum()
        ),
        "first_occupied_slot": (
            int(np.where(grouped.notna().any(axis=1))[0][0])
        ),
        "last_occupied_slot": (
            int(np.where(grouped.notna().any(axis=1))[0][-1])
        ),
    })

    if (i + 1) % 6 == 0 or i + 1 == 36:
        print(f"Processed {i+1}/36 VMs")

metadata = pd.DataFrame(metadata_rows)

assert new_X.shape == (36, 8640, 9)
assert np.isfinite(new_X[:, :, 1]).sum() > 0

np.savez_compressed(
    OUTPUT_DATA,
    data=new_X,
    vm_ids=np.asarray(partial_ids, dtype=str),
    feature_names=np.asarray(FEATURE_NAMES, dtype=str),
)

metadata.to_csv(OUTPUT_METADATA, index=False)

print("\nIndependent dataset:", new_X.shape)
print("Missing values:", int(np.isnan(new_X).sum()))
print("Saved:", OUTPUT_DATA)

# ============================================================
# 4. Construct the common evaluation windows
# ============================================================

# XGBoost takes original unscaled features.
# LSTM/iTransformer use log1p + checkpoint-specific scaling.

all_predictions = {}
per_vm_rows = []
summary_rows = []
bootstrap_rows = []

# Model name -> output prediction array.
MODELS = ["xgboost", "lstm", "itransformer"]
TARGET_INDEX = 1

# ============================================================
# 5. Define model architectures
# ============================================================

class LSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=9,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )

        self.head = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 24),
        )

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        output = self.head(hidden[-1])
        return output.reshape(-1, 12, 2)


class InvertedTransformer(nn.Module):
    def __init__(self, d_model, n_heads, n_layers):
        super().__init__()

        self.input_projection = nn.Linear(12, d_model)

        self.variable_embedding = nn.Parameter(
            torch.randn(1, 9, d_model) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.output_projection = nn.Linear(d_model, 12)

    def forward(self, x):
        x = x.transpose(1, 2)
        tokens = self.input_projection(x)
        tokens = tokens + self.variable_embedding
        encoded = self.encoder(tokens)
        output = self.output_projection(encoded)

        return output.transpose(1, 2)


# ============================================================
# 6. Load all existing trained models
# ============================================================

print("\nLoading trained checkpoints...")

lstm_checkpoint = torch.load(
    LSTM_PATH,
    map_location=DEVICE,
    weights_only=False,
)

itr_checkpoint = torch.load(
    ITRANSFORMER_PATH,
    map_location=DEVICE,
    weights_only=False,
)

lstm_medians = np.asarray(
    lstm_checkpoint["medians"], dtype=np.float32
)
lstm_scales = np.asarray(
    lstm_checkpoint["scales"], dtype=np.float32
)

itr_medians = np.asarray(
    itr_checkpoint["medians"], dtype=np.float32
)
itr_scales = np.asarray(
    itr_checkpoint["scales"], dtype=np.float32
)

assert np.allclose(lstm_medians, itr_medians)
assert np.allclose(lstm_scales, itr_scales)

lstm = LSTMForecaster().to(DEVICE)
lstm.load_state_dict(lstm_checkpoint["model_state_dict"])
lstm.eval()

itr = InvertedTransformer(
    int(itr_checkpoint["d_model"]),
    int(itr_checkpoint["n_heads"]),
    int(itr_checkpoint["n_layers"]),
).to(DEVICE)

itr.load_state_dict(itr_checkpoint["model_state_dict"])
itr.eval()

print("LSTM checkpoint epoch:", lstm_checkpoint["best_epoch"])
print("iTransformer checkpoint epoch:", itr_checkpoint["best_epoch"])

# ============================================================
# 7. Feature extraction for XGBoost
# ============================================================

def xgb_features(histories):

    flat = histories.reshape(len(histories), -1)

    means = histories.mean(axis=1)
    stds = histories.std(axis=1)
    mins = histories.min(axis=1)
    maxs = histories.max(axis=1)
    latest = histories[:, -1, :]
    changes = histories[:, -1, :] - histories[:, 0, :]

    return np.concatenate([
        flat, means, stds, mins, maxs, latest, changes
    ], axis=1).astype(np.float32)


# ============================================================
# 8. Transform and predict with neural networks
# ============================================================

def transform_histories(histories, medians, scales):

    transformed = np.log1p(
        np.maximum(histories.copy(), 0)
    )

    transformed = (
        transformed - medians[None, None, :]
    ) / scales[None, None, :]

    return np.ascontiguousarray(
        transformed, dtype=np.float32
    )


def inverse_memory(values, medians, scales):

    unscaled = (
        values * scales[TARGET_INDEX]
        + medians[TARGET_INDEX]
    )

    return np.expm1(np.maximum(unscaled, 0))


def neural_predict(model, histories, horizon, medians, scales):

    transformed = transform_histories(
        histories, medians, scales
    )

    outputs = []

    with torch.no_grad():
        for start in range(0, len(transformed), 512):

            batch = torch.from_numpy(
                transformed[start:start + 512]
            ).to(DEVICE)

            prediction = model(batch)

            # Select exact forecast lead:
            # 3 steps, 6 steps or 12 steps.
            selected = prediction[:, horizon - 1, TARGET_INDEX]

            outputs.append(selected.cpu().numpy())

    scaled_prediction = np.concatenate(outputs)

    return inverse_memory(
        scaled_prediction, medians, scales
    )


# ============================================================
# 9. Metric functions
# ============================================================

def calculate_metrics(actual, prediction):

    errors = prediction - actual

    return {
        "samples": len(actual),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "R2": float(
            r2_score(actual, prediction)
        ),
    }


def calculate_ewma(history):
    result = history[:, 0].astype(np.float64).copy()

    for j in range(1, LOOKBACK):
        result = (
            EWMA_ALPHA * history[:, j]
            + (1 - EWMA_ALPHA) * result
        )

    return result


# ============================================================
# 10. Main independent evaluation
# ============================================================

print("\n" + "=" * 75)
print("EVALUATING MEMORY FORECASTS ON 36 NEW VMs")
print("=" * 75)

for horizon in HORIZONS:

    horizon_minutes = horizon * 5

    print(f"\nHorizon: {horizon_minutes} minutes")

    xgb_model = XGBRegressor()
    xgb_model_path = (
        XGB_DIR /
        f"memory_usage_gb_{horizon_minutes}m.json"
    )

    if not xgb_model_path.exists():
        raise FileNotFoundError(xgb_model_path)

    xgb_model.load_model(xgb_model_path)

    xgb_all = []
    lstm_all = []
    itr_all = []
    ewma_all = []
    persistence_all = []
    moving_average_all = []
    actual_all = []

    vm_labels_all = []
    time_labels_all = []

    for i, vm_id in enumerate(partial_ids):

        vm_data = new_X[i]

        target_times = np.arange(
            LOOKBACK + horizon - 1,
            N_STEPS,
            dtype=np.int32,
        )

        origins = target_times - horizon

        history_indices = (
            origins[:, None]
            + np.arange(-LOOKBACK + 1, 1)[None, :]
        )

        histories = vm_data[history_indices, :]
        actual = vm_data[target_times, TARGET_INDEX]

        valid = (
            np.isfinite(histories).all(axis=(1, 2))
            & np.isfinite(actual)
        )

        if not valid.any():
            continue

        histories = histories[valid]
        actual = actual[valid].astype(np.float64)
        vm_target_times = target_times[valid]

        # --------------------------------------------
        # Statistical baselines
        # --------------------------------------------

        memory_history = histories[:, :, TARGET_INDEX].astype(
            np.float64
        )

        persistence = memory_history[:, -1]
        moving_average = memory_history.mean(axis=1)
        ewma = calculate_ewma(memory_history)

        # --------------------------------------------
        # XGBoost
        # --------------------------------------------

        xgb_X = xgb_features(histories)
        xgb_prediction = xgb_model.predict(xgb_X)

        # --------------------------------------------
        # LSTM and iTransformer
        # --------------------------------------------

        lstm_prediction = neural_predict(
            lstm,
            histories,
            horizon,
            lstm_medians,
            lstm_scales,
        )

        itr_prediction = neural_predict(
            itr,
            histories,
            horizon,
            itr_medians,
            itr_scales,
        )

        predictions = {
            "xgboost": xgb_prediction,
            "lstm": lstm_prediction,
            "itransformer": itr_prediction,
        }

        for name, pred in predictions.items():
            if not np.isfinite(pred).all():
                raise RuntimeError(
                    f"Non-finite {name} predictions for VM {vm_id}"
                )

        # All models use precisely the same observations.
        assert len(actual) == len(xgb_prediction)
        assert len(actual) == len(lstm_prediction)
        assert len(actual) == len(itr_prediction)

        baseline_predictions = {
            "ewma": ewma,
            "persistence": persistence,
            "moving_average": moving_average,
        }

        for model_name, prediction in predictions.items():

            result = calculate_metrics(
                actual, prediction
            )

            baseline_result = calculate_metrics(
                actual, ewma
            )

            improvement = (
                100.0 *
                (baseline_result["MAE"] - result["MAE"])
                / baseline_result["MAE"]
            )

            per_vm_rows.append({
                "vm_id": int(vm_id),
                "horizon_minutes": horizon_minutes,
                "model": model_name,
                **result,
                "EWMA_MAE": baseline_result["MAE"],
                "MAE_improvement_vs_EWMA_pct": improvement,
            })

        # Save all predictions for exact reproducibility.
        actual_all.append(actual)
        xgb_all.append(xgb_prediction)
        lstm_all.append(lstm_prediction)
        itr_all.append(itr_prediction)
        ewma_all.append(ewma)
        persistence_all.append(persistence)
        moving_average_all.append(moving_average)

        vm_labels_all.append(
            np.full(len(actual), int(vm_id), dtype=np.int32)
        )

        time_labels_all.append(vm_target_times)

        if (i + 1) % 6 == 0 or i + 1 == 36:
            print(
                f"Processed {i + 1}/36 VMs | "
                f"latest VM={vm_id} | valid windows={len(actual)}"
            )

    # --------------------------------------------
    # Aggregate all VMs for this horizon
    # --------------------------------------------

    actual = np.concatenate(actual_all)
    xgb_prediction = np.concatenate(xgb_all)
    lstm_prediction = np.concatenate(lstm_all)
    itr_prediction = np.concatenate(itr_all)
    ewma_prediction = np.concatenate(ewma_all)
    persistence_prediction = np.concatenate(persistence_all)
    moving_average_prediction = np.concatenate(moving_average_all)

    vm_labels = np.concatenate(vm_labels_all)
    time_labels = np.concatenate(time_labels_all)

    predictions_by_model = {
        "persistence": persistence_prediction,
        "moving_average": moving_average_prediction,
        "ewma": ewma_prediction,
        "xgboost": xgb_prediction,
        "lstm": lstm_prediction,
        "itransformer": itr_prediction,
    }

    print("\nPOOLED AND MACRO RESULTS")

    for model_name, prediction in predictions_by_model.items():

        pooled = calculate_metrics(actual, prediction)

        vm_maes = []

        for vm_id in partial_ids:
            mask = vm_labels == vm_id

            if mask.any():
                vm_maes.append(
                    mean_absolute_error(
                        actual[mask],
                        prediction[mask],
                    )
                )

        macro_mae = float(np.mean(vm_maes))

        result = {
            "horizon_minutes": horizon_minutes,
            "model": model_name,
            **pooled,
            "macro_VM_MAE": macro_mae,
            "evaluated_vms": len(vm_maes),
        }

        summary_rows.append(result)

        if model_name in MODELS:
            baseline_macro = float(np.mean([
                mean_absolute_error(
                    actual[vm_labels == vm_id],
                    ewma_prediction[vm_labels == vm_id],
                )
                for vm_id in partial_ids
                if np.any(vm_labels == vm_id)
            ]))

            improvement = (
                100.0 *
                (baseline_macro - macro_mae)
                / baseline_macro
            )

        else:
            improvement = np.nan

        print(
            f"{model_name:15s} | "
            f"MAE={pooled['MAE']:.6f} | "
            f"RMSE={pooled['RMSE']:.6f} | "
            f"Macro VM MAE={macro_mae:.6f} | "
            f"Improvement vs EWMA={improvement:.2f}%"
        )

        # ----------------------------------------
        # Paired VM-level bootstrap
        # ----------------------------------------

        if model_name in MODELS:

            differences = []

            for vm_id in partial_ids:

                mask = vm_labels == vm_id

                if not mask.any():
                    continue

                baseline_vm_mae = mean_absolute_error(
                    actual[mask],
                    ewma_prediction[mask],
                )

                model_vm_mae = mean_absolute_error(
                    actual[mask],
                    prediction[mask],
                )

                differences.append({
                    "vm_id": vm_id,
                    "baseline_MAE": baseline_vm_mae,
                    "model_MAE": model_vm_mae,
                    "difference": baseline_vm_mae - model_vm_mae,
                })

            diff_df = pd.DataFrame(differences)

            diff = diff_df["difference"].to_numpy()
            baseline_vm = diff_df["baseline_MAE"].to_numpy()

            rng = np.random.default_rng(
                SEED + horizon + len(model_name)
            )

            indices = rng.integers(
                0, len(diff),
                size=(N_BOOT, len(diff)),
            )

            boot_diff = diff[indices].mean(axis=1)
            boot_baseline = baseline_vm[indices].mean(axis=1)

            boot_pct = (
                100.0 * boot_diff
                / np.maximum(boot_baseline, 1e-12)
            )

            diff_ci = np.percentile(
                boot_diff, [2.5, 97.5]
            )

            pct_ci = np.percentile(
                boot_pct, [2.5, 97.5]
            )

            improvement_pct = (
                100.0 * diff.mean() / baseline_vm.mean()
            )

            bootstrap_rows.append({
                "model": model_name,
                "horizon_minutes": horizon_minutes,
                "evaluated_vms": len(diff),
                "mean_baseline_macro_MAE": baseline_vm.mean(),
                "mean_model_macro_MAE": (
                    diff_df["model_MAE"].mean()
                ),
                "mean_absolute_MAE_reduction": diff.mean(),
                "mean_improvement_pct": improvement_pct,
                "CI95_absolute_lower": diff_ci[0],
                "CI95_absolute_upper": diff_ci[1],
                "CI95_improvement_lower_pct": pct_ci[0],
                "CI95_improvement_upper_pct": pct_ci[1],
                "VMs_beating_EWMA_pct": (
                    100.0 * np.mean(diff > 0)
                ),
            })

    # Save complete prediction arrays for this horizon.
    prefix = f"{horizon_minutes}m"

    all_predictions[f"{prefix}_actual"] = actual
    all_predictions[f"{prefix}_ewma"] = ewma_prediction
    all_predictions[f"{prefix}_persistence"] = persistence_prediction
    all_predictions[f"{prefix}_moving_average"] = moving_average_prediction
    all_predictions[f"{prefix}_xgboost"] = xgb_prediction
    all_predictions[f"{prefix}_lstm"] = lstm_prediction
    all_predictions[f"{prefix}_itransformer"] = itr_prediction
    all_predictions[f"{prefix}_vm_ids"] = vm_labels
    all_predictions[f"{prefix}_target_times"] = time_labels

    del xgb_model
    gc.collect()

# ============================================================
# 11. Save all experiment outputs
# ============================================================

summary_df = pd.DataFrame(summary_rows)
per_vm_df = pd.DataFrame(per_vm_rows)
bootstrap_df = pd.DataFrame(bootstrap_rows)

summary_df.to_csv(OUTPUT_METRICS, index=False)
per_vm_df.to_csv(OUTPUT_PER_VM, index=False)
bootstrap_df.to_csv(OUTPUT_BOOTSTRAP, index=False)

np.savez_compressed(
    OUTPUT_PREDICTIONS,
    **all_predictions,
)

print("\n" + "=" * 75)
print("FINAL INDEPENDENT 36-VM MEMORY FORECASTING RESULTS")
print("=" * 75)

print("\nPOOLED AND MACRO METRICS")
print(
    summary_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}",
    )
)

print("\nPAIRED VM-LEVEL BOOTSTRAP")
print(
    bootstrap_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.5f}",
    )
)

print("\nEvaluated VMs:", len(np.unique(
    np.concatenate(vm_labels_all)
)))

print("\nSaved:")
print("Dataset:", OUTPUT_DATA)
print("Metadata:", OUTPUT_METADATA)
print("Metrics:", OUTPUT_METRICS)
print("Per-VM metrics:", OUTPUT_PER_VM)
print("Bootstrap:", OUTPUT_BOOTSTRAP)
print("Predictions:", OUTPUT_PREDICTIONS)

print("\nTotal runtime:", round(time.time() - start_time, 2), "seconds")
print("\nINDEPENDENT 36-VM EVALUATION COMPLETED")
