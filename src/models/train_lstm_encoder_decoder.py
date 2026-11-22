from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"
MODEL_DIR = ROOT / "checkpoints/lstm"

for p in [METRICS_DIR, PRED_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

LOOKBACK = 12
OUTPUT_STEPS = 12
HORIZONS = [3, 6, 12]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

TRAIN_STRIDE = 3
BATCH_SIZE = 256
HIDDEN_SIZE = 64
NUM_LAYERS = 2

MAX_EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(6)


class LSTMEncoderDecoder(nn.Module):

    def __init__(
        self,
        input_size,
        target_indices,
        hidden_size=64,
        num_layers=2
    ):
        super().__init__()

        self.target_indices = target_indices

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )

        self.decoder = nn.LSTM(
            input_size=len(target_indices),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )

        self.output_layer = nn.Linear(
            hidden_size,
            len(target_indices)
        )

    def forward(
        self,
        x,
        target_sequence=None,
        teacher_forcing_ratio=0.0
    ):

        _, state = self.encoder(x)

        # Latest observed CPU and memory values.
        decoder_input = x[:, -1, self.target_indices]

        predictions = []

        for step in range(OUTPUT_STEPS):

            decoder_output, state = self.decoder(
                decoder_input.unsqueeze(1),
                state
            )

            prediction = self.output_layer(
                decoder_output[:, 0, :]
            )

            predictions.append(prediction)

            use_teacher = (
                target_sequence is not None
                and random.random() < teacher_forcing_ratio
            )

            if use_teacher:
                decoder_input = target_sequence[:, step, :]
            else:
                decoder_input = prediction.detach()

        return torch.stack(predictions, dim=1)


def get_scalers(data, train_end, target_indices):

    train_data = data[:, :train_end, :]

    x_mean = np.nanmean(train_data, axis=(0, 1))
    x_std = np.nanstd(train_data, axis=(0, 1))

    x_std[x_std < 1e-8] = 1.0

    target_data = train_data[:, :, target_indices]

    y_mean = np.nanmean(target_data, axis=(0, 1))
    y_std = np.nanstd(target_data, axis=(0, 1))

    y_std[y_std < 1e-8] = 1.0

    return (
        x_mean.astype(np.float32),
        x_std.astype(np.float32),
        y_mean.astype(np.float32),
        y_std.astype(np.float32)
    )


def create_training_sequences(
    data,
    x_mean,
    x_std,
    y_mean,
    y_std,
    target_indices,
    start_origin,
    end_origin,
    stride
):

    X_list = []
    Y_list = []

    for vm_index in range(data.shape[0]):

        for origin in range(start_origin, end_origin, stride):

            history = data[
                vm_index,
                origin - LOOKBACK + 1:origin + 1,
                :
            ]

            future = data[
                vm_index,
                origin + 1:origin + OUTPUT_STEPS + 1,
                :
            ][:, target_indices]

            if history.shape != (LOOKBACK, data.shape[2]):
                continue

            if future.shape != (OUTPUT_STEPS, len(target_indices)):
                continue

            if not np.isfinite(history).all():
                continue

            if not np.isfinite(future).all():
                continue

            x = (history - x_mean) / x_std
            y = (future - y_mean) / y_std

            X_list.append(x)
            Y_list.append(y)

    if not X_list:
        raise RuntimeError("No valid sequence windows generated.")

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(Y_list, dtype=np.float32)
    )


def calculate_vm_scales(data, train_end, target_indices):

    scales = {}

    for vm_index in range(data.shape[0]):

        scales[vm_index] = []

        for target_idx in target_indices:

            values = data[vm_index, :train_end, target_idx]

            valid = (
                np.isfinite(values[:-1]) &
                np.isfinite(values[1:])
            )

            differences = np.abs(
                values[1:][valid] -
                values[:-1][valid]
            )

            scales[vm_index].append(
                float(differences.mean())
                if len(differences) else np.nan
            )

    return scales


def predict_range(
    model,
    data,
    vm_ids,
    x_mean,
    x_std,
    y_mean,
    y_std,
    target_indices,
    lower,
    upper,
    horizon
):

    X_list = []
    actual_list = []
    vm_list = []
    time_list = []

    for vm_index, vm_id in enumerate(vm_ids):

        for target_time in range(lower, upper):

            origin = target_time - horizon

            history = data[
                vm_index,
                origin - LOOKBACK + 1:origin + 1,
                :
            ]

            if history.shape != (LOOKBACK, data.shape[2]):
                continue

            if not np.isfinite(history).all():
                continue

            actual = data[
                vm_index,
                target_time,
                target_indices
            ]

            X_list.append((history - x_mean) / x_std)
            actual_list.append(actual)
            vm_list.append(vm_index)
            time_list.append(target_time)

    if not X_list:
        raise RuntimeError("No evaluation sequences generated.")

    X = np.asarray(X_list, dtype=np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    prediction_batches = []

    model.eval()

    with torch.no_grad():

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            prediction = model(batch)

            prediction_batches.append(
                prediction.cpu().numpy()
            )

    predictions = np.concatenate(prediction_batches, axis=0)

    # Select the requested step from the predicted 12-step sequence.
    predictions = predictions[:, horizon - 1, :]

    predictions = predictions * y_std + y_mean

    return (
        np.asarray(actual_list),
        predictions,
        np.asarray(vm_list, dtype=np.int32),
        np.asarray(time_list, dtype=np.int32)
    )


def evaluate(
    actual,
    prediction,
    vm_indices,
    target_position,
    scales
):

    y_true = actual[:, target_position]
    y_pred = prediction[:, target_position]

    valid = np.isfinite(y_true)

    y_true = y_true[valid]
    y_pred = y_pred[valid]
    vm_indices = vm_indices[valid]

    absolute_errors = np.abs(y_true - y_pred)

    sample_scales = np.asarray([
        scales[int(vm)][target_position]
        for vm in vm_indices
    ])

    scale_valid = (
        np.isfinite(sample_scales) &
        (sample_scales > 0)
    )

    mase = (
        float(np.mean(
            absolute_errors[scale_valid] /
            sample_scales[scale_valid]
        ))
        if scale_valid.any() else np.nan
    )

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MASE": mase,
        "R2": float(r2_score(y_true, y_pred)),
        "samples": int(len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
        "vm_indices": vm_indices
    }


def main():

    start_time = time.time()

    dataset = np.load(DATA_PATH, allow_pickle=False)

    data = dataset["data"].astype(np.float32)

    vm_ids = dataset["vm_ids"].astype(str)

    feature_names = dataset["feature_names"].astype(str).tolist()
    target_names = dataset["target_names"].astype(str).tolist()

    target_indices = [
        feature_names.index(target)
        for target in target_names
    ]

    n_vms, n_steps, n_features = data.shape

    train_end = int(n_steps * TRAIN_RATIO)
    val_end = int(n_steps * (TRAIN_RATIO + VAL_RATIO))

    x_mean, x_std, y_mean, y_std = get_scalers(
        data, train_end, target_indices
    )

    print("=" * 70)
    print("LSTM ENCODER-DECODER MULTI-HORIZON FORECASTING")
    print("=" * 70)

    print("Input shape:", data.shape)
    print("Training endpoint:", train_end)
    print("Validation endpoint:", val_end)
    print("Device:", DEVICE)

    X_train, Y_train = create_training_sequences(
        data, x_mean, x_std, y_mean, y_std,
        target_indices,
        LOOKBACK - 1,
        train_end - OUTPUT_STEPS,
        TRAIN_STRIDE
    )

    X_val, Y_val = create_training_sequences(
        data, x_mean, x_std, y_mean, y_std,
        target_indices,
        train_end - 1,
        val_end - OUTPUT_STEPS,
        1
    )

    print("\nTraining sequences:", X_train.shape)
    print("Validation sequences:", X_val.shape)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(Y_train)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(Y_val)
        ),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = LSTMEncoderDecoder(
        input_size=n_features,
        target_indices=target_indices,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    best_path = MODEL_DIR / "lstm_encoder_decoder_best.pt"

    training_start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(
                xb,
                target_sequence=yb,
                teacher_forcing_ratio=0.5
            )

            loss = criterion(prediction, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            train_loss += loss.item() * len(xb)

        train_loss /= len(X_train)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for xb, yb in val_loader:

                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)

                prediction = model(
                    xb,
                    target_sequence=None,
                    teacher_forcing_ratio=0.0
                )

                loss = criterion(prediction, yb)

                val_loss += loss.item() * len(xb)

        val_loss /= len(X_val)

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_loss:.6f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6g}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "x_mean": x_mean,
                "x_std": x_std,
                "y_mean": y_mean,
                "y_std": y_std,
                "target_indices": target_indices,
                "feature_names": feature_names,
                "target_names": target_names,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch
            }, best_path)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    training_seconds = time.time() - training_start

    checkpoint = torch.load(
        best_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    scales = calculate_vm_scales(
        data, train_end, target_indices
    )

    baseline = pd.read_csv(
        METRICS_DIR / "persistence_baseline_metrics.csv"
    )

    rows = []

    inference_total = 0.0

    for split, lower, upper in [
        ("validation", train_end, val_end),
        ("test", val_end, n_steps)
    ]:

        for horizon in HORIZONS:

            inference_start = time.time()

            actual, predictions, vm_indices, target_times = predict_range(
                model, data, vm_ids,
                x_mean, x_std, y_mean, y_std,
                target_indices,
                lower, upper, horizon
            )

            inference_seconds = time.time() - inference_start
            inference_total += inference_seconds

            for target_position, target in enumerate(target_names):

                metrics = evaluate(
                    actual, predictions, vm_indices,
                    target_position, scales
                )

                baseline_row = baseline[
                    (baseline["split"] == split) &
                    (baseline["target"] == target) &
                    (baseline["horizon_minutes"] == horizon * 5)
                ]

                baseline_mae = float(
                    baseline_row.iloc[0]["MAE"]
                )

                improvement = (
                    (baseline_mae - metrics["MAE"]) /
                    baseline_mae * 100
                )

                model_name = (
                    f"lstm_{target}_{horizon * 5}m_{split}"
                )

                if split == "test":

                    np.savez_compressed(
                        PRED_DIR / f"{model_name}.npz",
                        y_true=metrics["y_true"],
                        y_pred=metrics["y_pred"],
                        vm_ids=vm_ids[metrics["vm_indices"]],
                        target_indices=target_times[
                            np.isfinite(actual[:, target_position])
                        ],
                        horizon_minutes=horizon * 5
                    )

                rows.append({
                    "model": "LSTM_Encoder_Decoder",
                    "target": target,
                    "horizon_minutes": horizon * 5,
                    "split": split,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MASE": metrics["MASE"],
                    "R2": metrics["R2"],
                    "samples": metrics["samples"],
                    "persistence_MAE": baseline_mae,
                    "MAE_improvement_vs_persistence_pct": improvement,
                    "best_epoch": best_epoch,
                    "training_seconds": training_seconds,
                    "inference_seconds": inference_seconds
                })

                print(
                    f"\n{split.upper()} | {target} | "
                    f"{horizon * 5} min"
                )

                print(
                    f"MAE: {metrics['MAE']:.6f} | "
                    f"RMSE: {metrics['RMSE']:.6f} | "
                    f"MASE: {metrics['MASE']:.6f} | "
                    f"R2: {metrics['R2']:.6f}"
                )

                print(
                    f"MAE improvement vs persistence: "
                    f"{improvement:.2f}%"
                )

    results = pd.DataFrame(rows)

    output = METRICS_DIR / "lstm_metrics.csv"
    results.to_csv(output, index=False)

    summary = {
        "model": "LSTM Encoder-Decoder",
        "train_sequences": len(X_train),
        "validation_sequences": len(X_val),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "training_seconds": round(training_seconds, 2),
        "inference_seconds_total": round(inference_total, 2),
        "total_elapsed_seconds": round(
            time.time() - start_time, 2
        ),
        "metrics_file": str(output),
        "checkpoint": str(best_path)
    }

    with open(ROOT / "results/lstm_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("LSTM EXPERIMENT COMPLETE")
    print("=" * 70)

    print(json.dumps(summary, indent=2))

    print("\nFinal metrics:")
    print(
        results[[
            "target", "horizon_minutes", "split",
            "MAE", "RMSE", "MASE", "R2",
            "MAE_improvement_vs_persistence_pct"
        ]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
