from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "models"))

from train_lstm_encoder_decoder import (
    LSTMEncoderDecoder,
    calculate_vm_scales,
    predict_range,
    evaluate,
    DEVICE,
    HORIZONS,
    TRAIN_RATIO,
    VAL_RATIO,
    METRICS_DIR,
    PRED_DIR,
    MODEL_DIR,
)

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_50vm_v2.npz"
CHECKPOINT_PATH = MODEL_DIR / "lstm_encoder_decoder_best.pt"


def main():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    data_file = np.load(DATA_PATH, allow_pickle=False)

    data = data_file["data"].astype(np.float32)
    vm_ids = data_file["vm_ids"].astype(str)
    feature_names = data_file["feature_names"].astype(str).tolist()
    target_names = data_file["target_names"].astype(str).tolist()

    n_vms, n_steps, n_features = data.shape

    train_end = int(n_steps * TRAIN_RATIO)
    val_end = int(n_steps * (TRAIN_RATIO + VAL_RATIO))

    # This is a locally generated checkpoint from our own training run.
    # weights_only=False is needed because it contains NumPy metadata.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    target_indices = checkpoint["target_indices"]

    model = LSTMEncoderDecoder(
        input_size=n_features,
        target_indices=target_indices,
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x_mean = checkpoint["x_mean"]
    x_std = checkpoint["x_std"]
    y_mean = checkpoint["y_mean"]
    y_std = checkpoint["y_std"]

    scales = calculate_vm_scales(
        data, train_end, target_indices
    )

    baseline = pd.read_csv(
        METRICS_DIR / "persistence_baseline_metrics.csv"
    )

    rows = []

    print("=" * 70)
    print("LSTM CHECKPOINT EVALUATION")
    print("=" * 70)
    print("Checkpoint epoch:", checkpoint["best_epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])
    print("Input shape:", data.shape)

    total_start = time.time()

    for split, lower, upper in [
        ("validation", train_end, val_end),
        ("test", val_end, n_steps)
    ]:

        for horizon in HORIZONS:

            inference_start = time.time()

            actual, predictions, vm_indices, target_times = predict_range(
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
            )

            inference_seconds = time.time() - inference_start

            for target_position, target in enumerate(target_names):

                metrics = evaluate(
                    actual,
                    predictions,
                    vm_indices,
                    target_position,
                    scales
                )

                baseline_row = baseline[
                    (baseline["split"] == split) &
                    (baseline["target"] == target) &
                    (baseline["horizon_minutes"] == horizon * 5)
                ]

                if baseline_row.empty:
                    raise RuntimeError(
                        f"Missing persistence result: {split}, "
                        f"{target}, {horizon * 5}"
                    )

                baseline_mae = float(
                    baseline_row.iloc[0]["MAE"]
                )

                improvement = (
                    (baseline_mae - metrics["MAE"]) /
                    baseline_mae * 100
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
                    "best_epoch": checkpoint["best_epoch"],
                    "training_seconds": np.nan,
                    "inference_seconds": inference_seconds
                })

                if split == "test":

                    valid = np.isfinite(
                        actual[:, target_position]
                    )

                    prediction_name = (
                        f"lstm_{target}_{horizon * 5}m_test.npz"
                    )

                    np.savez_compressed(
                        PRED_DIR / prediction_name,
                        y_true=metrics["y_true"],
                        y_pred=metrics["y_pred"],
                        vm_ids=vm_ids[metrics["vm_indices"]],
                        target_indices=target_times[valid],
                        horizon_minutes=horizon * 5
                    )

                print(
                    f"\n{split.upper()} | {target} | "
                    f"{horizon * 5} minutes"
                )
                print(
                    f"MAE: {metrics['MAE']:.6f} | "
                    f"RMSE: {metrics['RMSE']:.6f} | "
                    f"MASE: {metrics['MASE']:.6f} | "
                    f"R2: {metrics['R2']:.6f}"
                )
                print(
                    f"Improvement vs persistence: {improvement:.2f}%"
                )

    result = pd.DataFrame(rows)

    output_path = METRICS_DIR / "lstm_metrics.csv"
    result.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("LSTM EVALUATION COMPLETED")
    print("=" * 70)

    print(result[[
        "target",
        "horizon_minutes",
        "split",
        "MAE",
        "RMSE",
        "MASE",
        "R2",
        "MAE_improvement_vs_persistence_pct"
    ]].to_string(index=False))

    print("\nEvaluation time:", round(time.time() - total_start, 2))
    print("Metrics saved:", output_path)


if __name__ == "__main__":
    main()
