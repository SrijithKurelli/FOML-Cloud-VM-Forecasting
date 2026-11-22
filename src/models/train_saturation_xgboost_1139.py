import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
)

ROOT = Path.cwd()

DATA_PATH = ROOT / "data/processed/bitbrains_faststorage_1139vm_v3.npz"
RATIO_PATH = ROOT / "data/processed/bitbrains_saturation_ratios_1139_v1.npz"
LABEL_PATH = ROOT / "data/processed/bitbrains_saturation_labels_1139_v1.npz"

CHECKPOINT_DIR = ROOT / "checkpoints/saturation_xgboost_1139"
METRICS_DIR = ROOT / "results/metrics"
PRED_DIR = ROOT / "results/predictions"

for path in [CHECKPOINT_DIR, METRICS_DIR, PRED_DIR]:
    path.mkdir(parents=True, exist_ok=True)

SEED = 42
LOOKBACK = 12
HORIZONS = [3, 6]
NEGATIVE_RATIO = 20
N_ESTIMATORS = 400
TRAIN_STRIDE = 3

rng = np.random.default_rng(SEED)

# --------------------------------------------------
# Load data
# --------------------------------------------------

d = np.load(DATA_PATH, allow_pickle=True)
X = d["data"]
vm_ids = d["vm_ids"].astype(str)
feature_names = [str(v) for v in d["feature_names"]]

r = np.load(RATIO_PATH, allow_pickle=True)
cpu_ratio = r["cpu_ratio"]
memory_ratio = r["memory_ratio"]

labels_file = np.load(LABEL_PATH, allow_pickle=True)

with open(ROOT / "results/cross_vm_split_1139_v3.json") as f:
    config = json.load(f)

train_indices = config["train_indices"]
val_indices = config["validation_indices"]
test_indices = config["test_indices"]

assert X.shape == (1139, 8640, 9)
assert cpu_ratio.shape == (1139, 8640)
assert memory_ratio.shape == (1139, 8640)

# --------------------------------------------------
# Create feature array
#
# 9 original features
# 1 CPU capacity utilisation ratio
# 1 memory capacity utilisation ratio
# 2 availability indicators
#
# Total = 13 features
# --------------------------------------------------

print("=" * 70)
print("CPU SATURATION EARLY-WARNING CLASSIFIER")
print("=" * 70)

print("Preparing 13 input features...")

F = np.empty(
    (len(vm_ids), X.shape[1], 13),
    dtype=np.float32,
)

F[:, :, :9] = X

# Log transformation for skewed nonnegative raw features.
for j in [0, 1, 6, 7, 8]:
    F[:, :, j] = np.log1p(
        np.maximum(F[:, :, j], 0)
    )

# Disk and network features were already log1p transformed
# during the original preprocessing; do not transform again.

cpu_available = np.isfinite(cpu_ratio)
memory_available = np.isfinite(memory_ratio)

F[:, :, 9] = np.log1p(
    np.maximum(np.nan_to_num(cpu_ratio, nan=0.0), 0)
)

F[:, :, 10] = np.log1p(
    np.maximum(np.nan_to_num(memory_ratio, nan=0.0), 0)
)

F[:, :, 11] = cpu_available.astype(np.float32)
F[:, :, 12] = memory_available.astype(np.float32)

# --------------------------------------------------
# Fit robust feature scaling using training VMs only
# --------------------------------------------------

print("Fitting training-only feature scaling...")

feature_medians = np.zeros(13, dtype=np.float32)
feature_scales = np.ones(13, dtype=np.float32)

for j in range(11):
    values = F[train_indices, :6048, j].reshape(-1)
    values = values[np.isfinite(values)]

    median = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float(q75 - q25)

    if scale < 1e-6:
        scale = float(np.std(values))

    if scale < 1e-6:
        scale = 1.0

    feature_medians[j] = median
    feature_scales[j] = scale

    # Impute missing observations using the training median.
    feature = F[:, :, j]
    missing = ~np.isfinite(feature)
    feature[missing] = median

    F[:, :, j] = (
        feature - median
    ) / scale

# Availability flags remain binary.
F[:, :, 11] = np.nan_to_num(F[:, :, 11])
F[:, :, 12] = np.nan_to_num(F[:, :, 12])

print("Feature array:", F.shape)
print("Memory footprint:", round(F.nbytes / 1e9, 2), "GB")

# --------------------------------------------------
# Feature extraction
#
# 12 lags x 13 variables = 156
# 6 summary statistics x 13 = 78
# Total = 234
# --------------------------------------------------

def make_feature_vector(histories):

    flattened = histories.reshape(
        len(histories), -1
    )

    means = histories.mean(axis=1)
    stds = histories.std(axis=1)
    mins = histories.min(axis=1)
    maxs = histories.max(axis=1)

    latest = histories[:, -1, :]
    change = histories[:, -1, :] - histories[:, 0, :]

    return np.concatenate(
        [
            flattened,
            means,
            stds,
            mins,
            maxs,
            latest,
            change,
        ],
        axis=1,
    ).astype(np.float32, copy=False)


offsets = np.arange(-LOOKBACK + 1, 1)


def extract_features(vm_indices, origins):

    vm_indices = np.asarray(vm_indices, dtype=np.int64)
    origins = np.asarray(origins, dtype=np.int64)

    history_indices = (
        origins[:, None] + offsets[None, :]
    )

    histories = F[
        vm_indices[:, None],
        history_indices,
        :
    ]

    if not np.isfinite(histories).all():
        raise RuntimeError("Non-finite model input encountered.")

    features = make_feature_vector(histories)

    # Simple trend baselines from the actual CPU utilisation ratio.
    ratio_history = cpu_ratio[
        vm_indices[:, None],
        history_indices
    ].astype(np.float64)

    last_ratio = cpu_ratio[
        vm_indices, origins
    ].astype(np.float64)

    # Recent peak, ignoring missing historical ratio observations.
    recent_peak = np.nanmax(
        np.where(
            np.isfinite(ratio_history),
            ratio_history,
            np.nan
        ),
        axis=1,
    )

    # Linear least-squares slope over valid historical observations.
    time_axis = np.broadcast_to(
        np.arange(LOOKBACK, dtype=np.float64),
        ratio_history.shape
    )

    valid = np.isfinite(ratio_history)
    n = valid.sum(axis=1)

    sum_x = np.where(valid, time_axis, 0).sum(axis=1)
    sum_y = np.where(valid, ratio_history, 0).sum(axis=1)
    sum_x2 = np.where(valid, time_axis ** 2, 0).sum(axis=1)
    sum_xy = np.where(valid, time_axis * ratio_history, 0).sum(axis=1)

    denominator = n * sum_x2 - sum_x ** 2

    slope = np.divide(
        n * sum_xy - sum_x * sum_y,
        denominator,
        out=np.zeros(len(origins), dtype=np.float64),
        where=denominator > 1e-12,
    )

    return features, last_ratio, recent_peak, slope


# --------------------------------------------------
# Load samples from the saved label archive
# --------------------------------------------------

def load_split(split, horizon):
    key = f"{split}_{horizon * 5}m"

    vm_idx = labels_file[f"{key}_vm_index"].astype(np.int64)
    origins = labels_file[f"{key}_origin"].astype(np.int64)
    y = labels_file[f"{key}_label"].astype(np.uint8)

    return vm_idx, origins, y


def downsample_training(vm_idx, origins, y):

    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)

    if len(positive) == 0:
        raise RuntimeError("No positive training observations.")

    selected_negative_count = min(
        len(negative),
        len(positive) * NEGATIVE_RATIO,
    )

    selected_negative = rng.choice(
        negative,
        size=selected_negative_count,
        replace=False,
    )

    selected = np.concatenate([
        positive,
        selected_negative,
    ])

    rng.shuffle(selected)

    return (
        vm_idx[selected],
        origins[selected],
        y[selected],
    )


# --------------------------------------------------
# Classification metrics
# --------------------------------------------------

def best_f1_threshold(y, probability):

    precision, recall, thresholds = precision_recall_curve(
        y, probability
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    if len(thresholds) == 0:
        return 0.5

    best = int(np.argmax(f1))

    return float(thresholds[best])


def classification_metrics(y, probability, threshold, vm_indices):

    prediction = (
        probability >= threshold
    ).astype(np.uint8)

    precision = precision_score(
        y, prediction, zero_division=0
    )

    recall = recall_score(
        y, prediction, zero_division=0
    )

    f1 = f1_score(
        y, prediction, zero_division=0
    )

    ap = average_precision_score(y, probability)

    roc = roc_auc_score(y, probability)

    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    n_vms = len(np.unique(vm_indices))
    vm_days = n_vms * 9.0

    false_alarms_per_vm_day = fp / vm_days

    return {
        "samples": len(y),
        "positive_samples": int(y.sum()),
        "prevalence_pct": float(100 * y.mean()),
        "PR_AUC": float(ap),
        "ROC_AUC": float(roc),
        "threshold": threshold,
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "false_alarms_per_VM_day": float(
            false_alarms_per_vm_day
        ),
    }


# --------------------------------------------------
# Simple operational baselines
# --------------------------------------------------

def choose_recent_peak_threshold(y, recent_peak):

    candidates = [
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.79
    ]

    results = []

    for threshold in candidates:

        pred = (recent_peak >= threshold).astype(np.uint8)

        f1 = f1_score(
            y, pred, zero_division=0
        )

        results.append((f1, threshold))

    return max(results)[1]


def evaluate_baselines(y, last_ratio, recent_peak, slope,
                       horizon, vm_indices):

    # Baseline 1: recently observed CPU usage crossed a warning threshold.
    best_recent_threshold = choose_recent_peak_threshold(
        y, recent_peak
    )

    recent_probability = (
        recent_peak >= best_recent_threshold
    ).astype(float)

    # Baseline 2: linear trend predicts 80% utilisation by horizon.
    projected_ratio = last_ratio + horizon * slope

    trend_probability = (
        projected_ratio >= 0.80
    ).astype(float)

    recent_result = classification_metrics(
        y,
        recent_probability,
        0.5,
        vm_indices,
    )

    trend_result = classification_metrics(
        y,
        trend_probability,
        0.5,
        vm_indices,
    )

    recent_result["model"] = "recent_peak_threshold"
    recent_result["selected_ratio_threshold"] = best_recent_threshold

    trend_result["model"] = "linear_trend_projection"
    trend_result["selected_ratio_threshold"] = 0.80

    return recent_result, trend_result


# --------------------------------------------------
# Train separate 15-min and 30-min classifiers
# --------------------------------------------------

metrics_rows = []
prediction_archive = {}
feature_importance_rows = []

overall_start = time.time()

for horizon in HORIZONS:

    horizon_minutes = horizon * 5

    print("\n" + "=" * 70)
    print(f"XGBOOST CLASSIFIER — {horizon_minutes} MINUTE WARNING")
    print("=" * 70)

    # Training set: all positives, 20x negatives.
    train_vm, train_origins, train_y_full = load_split(
        "train", horizon
    )

    train_vm, train_origins, train_y = downsample_training(
        train_vm, train_origins, train_y_full
    )

    print(
        f"Training samples: {len(train_y):,} | "
        f"positive: {train_y.sum():,} | "
        f"negative: {(train_y == 0).sum():,}"
    )

    print("Extracting training features...")
    train_X, _, _, _ = extract_features(
        train_vm, train_origins
    )

    # Natural validation distribution.
    val_vm, val_origins, val_y = load_split(
        "validation", horizon
    )

    print("Validation samples:", len(val_y))
    print("Extracting validation features...")

    val_X, val_last, val_peak, val_slope = extract_features(
        val_vm, val_origins
    )

    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=10.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        early_stopping_rounds=30,
        tree_method="hist",
        max_bin=128,
        n_jobs=4,
        random_state=SEED + horizon,
        verbosity=0,
    )

    print("Training XGBoost...")

    training_start = time.time()

    model.fit(
        train_X,
        train_y,
        eval_set=[(val_X, val_y)],
        verbose=False,
    )

    training_seconds = time.time() - training_start

    print(
        "Best iteration:",
        model.best_iteration + 1
    )

    print(
        "Training seconds:",
        round(training_seconds, 2)
    )

    val_probability = model.predict_proba(
        val_X
    )[:, 1]

    # Threshold selected only on validation.
    chosen_threshold = best_f1_threshold(
        val_y, val_probability
    )

    val_result = classification_metrics(
        val_y,
        val_probability,
        chosen_threshold,
        val_vm,
    )

    val_result.update({
        "split": "validation",
        "horizon_minutes": horizon_minutes,
        "model": "xgboost",
        "best_iteration": model.best_iteration + 1,
        "training_seconds": training_seconds,
    })

    metrics_rows.append(val_result)

    print(
        f"VALIDATION | PR-AUC={val_result['PR_AUC']:.5f} | "
        f"Precision={val_result['precision']:.4f} | "
        f"Recall={val_result['recall']:.4f} | "
        f"F1={val_result['F1']:.4f} | "
        f"Threshold={chosen_threshold:.6f}"
    )

    # Statistical/rule baselines selected/evaluated on validation.
    recent_result, trend_result = evaluate_baselines(
        val_y,
        val_last,
        val_peak,
        val_slope,
        horizon,
        val_vm,
    )

    for result in [recent_result, trend_result]:
        result.update({
            "split": "validation",
            "horizon_minutes": horizon_minutes,
        })
        metrics_rows.append(result)

    # Save trained model.
    model_path = (
        CHECKPOINT_DIR / f"xgboost_cpu_warning_{horizon_minutes}m.json"
    )

    model.save_model(model_path)

    # Feature importance.
    for i, importance in enumerate(model.feature_importances_):
        feature_importance_rows.append({
            "horizon_minutes": horizon_minutes,
            "feature_index": i,
            "importance": float(importance),
        })

    # Release large training arrays before loading test data.
    del train_X, train_y, train_y_full
    del train_vm, train_origins
    gc.collect()

    # --------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------

    test_vm, test_origins, test_y = load_split(
        "test", horizon
    )

    print("\nTest samples:", len(test_y))
    print("Extracting test features...")

    test_X, test_last, test_peak, test_slope = extract_features(
        test_vm, test_origins
    )

    test_probability = model.predict_proba(
        test_X
    )[:, 1]

    # Use the validation-selected threshold unchanged.
    test_result = classification_metrics(
        test_y,
        test_probability,
        chosen_threshold,
        test_vm,
    )

    test_result.update({
        "split": "test",
        "horizon_minutes": horizon_minutes,
        "model": "xgboost",
        "best_iteration": model.best_iteration + 1,
        "training_seconds": training_seconds,
    })

    metrics_rows.append(test_result)

    print(
        f"TEST | PR-AUC={test_result['PR_AUC']:.5f} | "
        f"Precision={test_result['precision']:.4f} | "
        f"Recall={test_result['recall']:.4f} | "
        f"F1={test_result['F1']:.4f} | "
        f"False alarms/VM-day="
        f"{test_result['false_alarms_per_VM_day']:.3f}"
    )

    # Baseline thresholds/rules are retained from validation.
    recent_threshold = recent_result["selected_ratio_threshold"]

    test_recent_probability = (
        test_peak >= recent_threshold
    ).astype(float)

    test_trend_probability = (
        test_last + horizon * test_slope >= 0.80
    ).astype(float)

    test_recent_result = classification_metrics(
        test_y,
        test_recent_probability,
        0.5,
        test_vm,
    )

    test_recent_result.update({
        "split": "test",
        "horizon_minutes": horizon_minutes,
        "model": "recent_peak_threshold",
        "selected_ratio_threshold": recent_threshold,
    })

    test_trend_result = classification_metrics(
        test_y,
        test_trend_probability,
        0.5,
        test_vm,
    )

    test_trend_result.update({
        "split": "test",
        "horizon_minutes": horizon_minutes,
        "model": "linear_trend_projection",
        "selected_ratio_threshold": 0.80,
    })

    metrics_rows.extend([
        test_recent_result,
        test_trend_result,
    ])

    print(
        f"Recent threshold baseline PR-AUC="
        f"{test_recent_result['PR_AUC']:.5f} | "
        f"F1={test_recent_result['F1']:.4f}"
    )

    print(
        f"Linear trend baseline PR-AUC="
        f"{test_trend_result['PR_AUC']:.5f} | "
        f"F1={test_trend_result['F1']:.4f}"
    )

    prediction_archive[f"test_{horizon_minutes}m_y"] = test_y
    prediction_archive[f"test_{horizon_minutes}m_probability"] = test_probability
    prediction_archive[f"test_{horizon_minutes}m_vm_index"] = test_vm
    prediction_archive[f"test_{horizon_minutes}m_origin"] = test_origins

    prediction_archive[f"validation_{horizon_minutes}m_y"] = val_y
    prediction_archive[f"validation_{horizon_minutes}m_probability"] = val_probability
    prediction_archive[f"validation_{horizon_minutes}m_vm_index"] = val_vm
    prediction_archive[f"validation_{horizon_minutes}m_origin"] = val_origins

    del val_X, test_X
    del test_vm, test_origins
    del val_vm, val_origins
    del test_probability, val_probability
    del model
    gc.collect()

# --------------------------------------------------
# Save results
# --------------------------------------------------

metrics_df = pd.DataFrame(metrics_rows)
importance_df = pd.DataFrame(feature_importance_rows)

metrics_path = (
    METRICS_DIR / "saturation_xgboost_metrics_1139_v1.csv"
)

importance_path = (
    METRICS_DIR / "saturation_xgboost_feature_importance_1139_v1.csv"
)

prediction_path = (
    PRED_DIR / "saturation_xgboost_predictions_1139_v1.npz"
)

metrics_df.to_csv(metrics_path, index=False)
importance_df.to_csv(importance_path, index=False)

np.savez_compressed(
    prediction_path,
    **prediction_archive,
)

print("\n" + "=" * 70)
print("SATURATION XGBOOST RESULTS")
print("=" * 70)

display_cols = [
    "split",
    "horizon_minutes",
    "model",
    "positive_samples",
    "PR_AUC",
    "ROC_AUC",
    "precision",
    "recall",
    "F1",
    "false_alarms_per_VM_day",
]

print(
    metrics_df[
        [c for c in display_cols if c in metrics_df.columns]
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.5f}",
    )
)

print("\nMetrics:", metrics_path)
print("Feature importances:", importance_path)
print("Predictions:", prediction_path)

print("\nTotal runtime:", round(time.time() - overall_start, 2), "seconds")
print("\nCPU SATURATION CLASSIFICATION EXPERIMENT COMPLETE")
