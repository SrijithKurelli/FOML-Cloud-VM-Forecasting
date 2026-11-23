"""Historical-context ablation for six-feature memory-demand TCN.

Compares 30-minute, 1-hour and 2-hour histories while holding the
six-usage-feature input set, memory-only target, TCN architecture, optimizer,
training schedule, validation policy, held-out VMs and target windows fixed.

This first-stage screen uses seed 42 for each context length. The paired
bootstrap resamples held-out VMs and applies Bonferroni correction to the
six pre-specified comparisons (two alternative contexts x three horizons).
Because this is a single-seed screen, its intervals quantify VM-level
variation, not training-initialization variation. A promising context should
be confirmed with multiple training seeds.

Run from the repository root:
    python src/models/train_memory_context_ablation_1139.py --self-test
    python src/models/train_memory_context_ablation_1139.py
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import train_memory_feature_ablation_1139 as ablation


ROOT = Path.cwd()
METRICS_DIR = ROOT / "results/metrics"
REFERENCE_TCN_METRICS_PATH = (
    ROOT / "results/metrics/cross_vm_tcn_per_vm_metrics_1139_v3.csv"
)

FEATURE_SET_NAME = "all_usage_features"
SELECTED_FEATURES = ablation.FEATURE_SETS[FEATURE_SET_NAME]
CONTEXT_STEPS = (6, 12, 24)
CONTEXT_MINUTES = {6: 30, 12: 60, 24: 120}
REFERENCE_CONTEXT_STEPS = 12
SEED = 42
HORIZONS_MINUTES = (15, 30, 60)
BOOTSTRAP_REPETITIONS = 50_000
BOOTSTRAP_SEED = 20261124
BOOTSTRAP_CHUNK_SIZE = 500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare historical context lengths for memory TCN."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic pairing/bootstrap tests without project data.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=ablation.MAX_EPOCHS,
        help=f"Maximum epochs per context length (default: {ablation.MAX_EPOCHS}).",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=BOOTSTRAP_REPETITIONS,
        help=f"VM bootstrap repetitions (default: {BOOTSTRAP_REPETITIONS}).",
    )
    return parser.parse_args()


def hierarchical_vm_bootstrap(
    differences: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
    family_size: int,
) -> tuple[float, float]:
    """Bonferroni-adjusted percentile interval for paired VM differences."""
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError("Expected a one-dimensional paired VM difference array.")
    if not np.isfinite(differences).all():
        raise ValueError("Bootstrap input contains non-finite values.")
    if n_bootstrap < 1000:
        raise ValueError("Use at least 1,000 bootstrap repetitions.")
    if family_size < 1:
        raise ValueError("family_size must be positive.")

    rng = np.random.default_rng(random_seed)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, BOOTSTRAP_CHUNK_SIZE):
        stop = min(start + BOOTSTRAP_CHUNK_SIZE, n_bootstrap)
        indices = rng.integers(
            0, len(differences), size=(stop - start, len(differences))
        )
        samples[start:stop] = differences[indices].mean(axis=1)

    tail = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        samples, [100.0 * tail, 100.0 * (1.0 - tail)]
    )
    return float(lower), float(upper)


def self_test() -> None:
    synthetic = np.array(
        [0.010, 0.012, 0.009, 0.011, 0.008, 0.013, 0.010, 0.009],
        dtype=np.float64,
    )
    lower, upper = hierarchical_vm_bootstrap(
        synthetic,
        n_bootstrap=2000,
        random_seed=123,
        family_size=6,
    )
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise AssertionError("Bootstrap interval is invalid.")
    if lower <= 0:
        raise AssertionError("Positive synthetic paired effect lost its sign.")

    if tuple(sorted(CONTEXT_STEPS)) != CONTEXT_STEPS:
        raise AssertionError("Context lengths must be strictly increasing.")
    if CONTEXT_STEPS[1] != REFERENCE_CONTEXT_STEPS:
        raise AssertionError("The one-hour reference context must be included.")

    print("PASS context-length configuration")
    print("PASS paired VM bootstrap")
    print("PASS Bonferroni interval construction")
    print("Memory context-ablation self-test: PASSED")


def validate_reference_alignment(per_vm: pd.DataFrame) -> None:
    """Check target rows, sample counts and EWMA values against reference."""
    if not REFERENCE_TCN_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Missing committed TCN reference: {REFERENCE_TCN_METRICS_PATH}"
        )

    reference = pd.read_csv(
        REFERENCE_TCN_METRICS_PATH,
        dtype={"vm_id": str},
    )
    reference = reference[
        (reference["split"] == "test")
        & (reference["target"] == ablation.MEMORY_FEATURE_NAME)
        & (reference["horizon_minutes"].isin(HORIZONS_MINUTES))
    ].copy()

    if reference.duplicated(["horizon_minutes", "vm_id"]).any():
        raise ValueError("Reference TCN metrics contain duplicate test keys.")
    if len(reference) != 171 * len(HORIZONS_MINUTES):
        raise ValueError(
            f"Expected 513 reference rows, found {len(reference)}."
        )

    reference = reference.set_index(
        ["horizon_minutes", "vm_id"]
    ).sort_index()

    for context in CONTEXT_STEPS:
        current = per_vm[per_vm["context_steps"] == context].set_index(
            ["horizon_minutes", "vm_id"]
        ).sort_index()

        if not current.index.equals(reference.index):
            raise ValueError(
                f"{context}-step context changed the held-out VM/horizon keys."
            )
        if not np.array_equal(
            current["samples"].to_numpy(dtype=np.int64),
            reference["samples"].to_numpy(dtype=np.int64),
        ):
            raise ValueError(
                f"{context}-step context changed target sample counts."
            )

        current_ewma = current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
        reference_ewma = reference["baseline_MAE"].to_numpy(dtype=np.float64)
        if not np.allclose(
            current_ewma, reference_ewma, rtol=1e-5, atol=1e-6
        ):
            max_diff = float(np.max(np.abs(current_ewma - reference_ewma)))
            raise ValueError(
                f"{context}-step EWMA reference mismatch; "
                f"maximum absolute difference={max_diff:.8g}."
            )

    print(
        "Reference alignment check: PASSED — all context lengths use the "
        "same 171 test VMs, target counts, horizons and EWMA baseline."
    )


def build_summary(per_vm: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_vm.groupby(["context_steps", "horizon_minutes"], as_index=False)
        .agg(
            context_minutes=("context_minutes", "first"),
            test_vms=("vm_id", "nunique"),
            pooled_samples=("samples", "sum"),
            macro_VM_MAE_GB=("MAE_GB", "mean"),
            macro_VM_RMSE_GB=("RMSE_GB", "mean"),
            macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
            VMs_better_than_EWMA_pct=(
                "model_beats_EWMA",
                lambda values: 100.0 * float(np.mean(values)),
            ),
        )
    )
    summary["macro_MAE_improvement_vs_EWMA_pct"] = (
        100.0
        * (summary["macro_EWMA_MAE_GB"] - summary["macro_VM_MAE_GB"])
        / summary["macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )
    return summary


def run_context_comparisons(
    per_vm: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    """Compare 30m and 120m contexts against the 60m reference context."""
    comparisons = (6, 24)
    family_size = len(comparisons) * len(HORIZONS_MINUTES)
    rows: list[dict[str, Any]] = []

    for horizon in HORIZONS_MINUTES:
        horizon_data = per_vm[
            per_vm["horizon_minutes"] == horizon
        ]
        pivot = horizon_data.pivot(
            index="vm_id",
            columns="context_steps",
            values="MAE_GB",
        ).sort_index()

        if set(pivot.columns) != set(CONTEXT_STEPS):
            raise ValueError(
                f"Context result columns mismatch at {horizon}m: "
                f"{list(pivot.columns)}"
            )
        if len(pivot) != 171 or pivot.isna().any().any():
            raise ValueError(
                f"Expected complete results for 171 VMs at {horizon}m."
            )

        for alternative in comparisons:
            reference_mae = pivot[REFERENCE_CONTEXT_STEPS].to_numpy(
                dtype=np.float64
            )
            alternative_mae = pivot[alternative].to_numpy(dtype=np.float64)

            # Positive reduction means the alternative history is better.
            differences = reference_mae - alternative_mae
            lower, upper = hierarchical_vm_bootstrap(
                differences,
                n_bootstrap=n_bootstrap,
                random_seed=BOOTSTRAP_SEED + horizon + alternative,
                family_size=family_size,
            )
            mean_reduction = float(differences.mean())
            reference_mean = float(reference_mae.mean())

            if lower > 0:
                direction = "alternative_context_better"
            elif upper < 0:
                direction = "one_hour_context_better"
            else:
                direction = "no_clear_VM_level_difference"

            rows.append(
                {
                    "comparison": (
                        f"{CONTEXT_MINUTES[alternative]}m_vs_"
                        f"{CONTEXT_MINUTES[REFERENCE_CONTEXT_STEPS]}m"
                    ),
                    "alternative_context_minutes": CONTEXT_MINUTES[alternative],
                    "reference_context_minutes": CONTEXT_MINUTES[
                        REFERENCE_CONTEXT_STEPS
                    ],
                    "horizon_minutes": horizon,
                    "test_vms": len(differences),
                    "bootstrap_repetitions": n_bootstrap,
                    "family_comparisons": family_size,
                    "reference_macro_VM_MAE_GB": reference_mean,
                    "alternative_macro_VM_MAE_GB": float(alternative_mae.mean()),
                    "alternative_absolute_MAE_reduction_GB": mean_reduction,
                    "alternative_improvement_vs_one_hour_pct": (
                        100.0 * mean_reduction / reference_mean
                        if reference_mean > 1e-12 else np.nan
                    ),
                    "VMs_where_alternative_is_better_pct": float(
                        100.0 * np.mean(differences > 0)
                    ),
                    "bonferroni_CI_lower_reduction_GB": lower,
                    "bonferroni_CI_upper_reduction_GB": upper,
                    "significant_after_correction": bool(
                        lower > 0 or upper < 0
                    ),
                    "significance_direction": direction,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.epochs < 1 or args.epochs > 100:
        raise ValueError("--epochs must be between 1 and 100.")
    if args.bootstrap_reps < 1000:
        raise ValueError("--bootstrap-reps must be at least 1,000.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ablation.seed_everything(SEED)
    data = ablation.load_project_data()

    print("=" * 78)
    print("MEMORY TCN — HISTORICAL CONTEXT-LENGTH ABLATION")
    print("=" * 78)
    print("Feature set: six usage features (CPU, memory, disk and network)")
    print("Prediction target: memory_usage_gb only")
    print("Context lengths:", {
        steps: CONTEXT_MINUTES[steps] for steps in CONTEXT_STEPS
    })
    print("Training seed:", SEED)
    print("Train / validation / test VMs: 797 / 171 / 171")
    print("Horizons (minutes):", list(HORIZONS_MINUTES))
    print("TCN architecture and optimizer: unchanged")
    print("Only the historical input length changes.")
    print(
        "Inference: VM-level paired bootstrap; Bonferroni correction "
        f"across {len(CONTEXT_STEPS[:-1]) * len(HORIZONS_MINUTES)} contrasts."
    )
    print(
        "This is a single-seed context screen; initialization variability "
        "will require multi-seed confirmation."
    )

    all_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []

    previous_lookback = ablation.LOOKBACK
    previous_seed = ablation.SEED
    previous_checkpoint_dir = ablation.CHECKPOINT_DIR

    try:
        for context in CONTEXT_STEPS:
            print("\n" + "#" * 78)
            print(
                f"TRAINING CONTEXT: {CONTEXT_MINUTES[context]} MINUTES "
                f"({context} STEPS)"
            )
            print("#" * 78)

            # Reuse the audited TCN training/evaluation implementation.
            # Only lookback length and checkpoint destination change.
            ablation.LOOKBACK = context
            ablation.SEED = SEED
            ablation.CHECKPOINT_DIR = (
                ROOT / f"checkpoints/memory_context_ablation_{context}_steps"
            )

            model, training_summary = ablation.train_one_feature_set(
                FEATURE_SET_NAME,
                SELECTED_FEATURES,
                data,
                args.epochs,
            )
            training_summary["context_steps"] = context
            training_summary["context_minutes"] = CONTEXT_MINUTES[context]
            training_rows.append(training_summary)

            rows = ablation.evaluate_one_feature_set(
                FEATURE_SET_NAME,
                SELECTED_FEATURES,
                model,
                data,
            )
            for row in rows:
                row["context_steps"] = context
                row["context_minutes"] = CONTEXT_MINUTES[context]
                row["seed"] = SEED
                row["model_beats_EWMA"] = row["MAE_GB"] < row["EWMA_MAE_GB"]
            all_rows.extend(rows)

            del model
            ablation.gc.collect()
    finally:
        ablation.LOOKBACK = previous_lookback
        ablation.SEED = previous_seed
        ablation.CHECKPOINT_DIR = previous_checkpoint_dir

    per_vm = pd.DataFrame(all_rows)
    expected_rows = len(CONTEXT_STEPS) * 171 * len(HORIZONS_MINUTES)
    if len(per_vm) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} per-VM result rows, got {len(per_vm)}."
        )
    if per_vm.duplicated(
        ["context_steps", "horizon_minutes", "vm_id"]
    ).any():
        raise RuntimeError("Duplicate context/VM/horizon rows detected.")
    if not np.isfinite(
        per_vm[["MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy()
    ).all():
        raise RuntimeError("Evaluation metrics contain non-finite values.")

    counts = per_vm.pivot(
        index=["horizon_minutes", "vm_id"],
        columns="context_steps",
        values="samples",
    )
    if counts.isna().any().any() or not (counts.nunique(axis=1) == 1).all():
        raise RuntimeError(
            "Historical contexts were evaluated on different target windows."
        )

    validate_reference_alignment(per_vm)

    summary = build_summary(per_vm)
    bootstrap = run_context_comparisons(per_vm, args.bootstrap_reps)
    training = pd.DataFrame(training_rows)

    per_vm_path = METRICS_DIR / "memory_context_ablation_per_vm_1139_v1.csv"
    summary_path = METRICS_DIR / "memory_context_ablation_summary_1139_v1.csv"
    training_path = METRICS_DIR / "memory_context_ablation_training_1139_v1.csv"
    bootstrap_path = METRICS_DIR / "memory_context_ablation_bootstrap_1139_v1.csv"
    config_path = METRICS_DIR / "memory_context_ablation_config_1139_v1.json"

    per_vm.to_csv(per_vm_path, index=False)
    summary.to_csv(summary_path, index=False)
    training.to_csv(training_path, index=False)
    bootstrap.to_csv(bootstrap_path, index=False)

    checksum_path = METRICS_DIR / "experiment_dataset_sha256.txt"
    dataset_checksum = (
        checksum_path.read_text(encoding="utf-8").strip()
        if checksum_path.exists() else "not_recorded"
    )
    config = {
        "experiment": "memory_tcn_historical_context_ablation",
        "feature_set": FEATURE_SET_NAME,
        "input_features": [
            data["feature_names"][index] for index in SELECTED_FEATURES
        ],
        "target": ablation.MEMORY_FEATURE_NAME,
        "context_steps": list(CONTEXT_STEPS),
        "context_minutes": [CONTEXT_MINUTES[v] for v in CONTEXT_STEPS],
        "reference_context_steps": REFERENCE_CONTEXT_STEPS,
        "training_seed": SEED,
        "epochs_max": args.epochs,
        "bootstrap_repetitions": args.bootstrap_reps,
        "bootstrap_unit": "held_out_VM",
        "family_wise_error_rate": 0.05,
        "bonferroni_comparisons": 2 * len(HORIZONS_MINUTES),
        "horizons_minutes": list(HORIZONS_MINUTES),
        "train_validation_test_vms": [797, 171, 171],
        "lookback_changes_only": True,
        "dataset_archive_sha256": dataset_checksum,
        "interpretation": (
            "Positive MAE reduction means the alternative context length "
            "has lower macro-VM MAE than the one-hour context. This is a "
            "single-seed screen; intervals quantify VM sampling variation "
            "and do not capture training-seed variation."
        ),
    }
    config_path.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    archive_path = METRICS_DIR / "memory_context_ablation_results_1139_v1.zip"
    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (
            per_vm_path,
            summary_path,
            training_path,
            bootstrap_path,
            config_path,
        ):
            archive.write(path, arcname=path.name)

    print("\n" + "=" * 78)
    print("MEMORY TCN — RESULTS BY HISTORICAL CONTEXT")
    print("=" * 78)
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\n" + "=" * 78)
    print("PAIRED VM-LEVEL BOOTSTRAP — CONTEXT VS ONE-HOUR REFERENCE")
    print("=" * 78)
    for row in bootstrap.to_dict(orient="records"):
        print(
            f"{row['alternative_context_minutes']:3d}m context vs "
            f"{row['reference_context_minutes']:3d}m | "
            f"{row['horizon_minutes']:2d}m horizon | "
            f"MAE reduction={row['alternative_absolute_MAE_reduction_GB']:+.5f} GB | "
            f"corrected CI=[{row['bonferroni_CI_lower_reduction_GB']:+.5f}, "
            f"{row['bonferroni_CI_upper_reduction_GB']:+.5f}] GB | "
            f"alternative wins={row['VMs_where_alternative_is_better_pct']:.1f}%"
        )

    print("\nSaved result files:")
    for path in (
        per_vm_path,
        summary_path,
        training_path,
        bootstrap_path,
        config_path,
        archive_path,
    ):
        print(path)
    print(
        "\nThe context comparison uses the same test VMs and target windows. "
        "This is a seed-42 screen; the selected context must be validated "
        "across multiple seeds before a robustness claim."
    )


if __name__ == "__main__":
    main()
