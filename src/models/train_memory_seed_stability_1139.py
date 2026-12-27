"""Multi-seed robustness study for memory-demand TCN forecasting.

This experiment follows the significant short-horizon feature-ablation result:
train the six-usage-feature TCN (CPU, memory, disk, and network history) with
multiple random seeds, keeping the dataset, VM split, target, model, optimizer,
training schedule, validation rule, and held-out test windows fixed.

The primary uncertainty analysis is a two-way (seed x VM) paired bootstrap
against the same EWMA baseline. This extends the earlier VM-only bootstrap by
also representing variation across model initializations.

Run from the repository root:
    python src/models/train_memory_seed_stability_1139.py --self-test
    python src/models/train_memory_seed_stability_1139.py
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
HORIZONS_MINUTES = (15, 30, 60)
DEFAULT_SEEDS = (7, 21, 42, 84, 123, 2026)
BOOTSTRAP_SEED = 20261123
BOOTSTRAP_CHUNK_SIZE = 250


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate memory TCN robustness across training seeds with "
            "a paired hierarchical VM/seed bootstrap."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic bootstrap tests without project data.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated distinct integer seeds (default: six seeds).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=ablation.MAX_EPOCHS,
        help=f"Maximum epochs per seed (default: {ablation.MAX_EPOCHS}).",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=ablation.N_BOOTSTRAP,
        help=f"Hierarchical bootstrap repetitions (default: {ablation.N_BOOTSTRAP}).",
    )
    return parser.parse_args()


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be comma-separated integers.") from exc

    if len(seeds) < 5:
        raise ValueError(
            "Use at least five distinct seeds for a meaningful "
            "initialization-robustness analysis."
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds contains duplicate values.")
    if any(seed < 0 for seed in seeds):
        raise ValueError("Random seeds must be non-negative.")
    return seeds


def hierarchical_bootstrap(
    paired_differences: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
) -> tuple[float, float]:
    """Return Bonferroni-adjusted percentile bounds for a seed x VM matrix.

    Each replicate independently resamples training seeds and held-out VMs,
    retaining paired model-minus-EWMA differences within each sampled cell.
    """
    if paired_differences.ndim != 2:
        raise ValueError("Expected paired differences with shape [seeds, VMs].")
    n_seeds, n_vms = paired_differences.shape
    if n_seeds < 2 or n_vms < 2:
        raise ValueError("Hierarchical bootstrap needs multiple seeds and VMs.")
    if not np.isfinite(paired_differences).all():
        raise ValueError("Bootstrap input contains non-finite differences.")
    if n_bootstrap < 1000:
        raise ValueError("Use at least 1,000 bootstrap repetitions.")

    rng = np.random.default_rng(random_seed)
    bootstrap_means = np.empty(n_bootstrap, dtype=np.float64)

    for start in range(0, n_bootstrap, BOOTSTRAP_CHUNK_SIZE):
        stop = min(start + BOOTSTRAP_CHUNK_SIZE, n_bootstrap)
        chunk_size = stop - start
        sampled_seeds = rng.integers(
            0, n_seeds, size=(chunk_size, n_seeds), dtype=np.int16
        )
        sampled_vms = rng.integers(
            0, n_vms, size=(chunk_size, n_vms), dtype=np.int32
        )
        sampled = paired_differences[
            sampled_seeds[:, :, None],
            sampled_vms[:, None, :],
        ]
        bootstrap_means[start:stop] = sampled.mean(axis=(1, 2))

    # There are three pre-specified horizon-level claims. Use a two-sided
    # Bonferroni family-wise 95% interval across those three claims.
    family_size = len(HORIZONS_MINUTES)
    tail_probability = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        bootstrap_means,
        [
            100.0 * tail_probability,
            100.0 * (1.0 - tail_probability),
        ],
    )
    return float(lower), float(upper)


def self_test() -> None:
    seeds = parse_seeds("7,21,42,84,123,2026")
    if len(seeds) != 6:
        raise AssertionError("Seed parser returned an incorrect seed count.")

    # A constructed paired matrix has a known positive average effect.
    synthetic = np.array(
        [
            [0.010, 0.012, 0.008, 0.011, 0.009, 0.013, 0.007],
            [0.009, 0.011, 0.007, 0.010, 0.008, 0.012, 0.006],
            [0.011, 0.013, 0.009, 0.012, 0.010, 0.014, 0.008],
            [0.008, 0.010, 0.006, 0.009, 0.007, 0.011, 0.005],
            [0.010, 0.012, 0.008, 0.011, 0.009, 0.013, 0.007],
            [0.009, 0.011, 0.007, 0.010, 0.008, 0.012, 0.006],
        ],
        dtype=np.float64,
    )
    lower, upper = hierarchical_bootstrap(
        synthetic, n_bootstrap=2000, random_seed=1234
    )
    if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
        raise AssertionError("Hierarchical bootstrap returned invalid bounds.")
    if lower <= 0:
        raise AssertionError(
            "Synthetic positive paired effect should have a positive lower bound."
        )

    try:
        parse_seeds("1,1,2,3,4")
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate seeds were not rejected.")

    print("PASS seed-list validation")
    print("PASS paired hierarchical bootstrap")
    print("PASS duplicate-seed rejection")
    print("Memory TCN seed-stability self-test: PASSED")


def validate_against_reference(per_vm: pd.DataFrame) -> None:
    """Confirm every seed uses the original test VMs/windows and EWMA values."""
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
        raise ValueError("Reference TCN data contains duplicate VM/horizon rows.")
    if len(reference) != 171 * len(HORIZONS_MINUTES):
        raise ValueError(
            f"Expected 513 reference rows, found {len(reference)}."
        )

    reference = reference.set_index(
        ["horizon_minutes", "vm_id"]
    ).sort_index()

    for seed in sorted(per_vm["seed"].unique()):
        current = per_vm[per_vm["seed"] == seed].set_index(
            ["horizon_minutes", "vm_id"]
        ).sort_index()

        if not current.index.equals(reference.index):
            raise ValueError(
                f"Seed {seed}: test VM/horizon keys differ from the "
                "committed held-out test reference."
            )

        if not np.array_equal(
            current["samples"].to_numpy(dtype=np.int64),
            reference["samples"].to_numpy(dtype=np.int64),
        ):
            raise ValueError(
                f"Seed {seed}: test target sample counts changed."
            )

        current_ewma = current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
        reference_ewma = reference["baseline_MAE"].to_numpy(dtype=np.float64)
        if not np.allclose(
            current_ewma, reference_ewma, rtol=1e-5, atol=1e-6
        ):
            max_difference = float(np.max(np.abs(current_ewma - reference_ewma)))
            raise ValueError(
                f"Seed {seed}: EWMA values differ from the saved reference; "
                f"maximum absolute difference={max_difference:.8g}."
            )

    print(
        "Reference alignment check: PASSED — every seed matches the same "
        "171 test VMs, target counts, horizons, and EWMA baseline."
    )


def build_seed_summary(per_vm: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_vm.groupby(["seed", "horizon_minutes"], as_index=False)
        .agg(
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
    summary["improvement_vs_EWMA_pct"] = (
        100.0
        * (summary["macro_EWMA_MAE_GB"] - summary["macro_VM_MAE_GB"])
        / summary["macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )
    summary["seed_beats_EWMA"] = (
        summary["macro_VM_MAE_GB"] < summary["macro_EWMA_MAE_GB"]
    )
    return summary


def build_overall_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    return (
        seed_summary.groupby("horizon_minutes", as_index=False)
        .agg(
            training_seeds=("seed", "nunique"),
            mean_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "mean"),
            std_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "std"),
            min_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "min"),
            max_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "max"),
            mean_seed_macro_EWMA_MAE_GB=("macro_EWMA_MAE_GB", "mean"),
            mean_seed_improvement_vs_EWMA_pct=("improvement_vs_EWMA_pct", "mean"),
            seeds_beating_EWMA=("seed_beats_EWMA", "sum"),
            mean_VM_win_rate_pct=("VMs_better_than_EWMA_pct", "mean"),
        )
    )


def run_hierarchical_comparisons(
    per_vm: pd.DataFrame,
    seeds: list[int],
    n_bootstrap: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for horizon in HORIZONS_MINUTES:
        matrices: list[np.ndarray] = []
        expected_vm_ids: list[str] | None = None
        ewma_reference: np.ndarray | None = None

        for seed in seeds:
            current = per_vm[
                (per_vm["seed"] == seed)
                & (per_vm["horizon_minutes"] == horizon)
            ].sort_values("vm_id")

            vm_ids = current["vm_id"].astype(str).tolist()
            if len(vm_ids) != 171 or len(set(vm_ids)) != 171:
                raise ValueError(
                    f"Seed {seed}, {horizon}m: expected exactly 171 unique VMs."
                )

            if expected_vm_ids is None:
                expected_vm_ids = vm_ids
            elif vm_ids != expected_vm_ids:
                raise ValueError(
                    f"Seed {seed}, {horizon}m: VM ordering/identity changed."
                )

            ewma = current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
            if ewma_reference is None:
                ewma_reference = ewma
            elif not np.allclose(ewma, ewma_reference, rtol=1e-5, atol=1e-6):
                raise ValueError("EWMA baseline is not identical across seeds.")

            model = current["MAE_GB"].to_numpy(dtype=np.float64)
            # Positive values mean the TCN has lower MAE than EWMA.
            matrices.append(ewma - model)

        differences = np.stack(matrices, axis=0)
        lower, upper = hierarchical_bootstrap(
            differences,
            n_bootstrap=n_bootstrap,
            random_seed=BOOTSTRAP_SEED + horizon,
        )
        mean_reduction = float(differences.mean())
        baseline_mae = float(np.mean(ewma_reference))
        model_mae = float(np.mean(ewma_reference) - mean_reduction)

        if lower > 0:
            direction = "memory_TCN_better"
        elif upper < 0:
            direction = "EWMA_better"
        else:
            direction = "no_significant_difference"

        rows.append(
            {
                "comparison": "six_usage_feature_memory_TCN_vs_EWMA",
                "horizon_minutes": horizon,
                "training_seeds": len(seeds),
                "test_vms": differences.shape[1],
                "bootstrap_repetitions": n_bootstrap,
                "bootstrap_unit": "hierarchical_seed_and_VM",
                "family_comparisons": len(HORIZONS_MINUTES),
                "macro_EWMA_MAE_GB": baseline_mae,
                "mean_seed_macro_VM_MAE_GB": model_mae,
                "mean_MAE_reduction_GB": mean_reduction,
                "mean_MAE_improvement_pct": (
                    100.0 * mean_reduction / baseline_mae
                    if baseline_mae > 1e-12 else np.nan
                ),
                "bonferroni_CI_lower_reduction_GB": lower,
                "bonferroni_CI_upper_reduction_GB": upper,
                "significant_after_correction": bool(lower > 0 or upper < 0),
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

    seeds = parse_seeds(args.seeds)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    ablation.seed_everything(ablation.SEED)
    data = ablation.load_project_data()

    print("=" * 78)
    print("MEMORY TCN — MULTI-SEED ROBUSTNESS EXPERIMENT")
    print("=" * 78)
    print("Feature set:", FEATURE_SET_NAME)
    print(
        "Input features:",
        [data["feature_names"][index] for index in SELECTED_FEATURES],
    )
    print("Target:", ablation.MEMORY_FEATURE_NAME)
    print("Train / validation / test VMs: 797 / 171 / 171")
    print("Seeds:", seeds)
    print("Horizons (minutes):", list(HORIZONS_MINUTES))
    print("Lookback: 12 five-minute observations (60 minutes)")
    print("Model/training recipe: unchanged from the controlled feature ablation")
    print("Bootstrap: paired hierarchical resampling of seeds and VMs")
    print("Family-wise correction: Bonferroni across three horizons")

    all_per_vm_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    previous_seed = ablation.SEED

    try:
        for seed in seeds:
            print("\n" + "#" * 78)
            print(f"STARTING TRAINING SEED {seed}")
            print("#" * 78)

            # Reuse the audited training/evaluation implementation, changing
            # only its random seed. The module-global value controls model
            # initialization, DataLoader shuffling, dropout, and saved metadata.
            ablation.SEED = seed
            model, training_summary = ablation.train_one_feature_set(
                FEATURE_SET_NAME,
                SELECTED_FEATURES,
                data,
                args.epochs,
            )
            training_rows.append(training_summary)

            seed_rows = ablation.evaluate_one_feature_set(
                FEATURE_SET_NAME,
                SELECTED_FEATURES,
                model,
                data,
            )
            for row in seed_rows:
                row["seed"] = seed
                row["model_beats_EWMA"] = row["MAE_GB"] < row["EWMA_MAE_GB"]
            all_per_vm_rows.extend(seed_rows)

            del model
            ablation.gc.collect()
    finally:
        ablation.SEED = previous_seed

    per_vm = pd.DataFrame(all_per_vm_rows)
    expected_rows = len(seeds) * 171 * len(HORIZONS_MINUTES)
    if len(per_vm) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} per-VM rows; found {len(per_vm)}."
        )
    if per_vm.duplicated(["seed", "horizon_minutes", "vm_id"]).any():
        raise RuntimeError("Duplicate seed/VM/horizon result rows detected.")
    if not np.isfinite(
        per_vm[["MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy()
    ).all():
        raise RuntimeError("Non-finite per-VM evaluation metrics detected.")

    validate_against_reference(per_vm)

    seed_summary = build_seed_summary(per_vm)
    overall_summary = build_overall_summary(seed_summary)
    bootstrap = run_hierarchical_comparisons(
        per_vm,
        seeds,
        args.bootstrap_reps,
    )
    training = pd.DataFrame(training_rows)

    per_vm_path = METRICS_DIR / "memory_seed_stability_per_vm_1139_v1.csv"
    seed_summary_path = METRICS_DIR / "memory_seed_stability_by_seed_1139_v1.csv"
    overall_path = METRICS_DIR / "memory_seed_stability_summary_1139_v1.csv"
    training_path = METRICS_DIR / "memory_seed_stability_training_1139_v1.csv"
    bootstrap_path = METRICS_DIR / "memory_seed_stability_bootstrap_1139_v1.csv"
    config_path = METRICS_DIR / "memory_seed_stability_config_1139_v1.json"

    per_vm.to_csv(per_vm_path, index=False)
    seed_summary.to_csv(seed_summary_path, index=False)
    overall_summary.to_csv(overall_path, index=False)
    training.to_csv(training_path, index=False)
    bootstrap.to_csv(bootstrap_path, index=False)

    dataset_hash_path = METRICS_DIR / "experiment_dataset_sha256.txt"
    dataset_hash = (
        dataset_hash_path.read_text(encoding="utf-8").strip()
        if dataset_hash_path.exists()
        else "not_recorded"
    )
    config = {
        "experiment": "memory_tcn_multi_seed_robustness",
        "feature_set": FEATURE_SET_NAME,
        "input_features": [
            data["feature_names"][index] for index in SELECTED_FEATURES
        ],
        "target": ablation.MEMORY_FEATURE_NAME,
        "seeds": seeds,
        "seed_count": len(seeds),
        "epochs_max": args.epochs,
        "bootstrap_repetitions": args.bootstrap_reps,
        "bootstrap_unit": "hierarchical_seed_and_VM",
        "family_wise_error_rate": 0.05,
        "bonferroni_comparisons": len(HORIZONS_MINUTES),
        "lookback_steps": ablation.LOOKBACK,
        "forecast_steps": ablation.FORECAST_STEPS,
        "horizons_minutes": list(HORIZONS_MINUTES),
        "train_validation_test_vms": [797, 171, 171],
        "dataset_archive_sha256": dataset_hash,
        "interpretation": (
            "Positive MAE reduction means the six-usage-feature memory TCN "
            "has lower macro-VM MAE than EWMA. The hierarchical bootstrap "
            "resamples training seeds and held-out VMs independently."
        ),
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    archive_path = METRICS_DIR / "memory_seed_stability_results_1139_v1.zip"
    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (
            per_vm_path,
            seed_summary_path,
            overall_path,
            training_path,
            bootstrap_path,
            config_path,
        ):
            archive.write(path, arcname=path.name)

    print("\n" + "=" * 78)
    print("MEMORY TCN — RESULTS ACROSS TRAINING SEEDS")
    print("=" * 78)
    print(
        overall_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\n" + "=" * 78)
    print("HIERARCHICAL PAIRED BOOTSTRAP — MEMORY TCN VS EWMA")
    print("=" * 78)
    for row in bootstrap.to_dict(orient="records"):
        print(
            f"{row['horizon_minutes']:2d}m | "
            f"mean MAE reduction={row['mean_MAE_reduction_GB']:+.5f} GB | "
            f"Bonferroni CI=[{row['bonferroni_CI_lower_reduction_GB']:+.5f}, "
            f"{row['bonferroni_CI_upper_reduction_GB']:+.5f}] GB | "
            f"{row['significance_direction']}"
        )

    print("\nSaved result files:")
    for path in (
        per_vm_path,
        seed_summary_path,
        overall_path,
        training_path,
        bootstrap_path,
        config_path,
        archive_path,
    ):
        print(path)
    print(
        "\nThe held-out test set was not used for early stopping or "
        "hyperparameter selection. No CPU prediction target was trained."
    )


if __name__ == "__main__":
    main()
