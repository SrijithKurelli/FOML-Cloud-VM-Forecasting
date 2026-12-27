"""Multi-seed, leakage-safe confirmation of 60m vs 120m memory TCN context.

Both context lengths are trained on the same six seeds and the same
maximum-context-eligible target windows. The selected context is determined
from validation macro-VM MAE averaged equally over seeds and horizons.
Only that selected context is evaluated on the untouched test VMs.

Run from the repository root:
    python src/models/train_memory_context_seed_stability_1139.py --self-test
    python src/models/train_memory_context_seed_stability_1139.py \
        --seeds 7,21,42,84,123,2026
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import train_memory_feature_ablation_1139 as ablation
import train_memory_context_ablation_1139 as context


ROOT = Path.cwd()
METRICS_DIR = ROOT / "results/metrics"

CONTEXT_STEPS = (12, 24)
CONTEXT_MINUTES = {12: 60, 24: 120}
SEEDS_DEFAULT = (7, 21, 42, 84, 123, 2026)
HORIZONS_MINUTES = (15, 30, 60)
BOOTSTRAP_REPETITIONS = 50_000
BOOTSTRAP_SEED = 20261125
BOOTSTRAP_CHUNK_SIZE = 500
DEVICE = torch.device("cpu")


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be comma-separated integers.") from exc
    if len(seeds) < 2:
        raise ValueError("At least two distinct training seeds are required.")
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds contains duplicate values.")
    if any(seed < 0 for seed in seeds):
        raise ValueError("Training seeds must be non-negative integers.")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare 60m and 120m memory TCN contexts across multiple seeds, "
            "select on validation data, and evaluate the selected context "
            "once on held-out test VMs."
        )
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(seed) for seed in SEEDS_DEFAULT),
    )
    parser.add_argument("--epochs", type=int, default=ablation.MAX_EPOCHS)
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=BOOTSTRAP_REPETITIONS,
    )
    return parser.parse_args()


def hierarchical_bootstrap(
    paired_differences: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
    family_size: int,
) -> tuple[float, float]:
    """Paired bootstrap over training seeds and held-out VMs."""
    values = np.asarray(paired_differences, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Expected differences with shape [seeds, VMs].")
    n_seeds, n_vms = values.shape
    if n_seeds < 2 or n_vms < 2:
        raise ValueError("Hierarchical bootstrap needs multiple seeds and VMs.")
    if not np.isfinite(values).all():
        raise ValueError("Bootstrap input contains non-finite values.")
    if n_bootstrap < 1000 or family_size < 1:
        raise ValueError("Invalid bootstrap repetitions or family size.")

    rng = np.random.default_rng(random_seed)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, BOOTSTRAP_CHUNK_SIZE):
        stop = min(start + BOOTSTRAP_CHUNK_SIZE, n_bootstrap)
        size = stop - start
        sampled_seeds = rng.integers(
            0, n_seeds, size=(size, n_seeds), dtype=np.int16
        )
        sampled_vms = rng.integers(
            0, n_vms, size=(size, n_vms), dtype=np.int32
        )
        sampled = values[
            sampled_seeds[:, :, None],
            sampled_vms[:, None, :],
        ]
        samples[start:stop] = sampled.mean(axis=(1, 2))

    tail = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        samples,
        [100.0 * tail, 100.0 * (1.0 - tail)],
    )
    return float(lower), float(upper)


def self_test() -> None:
    seeds = parse_seeds("7,21,42,84,123,2026")
    if len(seeds) != 6:
        raise AssertionError("Seed parser returned an incorrect seed count.")
    synthetic = np.array(
        [
            [0.010, 0.012, 0.008, 0.011, 0.009, 0.013],
            [0.009, 0.011, 0.007, 0.010, 0.008, 0.012],
            [0.011, 0.013, 0.009, 0.012, 0.010, 0.014],
            [0.008, 0.010, 0.006, 0.009, 0.007, 0.011],
            [0.010, 0.012, 0.008, 0.011, 0.009, 0.013],
            [0.009, 0.011, 0.007, 0.010, 0.008, 0.012],
        ],
        dtype=np.float64,
    )
    lower, upper = hierarchical_bootstrap(
        synthetic, n_bootstrap=2000, random_seed=1234, family_size=3
    )
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 < lower < upper):
        raise AssertionError("Positive-effect hierarchical bootstrap failed.")
    try:
        parse_seeds("1,1,2")
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate seeds were not rejected.")
    if CONTEXT_STEPS != (12, 24):
        raise AssertionError("Unexpected context comparison.")
    print("PASS six-seed input validation")
    print("PASS duplicate-seed rejection")
    print("PASS hierarchical paired bootstrap")
    print("PASS matched 60m/120m context configuration")
    print("Memory TCN context seed-stability self-test: PASSED")


def validation_summaries(
    per_vm: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    by_seed_horizon = (
        per_vm.groupby(
            ["seed", "context_steps", "horizon_minutes"], as_index=False
        )
        .agg(
            validation_vms=("vm_id", "nunique"),
            macro_VM_MAE_GB=("MAE_GB", "mean"),
            macro_VM_RMSE_GB=("RMSE_GB", "mean"),
            macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
        )
    )
    summary = (
        by_seed_horizon.groupby(
            ["context_steps", "horizon_minutes"], as_index=False
        )
        .agg(
            context_minutes=("context_steps", lambda x: CONTEXT_MINUTES[int(x.iloc[0])]),
            training_seeds=("seed", "nunique"),
            mean_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "mean"),
            std_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "std"),
            min_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "min"),
            max_seed_macro_VM_MAE_GB=("macro_VM_MAE_GB", "max"),
            mean_seed_macro_EWMA_MAE_GB=("macro_EWMA_MAE_GB", "mean"),
        )
    )
    seed_summary = (
        per_vm.groupby(["seed", "context_steps"], as_index=False)
        .agg(
            context_minutes=("context_minutes", "first"),
            validation_macro_VM_MAE_GB=("MAE_GB", "mean"),
            validation_macro_EWMA_MAE_GB=("EWMA_MAE_GB", "mean"),
        )
    )
    seed_summary["improvement_vs_EWMA_pct"] = (
        100.0
        * (
            seed_summary["validation_macro_EWMA_MAE_GB"]
            - seed_summary["validation_macro_VM_MAE_GB"]
        )
        / seed_summary["validation_macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )

    # Equal weighting across training seeds and the three forecast horizons.
    selection_scores = (
        seed_summary.groupby("context_steps")["validation_macro_VM_MAE_GB"]
        .mean()
        .sort_values()
    )
    selected_context = int(selection_scores.index[0])
    summary["selected_on_validation"] = (
        summary["context_steps"] == selected_context
    )
    return summary, by_seed_horizon, seed_summary, selected_context


def build_test_seed_summary(per_vm: pd.DataFrame) -> pd.DataFrame:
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


def build_test_overall_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    overall = (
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
    overall["improvement_vs_EWMA_pct"] = (
        100.0
        * (
            overall["mean_seed_macro_EWMA_MAE_GB"]
            - overall["mean_seed_macro_VM_MAE_GB"]
        )
        / overall["mean_seed_macro_EWMA_MAE_GB"].clip(lower=1e-12)
    )
    return overall


def test_hierarchical_comparisons(
    per_vm: pd.DataFrame,
    seeds: list[int],
    n_bootstrap: int,
    selected_context: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for horizon in HORIZONS_MINUTES:
        matrices: list[np.ndarray] = []
        expected_vm_ids: list[str] | None = None
        ewma_values: np.ndarray | None = None

        for seed in seeds:
            current = per_vm[
                (per_vm["seed"] == seed)
                & (per_vm["horizon_minutes"] == horizon)
            ].sort_values("vm_id")
            vm_ids = current["vm_id"].astype(str).tolist()
            if len(vm_ids) != 171 or len(set(vm_ids)) != 171:
                raise ValueError(
                    f"Seed {seed}, {horizon}m: expected 171 unique test VMs."
                )
            if expected_vm_ids is None:
                expected_vm_ids = vm_ids
            elif vm_ids != expected_vm_ids:
                raise ValueError("Test VM identities/order differ across seeds.")

            ewma = current["EWMA_MAE_GB"].to_numpy(dtype=np.float64)
            if ewma_values is None:
                ewma_values = ewma
            elif not np.allclose(ewma, ewma_values, rtol=1e-8, atol=1e-10):
                raise ValueError("EWMA baseline changed across training seeds.")

            matrices.append(
                ewma - current["MAE_GB"].to_numpy(dtype=np.float64)
            )

        differences = np.stack(matrices, axis=0)
        lower, upper = hierarchical_bootstrap(
            differences,
            n_bootstrap,
            BOOTSTRAP_SEED + horizon,
            family_size=len(HORIZONS_MINUTES),
        )
        reduction = float(differences.mean())
        baseline_mean = float(ewma_values.mean()) if ewma_values is not None else np.nan
        model_mean = float(
            per_vm.loc[
                per_vm["horizon_minutes"] == horizon, "MAE_GB"
            ].mean()
        )
        rows.append(
            {
                "comparison": "validation_selected_memory_TCN_vs_EWMA",
                "selected_context_minutes": CONTEXT_MINUTES[selected_context],
                "horizon_minutes": horizon,
                "training_seeds": len(seeds),
                "test_vms": 171,
                "bootstrap_repetitions": n_bootstrap,
                "bootstrap_unit": "hierarchical_seed_and_test_VM",
                "family_comparisons": len(HORIZONS_MINUTES),
                "EWMA_macro_VM_MAE_GB": baseline_mean,
                "selected_TCN_mean_seed_macro_VM_MAE_GB": model_mean,
                "mean_MAE_reduction_GB": reduction,
                "improvement_vs_EWMA_pct": (
                    100.0 * reduction / baseline_mean
                    if baseline_mean > 1e-12 else np.nan
                ),
                "bonferroni_CI_lower_reduction_GB": lower,
                "bonferroni_CI_upper_reduction_GB": upper,
                "corrected_CI_excludes_zero": bool(lower > 0 or upper < 0),
                "seeds_beating_EWMA": int(
                    (
                        per_vm.loc[
                            per_vm["horizon_minutes"] == horizon
                        ]
                        .groupby("seed")["MAE_GB"].mean()
                        < per_vm.loc[
                            per_vm["horizon_minutes"] == horizon
                        ]
                        .groupby("seed")["EWMA_MAE_GB"].mean()
                    ).sum()
                ),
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
    print("MEMORY TCN — SIX-SEED 60m vs 120m CONTEXT ROBUSTNESS")
    print("=" * 78)
    print("Feature set: six usage features (CPU, memory, disk, network)")
    print("Target: memory_usage_gb only")
    print("Contexts:", [CONTEXT_MINUTES[x] for x in CONTEXT_STEPS], "minutes")
    print("Training seeds:", seeds)
    print("VM split: 797 train / 171 validation / 171 test")
    print("All variants use common 120-minute-history eligibility.")
    print("Context selection: mean validation macro-VM MAE over seeds/horizons.")
    print("Test protocol: evaluate only the validation-selected context.")
    print("Bootstrap: paired hierarchical resampling of seeds and test VMs.")

    validation_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    model_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    previous_context_seed = context.SEED
    previous_context_root = context.ROOT

    try:
        for seed in seeds:
            print("\n" + "#" * 78)
            print(f"TRAINING SEED {seed}")
            print("#" * 78)
            for context_steps in CONTEXT_STEPS:
                context.SEED = seed
                context.ROOT = ROOT / "checkpoints" / f"seed_{seed}"
                model, training_summary = context.train_context_model(
                    data, context_steps, args.epochs
                )
                training_summary["seed"] = seed
                training_rows.append(training_summary)

                rows = context.evaluate_context(
                    model, data, context_steps, "validation"
                )
                for row in rows:
                    row["seed"] = seed
                validation_rows.extend(rows)

                model_states[(seed, context_steps)] = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                del model
                gc.collect()
    finally:
        context.SEED = previous_context_seed
        context.ROOT = previous_context_root

    validation_per_vm = pd.DataFrame(validation_rows)
    expected_validation_rows = (
        len(seeds) * len(CONTEXT_STEPS) * 171 * len(HORIZONS_MINUTES)
    )
    if len(validation_per_vm) != expected_validation_rows:
        raise RuntimeError(
            f"Expected {expected_validation_rows} validation rows; "
            f"found {len(validation_per_vm)}."
        )
    if validation_per_vm.duplicated(
        ["seed", "context_steps", "horizon_minutes", "vm_id"]
    ).any():
        raise RuntimeError("Duplicate validation seed/context/VM/horizon rows.")
    if not np.isfinite(
        validation_per_vm[["MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy()
    ).all():
        raise RuntimeError("Non-finite validation metrics detected.")

    # Enforce identical target windows for both context lengths and every seed.
    sample_counts = validation_per_vm.pivot(
        index=["seed", "horizon_minutes", "vm_id"],
        columns="context_steps",
        values="samples",
    )
    if (
        sample_counts.isna().any().any()
        or not (sample_counts.nunique(axis=1) == 1).all()
    ):
        raise RuntimeError(
            "60m and 120m contexts did not use identical validation windows."
        )

    (
        validation_summary,
        validation_by_seed_horizon,
        validation_seed_summary,
        selected_context,
    ) = validation_summaries(validation_per_vm)

    print("\nVALIDATION CONTEXT RESULTS")
    print(
        validation_summary.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nVALIDATION SCORE BY SEED AND CONTEXT")
    print(
        validation_seed_summary.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    selected_score = float(
        validation_seed_summary.loc[
            validation_seed_summary["context_steps"] == selected_context,
            "validation_macro_VM_MAE_GB",
        ].mean()
    )
    print(
        f"\nSelected context: {CONTEXT_MINUTES[selected_context]} minutes "
        f"(mean validation macro-VM MAE={selected_score:.6f} GB)"
    )

    # Test targets are first accessed after context selection has been fixed.
    test_rows: list[dict[str, Any]] = []
    for seed in seeds:
        model = ablation.MemoryOnlyTCN(
            n_features=len(context.SELECTED_FEATURES),
            lookback=selected_context,
            forecast_steps=ablation.FORECAST_STEPS,
            channels=64,
            kernel_size=3,
            dropout=0.1,
        ).to(DEVICE)
        model.load_state_dict(model_states[(seed, selected_context)])
        model.eval()
        rows = context.evaluate_context(
            model, data, selected_context, "test"
        )
        for row in rows:
            row["seed"] = seed
        test_rows.extend(rows)
        del model
        gc.collect()

    del model_states
    test_per_vm = pd.DataFrame(test_rows)
    expected_test_rows = len(seeds) * 171 * len(HORIZONS_MINUTES)
    if len(test_per_vm) != expected_test_rows:
        raise RuntimeError(
            f"Expected {expected_test_rows} selected-context test rows; "
            f"found {len(test_per_vm)}."
        )
    if test_per_vm.duplicated(
        ["seed", "horizon_minutes", "vm_id"]
    ).any():
        raise RuntimeError("Duplicate selected-context test rows.")
    if not np.isfinite(
        test_per_vm[["MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy()
    ).all():
        raise RuntimeError("Non-finite test metrics detected.")

    test_seed_summary = build_test_seed_summary(test_per_vm)
    test_overall_summary = build_test_overall_summary(test_seed_summary)
    test_bootstrap = test_hierarchical_comparisons(
        test_per_vm, seeds, args.bootstrap_reps, selected_context
    )
    training = pd.DataFrame(training_rows)

    validation_per_vm_path = (
        METRICS_DIR / "memory_context_seed_validation_per_vm_1139_v1.csv"
    )
    validation_summary_path = (
        METRICS_DIR / "memory_context_seed_validation_summary_1139_v1.csv"
    )
    validation_seed_path = (
        METRICS_DIR / "memory_context_seed_validation_by_seed_1139_v1.csv"
    )
    training_path = (
        METRICS_DIR / "memory_context_seed_training_1139_v1.csv"
    )
    test_per_vm_path = (
        METRICS_DIR / "memory_context_seed_selected_test_per_vm_1139_v1.csv"
    )
    test_seed_path = (
        METRICS_DIR / "memory_context_seed_selected_test_by_seed_1139_v1.csv"
    )
    test_overall_path = (
        METRICS_DIR / "memory_context_seed_selected_test_summary_1139_v1.csv"
    )
    test_bootstrap_path = (
        METRICS_DIR / "memory_context_seed_selected_test_bootstrap_1139_v1.csv"
    )
    config_path = (
        METRICS_DIR / "memory_context_seed_stability_config_1139_v1.json"
    )

    validation_per_vm.to_csv(validation_per_vm_path, index=False)
    validation_summary.to_csv(validation_summary_path, index=False)
    validation_seed_summary.to_csv(validation_seed_path, index=False)
    training.to_csv(training_path, index=False)
    test_per_vm.to_csv(test_per_vm_path, index=False)
    test_seed_summary.to_csv(test_seed_path, index=False)
    test_overall_summary.to_csv(test_overall_path, index=False)
    test_bootstrap.to_csv(test_bootstrap_path, index=False)

    checksum_path = METRICS_DIR / "experiment_dataset_sha256.txt"
    dataset_checksum = (
        checksum_path.read_text(encoding="utf-8").strip()
        if checksum_path.exists() else "not_recorded"
    )
    selection_scores = {
        str(CONTEXT_MINUTES[int(row.context_steps)]): float(
            row.validation_macro_VM_MAE_GB
        )
        for row in validation_seed_summary.groupby("context_steps")
        .agg(validation_macro_VM_MAE_GB=("validation_macro_VM_MAE_GB", "mean"))
        .reset_index()
        .itertuples(index=False)
    }
    config = {
        "experiment": "memory_tcn_60m_vs_120m_context_multi_seed",
        "feature_set": "all_usage_features",
        "input_features": [
            "cpu_usage_pct",
            "memory_usage_gb",
            "disk_read_log1p",
            "disk_write_log1p",
            "network_rx_log1p",
            "network_tx_log1p",
        ],
        "target": "memory_usage_gb",
        "candidate_context_minutes": [
            CONTEXT_MINUTES[x] for x in CONTEXT_STEPS
        ],
        "candidate_context_steps": list(CONTEXT_STEPS),
        "selected_context_steps": selected_context,
        "selected_context_minutes": CONTEXT_MINUTES[selected_context],
        "validation_selection_scores_macro_VM_MAE_GB": selection_scores,
        "selection_metric": (
            "mean_validation_macro_VM_MAE_across_training_seeds_and_horizons"
        ),
        "seeds": seeds,
        "seed_count": len(seeds),
        "epochs_max": args.epochs,
        "bootstrap_repetitions": args.bootstrap_reps,
        "test_bootstrap_unit": "hierarchical_training_seed_and_test_VM",
        "test_baseline_family_size": len(HORIZONS_MINUTES),
        "horizons_minutes": list(HORIZONS_MINUTES),
        "train_validation_test_vms": [797, 171, 171],
        "common_window_eligibility_context_steps": 24,
        "ewma_reference_context_minutes": 60,
        "test_used_for_context_selection": False,
        "test_evaluated_contexts": [CONTEXT_MINUTES[selected_context]],
        "dataset_archive_sha256": dataset_checksum,
        "interpretation": (
            "The 60m and 120m contexts are compared across the same training "
            "seeds and common 120m-history-eligible windows. Context selection "
            "uses validation macro-VM MAE averaged equally over seeds and "
            "horizons. Only the selected context is evaluated on held-out test "
            "VMs. Test confidence intervals use hierarchical paired resampling "
            "of training seeds and VMs, with Bonferroni correction across the "
            "three forecast horizons."
        ),
    }
    config_path.write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    archive_path = (
        METRICS_DIR / "memory_context_seed_stability_results_1139_v1.zip"
    )
    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for output_path in (
            validation_per_vm_path,
            validation_summary_path,
            validation_seed_path,
            training_path,
            test_per_vm_path,
            test_seed_path,
            test_overall_path,
            test_bootstrap_path,
            config_path,
        ):
            archive.write(output_path, arcname=output_path.name)

    print("\nHELD-OUT TEST RESULTS — VALIDATION-SELECTED CONTEXT")
    print(
        test_overall_summary.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nHIERARCHICAL PAIRED BOOTSTRAP — SELECTED TCN VS EWMA")
    print(
        test_bootstrap.to_string(
            index=False, float_format=lambda value: f"{value:.5f}"
        )
    )
    print("\nSaved:", archive_path)
    print(
        "Leakage check: PASSED — context selected from validation only; "
        "only that context was evaluated on held-out test VMs."
    )


if __name__ == "__main__":
    main()
