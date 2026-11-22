"""Explore memory forecasting performance across workload-profile clusters.

Run from the repository root:
    python src/evaluation/memory_workload_cluster_analysis_1139.py

The existing 20 KMeans workload-profile labels were created from CPU and
memory statistics over the first 70% of each VM trace and used to stratify
the VM-disjoint split. This script reuses those fixed labels only to describe
held-out-test performance; it does not refit models or choose a model using
test outcomes.

Primary inferential comparison:
    TCN versus the validation-selected EWMA baseline for memory MAE.

The unit of resampling is the VM. Bonferroni-corrected bootstrap intervals
are computed across eligible workload-cluster x forecast-horizon comparisons.
Only test clusters containing at least MIN_TEST_VMS VMs enter the inferential
family. All cluster/model estimates, including smaller clusters, are retained
as descriptive results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
METRICS_DIR = ROOT / "results/metrics"
SPLIT_CSV = ROOT / "results/cross_vm_split_1139_v3.csv"
BASELINE_SELECTION_PATH = (
    METRICS_DIR / "cross_vm_baseline_selection_1139_v3.json"
)

N_BOOT = 50_000
SEED = 42
HORIZONS = [15, 30, 60]
TARGET = "memory_usage_gb"
REFERENCE_MODEL = "tcn"
MIN_TEST_VMS = 10

MODEL_FILES = {
    "xgboost": (
        METRICS_DIR / "cross_vm_xgboost_per_vm_metrics_1139_v3.csv",
        "xgboost_MAE",
    ),
    "lstm": (
        METRICS_DIR / "cross_vm_lstm_per_vm_metrics_1139_v3.csv",
        "lstm_MAE",
    ),
    "itransformer": (
        METRICS_DIR / "cross_vm_itransformer_per_vm_metrics_1139_v3.csv",
        "itransformer_MAE",
    ),
    "tcn": (
        METRICS_DIR / "cross_vm_tcn_per_vm_metrics_1139_v3.csv",
        "tcn_MAE",
    ),
    "tsmixer": (
        METRICS_DIR / "cross_vm_tsmixer_per_vm_metrics_1139_v3.csv",
        "tsmixer_MAE",
    ),
    "patchtst": (
        METRICS_DIR / "cross_vm_patchtst_per_vm_metrics_1139_v3.csv",
        "patchtst_MAE",
    ),
}


def load_split() -> tuple[list[str], dict[str, int]]:
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Missing workload split CSV: {SPLIT_CSV}")

    split = pd.read_csv(SPLIT_CSV, dtype={"vm_id": str})
    required = {"split", "vm_id", "workload_cluster"}
    missing = required - set(split.columns)
    if missing:
        raise ValueError(f"Split CSV missing columns: {sorted(missing)}")

    if split["vm_id"].duplicated().any():
        raise ValueError("Split CSV contains duplicate VM IDs.")

    test = split[split["split"].astype(str).str.lower() == "test"].copy()
    test_ids = sorted(test["vm_id"].astype(str).tolist())
    if len(test_ids) != 171 or len(set(test_ids)) != 171:
        raise ValueError(
            f"Expected 171 unique held-out test VMs; found {len(test_ids)}."
        )

    cluster_values = pd.to_numeric(
        test["workload_cluster"], errors="raise"
    ).astype(int)
    cluster_by_vm = dict(zip(test["vm_id"].astype(str), cluster_values))

    if len(cluster_by_vm) != len(test_ids):
        raise ValueError("Could not map every test VM to exactly one cluster.")

    return test_ids, cluster_by_vm


def load_test_tables(
    test_ids: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[tuple[int, int], np.ndarray]]:
    required_common = {
        "split",
        "target",
        "horizon_minutes",
        "vm_id",
        "baseline_MAE",
    }
    tables: dict[str, pd.DataFrame] = {}
    baseline_arrays: dict[tuple[int, int], np.ndarray] = {}

    for model, (path, model_col) in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing per-VM test metrics for {model}: {path}"
            )

        frame = pd.read_csv(path, dtype={"vm_id": str})
        required = required_common | {model_col}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{model}: missing columns {sorted(missing)}")

        frame["vm_id"] = frame["vm_id"].astype(str)
        frame["horizon_minutes"] = pd.to_numeric(
            frame["horizon_minutes"], errors="raise"
        )
        test = frame[
            (frame["split"].astype(str).str.lower() == "test")
            & (frame["target"] == TARGET)
            & (frame["horizon_minutes"].isin(HORIZONS))
        ].copy()

        if test.empty:
            raise ValueError(f"{model}: no held-out memory test rows found.")

        for horizon in HORIZONS:
            subset = test[test["horizon_minutes"] == horizon].copy()
            if subset["vm_id"].duplicated().any():
                raise ValueError(
                    f"{model}/{horizon}m contains duplicate test VM rows."
                )

            actual_ids = set(subset["vm_id"])
            expected_ids = set(test_ids)
            if actual_ids != expected_ids:
                raise ValueError(
                    f"{model}/{horizon}m test VM mismatch: "
                    f"missing={len(expected_ids - actual_ids)}, "
                    f"extra={len(actual_ids - expected_ids)}"
                )

            subset = subset.set_index("vm_id").reindex(test_ids)
            values = subset[[model_col, "baseline_MAE"]].to_numpy(
                dtype=float
            )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"{model}/{horizon}m has non-finite MAE values."
                )
            if (values < 0).any():
                raise ValueError(
                    f"{model}/{horizon}m contains negative MAE values."
                )

            baseline = subset["baseline_MAE"].to_numpy(dtype=float)
            key = (horizon, len(test_ids))
            if model == next(iter(MODEL_FILES)):
                baseline_arrays[key] = baseline
            else:
                reference = baseline_arrays[key]
                if not np.allclose(
                    baseline, reference, rtol=1e-5, atol=1e-7
                ):
                    raise ValueError(
                        f"Selected-baseline MAE differs across model files "
                        f"for {TARGET}/{horizon}m."
                    )

            tables.setdefault(model, {})[horizon] = subset

    return tables, baseline_arrays


def bootstrap_mean_difference(
    differences: np.ndarray,
    indices: np.ndarray,
    family_size: int,
) -> tuple[float, float]:
    """Bonferroni-corrected percentile interval in GB of MAE reduction."""
    if differences.ndim != 1 or len(differences) == 0:
        raise ValueError("Bootstrap differences must be a non-empty vector.")

    bootstrap_means = differences[indices].mean(axis=1)
    tail_probability = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        bootstrap_means,
        [
            100.0 * tail_probability,
            100.0 * (1.0 - tail_probability),
        ],
    )
    return float(lower), float(upper)


def main() -> None:
    if not BASELINE_SELECTION_PATH.exists():
        raise FileNotFoundError(
            f"Missing selected-baseline file: {BASELINE_SELECTION_PATH}"
        )

    with BASELINE_SELECTION_PATH.open(encoding="utf-8") as handle:
        selection = json.load(handle)

    for horizon in HORIZONS:
        key = f"{TARGET}_{horizon}m"
        if key not in selection:
            raise KeyError(f"Missing baseline selection: {key}")
        if selection[key]["selected_baseline"] != "ewma":
            raise ValueError(
                f"Expected EWMA to be the selected memory baseline at "
                f"{horizon}m, found {selection[key]['selected_baseline']}."
            )

    test_ids, cluster_by_vm = load_split()
    tables, baseline_arrays = load_test_tables(test_ids)

    cluster_ids = sorted(set(cluster_by_vm.values()))
    cluster_sizes = {
        cluster: sum(value == cluster for value in cluster_by_vm.values())
        for cluster in cluster_ids
    }
    eligible_clusters = [
        cluster
        for cluster in cluster_ids
        if cluster_sizes[cluster] >= MIN_TEST_VMS
    ]
    if not eligible_clusters:
        raise ValueError(
            f"No workload clusters contain at least {MIN_TEST_VMS} test VMs."
        )

    # Six model-vs-EWMA descriptive estimates per cluster and horizon.
    descriptive_rows: list[dict] = []
    for cluster in cluster_ids:
        vm_ids = [
            vm_id for vm_id in test_ids
            if cluster_by_vm[vm_id] == cluster
        ]
        for horizon in HORIZONS:
            baseline = baseline_arrays[(horizon, len(test_ids))]
            cluster_positions = [
                index for index, vm_id in enumerate(test_ids)
                if cluster_by_vm[vm_id] == cluster
            ]
            baseline_values = baseline[cluster_positions]

            for model, (_, model_col) in MODEL_FILES.items():
                model_frame = tables[model][horizon]
                model_values = model_frame.loc[vm_ids, model_col].to_numpy(
                    dtype=float
                )
                reductions = baseline_values - model_values
                baseline_mean = float(baseline_values.mean())
                model_mean = float(model_values.mean())

                descriptive_rows.append({
                    "model": model,
                    "target": TARGET,
                    "horizon_minutes": horizon,
                    "workload_cluster": cluster,
                    "test_vms": len(vm_ids),
                    "inferential_eligible": len(vm_ids) >= MIN_TEST_VMS,
                    "selected_baseline": "ewma",
                    "baseline_macro_VM_MAE_GB": baseline_mean,
                    "model_macro_VM_MAE_GB": model_mean,
                    "mean_absolute_MAE_reduction_GB": float(
                        reductions.mean()
                    ),
                    "observed_improvement_pct": (
                        100.0 * float(reductions.mean()) / baseline_mean
                        if baseline_mean > 1e-12 else np.nan
                    ),
                    "VMs_beating_EWMA_pct": 100.0 * float(
                        np.mean(reductions > 0.0)
                    ),
                })

    descriptive_path = (
        METRICS_DIR / "memory_workload_cluster_metrics_1139_v1.csv"
    )
    pd.DataFrame(descriptive_rows).to_csv(
        descriptive_path, index=False
    )

    # Primary inferential family: TCN vs EWMA across eligible clusters
    # and the three pre-specified forecasting horizons.
    family_size = len(eligible_clusters) * len(HORIZONS)
    rng = np.random.default_rng(SEED)
    bootstrap_rows: list[dict] = []

    tcn_col = MODEL_FILES[REFERENCE_MODEL][1]
    for cluster in eligible_clusters:
        vm_ids = [
            vm_id for vm_id in test_ids
            if cluster_by_vm[vm_id] == cluster
        ]
        positions = [
            index for index, vm_id in enumerate(test_ids)
            if cluster_by_vm[vm_id] == cluster
        ]

        for horizon in HORIZONS:
            baseline_values = baseline_arrays[
                (horizon, len(test_ids))
            ][positions]
            tcn_values = tables[REFERENCE_MODEL][horizon].loc[
                vm_ids, tcn_col
            ].to_numpy(dtype=float)

            # Positive reduction means TCN has lower MAE than EWMA.
            reductions = baseline_values - tcn_values
            indices = rng.integers(
                0,
                len(reductions),
                size=(N_BOOT, len(reductions)),
                dtype=np.int16,
            )
            ci_lower, ci_upper = bootstrap_mean_difference(
                reductions, indices, family_size
            )

            baseline_mean = float(baseline_values.mean())
            mean_reduction = float(reductions.mean())
            if ci_lower > 0.0:
                direction = "tcn_better"
            elif ci_upper < 0.0:
                direction = "tcn_worse"
            else:
                direction = "no_detected_difference"

            bootstrap_rows.append({
                "reference_model": REFERENCE_MODEL,
                "baseline_model": "ewma",
                "target": TARGET,
                "horizon_minutes": horizon,
                "workload_cluster": cluster,
                "test_vms": len(vm_ids),
                "bootstrap_repetitions": N_BOOT,
                "family_comparisons": family_size,
                "baseline_macro_VM_MAE_GB": baseline_mean,
                "tcn_macro_VM_MAE_GB": float(tcn_values.mean()),
                "mean_absolute_MAE_reduction_GB": mean_reduction,
                "observed_improvement_pct": (
                    100.0 * mean_reduction / baseline_mean
                    if baseline_mean > 1e-12 else np.nan
                ),
                "VMs_where_TCN_is_better_pct": 100.0 * float(
                    np.mean(reductions > 0.0)
                ),
                "bonferroni_CI_lower_reduction_GB": ci_lower,
                "bonferroni_CI_upper_reduction_GB": ci_upper,
                "significant_after_correction": ci_lower > 0.0
                or ci_upper < 0.0,
                "significance_direction": direction,
            })

    bootstrap_path = (
        METRICS_DIR / "memory_tcn_vs_ewma_cluster_bootstrap_1139_v1.csv"
    )
    pd.DataFrame(bootstrap_rows).to_csv(
        bootstrap_path, index=False
    )

    print("=" * 88)
    print("MEMORY WORKLOAD-CLUSTER ANALYSIS")
    print("=" * 88)
    print("Held-out VMs:", len(test_ids))
    print("Workload clusters:", len(cluster_ids))
    print("Clusters in corrected inferential family:", eligible_clusters)
    print("Minimum test VMs per inferential cluster:", MIN_TEST_VMS)
    print("Bonferroni comparisons:", family_size)
    print("\nTCN vs EWMA — corrected paired VM-level bootstrap")
    for row in bootstrap_rows:
        print(
            f"cluster={row['workload_cluster']:2d} "
            f"n={row['test_vms']:2d} "
            f"horizon={row['horizon_minutes']:2d}m "
            f"reduction={row['mean_absolute_MAE_reduction_GB']:+.5f} GB "
            f"CI=[{row['bonferroni_CI_lower_reduction_GB']:+.5f}, "
            f"{row['bonferroni_CI_upper_reduction_GB']:+.5f}] GB "
            f"result={row['significance_direction']}"
        )

    print("\nSaved:", descriptive_path)
    print("Saved:", bootstrap_path)
    print(
        "\nInterpretation: cluster IDs are workload-profile group labels, "
        "not semantic VM categories. Results are subgroup analyses of this "
        "held-out cohort and do not imply all future cloud workloads behave "
        "the same way."
    )


if __name__ == "__main__":
    main()
