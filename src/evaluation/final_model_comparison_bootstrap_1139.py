"""Final paired VM-level bootstrap for all six forecasting models.

Run from the project root:
    python src/evaluation/final_model_comparison_bootstrap_1139.py

Primary analysis:
    Each learned model versus the validation-selected statistical baseline,
    separately for memory (primary target) and CPU (secondary target).

Secondary analysis:
    TCN versus each other learned model for memory MAE.

The resampling unit is the VM, not the individual forecast window. All
comparisons use the same 171 held-out test VMs and are paired by VM ID.
Percentile intervals use Bonferroni family-wise correction within each
predefined target/comparison family.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
METRICS_DIR = ROOT / "results/metrics"
SPLIT_PATH = ROOT / "results/cross_vm_split_1139_v3.json"
BASELINE_SELECTION_PATH = (
    METRICS_DIR / "cross_vm_baseline_selection_1139_v3.json"
)

N_BOOT = 50_000
SEED = 42
HORIZONS = [15, 30, 60]
TARGETS = ["memory_usage_gb", "cpu_usage_pct"]
PRIMARY_TARGET = "memory_usage_gb"
REFERENCE_MODEL = "tcn"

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


def load_test_vm_ids() -> list[str]:
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Missing split file: {SPLIT_PATH}")
    with SPLIT_PATH.open(encoding="utf-8") as handle:
        split = json.load(handle)

    ids = sorted(str(value) for value in split["test_vm_ids"])
    if len(ids) != 171 or len(set(ids)) != 171:
        raise ValueError(
            f"Expected 171 unique test VMs, found {len(ids)} unique IDs."
        )
    return ids


def load_model_tables(test_ids: list[str]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    required_common = {
        "split",
        "target",
        "horizon_minutes",
        "vm_id",
        "baseline_MAE",
    }

    for model, (path, model_col) in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing per-VM metrics for {model}: {path}")

        frame = pd.read_csv(path)
        required = required_common | {model_col}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{model}: missing columns {sorted(missing)}")

        frame["vm_id"] = frame["vm_id"].astype(str)
        test = frame[frame["split"].astype(str).str.lower() == "test"].copy()

        if test.empty:
            raise ValueError(f"{model}: no test rows found.")

        tables[model] = test

    return tables


def get_aligned_rows(
    table: pd.DataFrame,
    model: str,
    model_col: str,
    target: str,
    horizon: int,
    test_ids: list[str],
) -> pd.DataFrame:
    subset = table[
        (table["target"] == target)
        & (pd.to_numeric(table["horizon_minutes"]) == horizon)
    ].copy()

    if subset["vm_id"].duplicated().any():
        duplicates = subset.loc[
            subset["vm_id"].duplicated(), "vm_id"
        ].tolist()
        raise ValueError(
            f"{model}/{target}/{horizon}m has duplicate VM rows: {duplicates[:10]}"
        )

    actual_ids = set(subset["vm_id"])
    expected_ids = set(test_ids)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            f"{model}/{target}/{horizon}m test VM mismatch; "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )

    subset = subset.set_index("vm_id").reindex(test_ids)
    numeric = subset[[model_col, "baseline_MAE"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(
            f"{model}/{target}/{horizon}m contains non-finite MAE values."
        )
    if (subset["baseline_MAE"].to_numpy(dtype=float) < 0).any():
        raise ValueError("Baseline MAE cannot be negative.")
    if (subset[model_col].to_numpy(dtype=float) < 0).any():
        raise ValueError("Model MAE cannot be negative.")

    return subset


def bootstrap_ratio(
    differences: np.ndarray,
    denominator: np.ndarray,
    indices: np.ndarray,
    family_size: int,
) -> tuple[float, float, float, float, float]:
    """Return observed % gain, Bonferroni CI, and bootstrap positive fraction."""
    if len(differences) != len(denominator):
        raise ValueError("Paired arrays must have equal lengths.")
    if np.any(denominator < 0) or denominator.mean() <= 1e-12:
        raise ValueError("Invalid or near-zero comparison denominator.")

    observed = 100.0 * differences.mean() / denominator.mean()
    boot_diff = differences[indices].mean(axis=1)
    boot_denominator = denominator[indices].mean(axis=1)
    boot_pct = 100.0 * boot_diff / np.maximum(boot_denominator, 1e-12)

    tail_probability = 0.05 / (2.0 * family_size)
    lower, upper = np.percentile(
        boot_pct,
        [100.0 * tail_probability, 100.0 * (1.0 - tail_probability)],
    )
    positive_fraction = float(np.mean(boot_diff > 0.0))
    return (
        float(observed),
        float(lower),
        float(upper),
        positive_fraction,
        float(np.mean(differences)),
    )


def main() -> None:
    if not BASELINE_SELECTION_PATH.exists():
        raise FileNotFoundError(
            f"Missing baseline-selection file: {BASELINE_SELECTION_PATH}"
        )

    test_ids = load_test_vm_ids()
    with BASELINE_SELECTION_PATH.open(encoding="utf-8") as handle:
        baseline_selection = json.load(handle)

    tables = load_model_tables(test_ids)
    models = list(MODEL_FILES)

    rng = np.random.default_rng(SEED)
    # Reuse the exact same sampled VM indices for every paired comparison.
    bootstrap_indices = rng.integers(
        0, len(test_ids), size=(N_BOOT, len(test_ids)), dtype=np.int16
    )

    baseline_results: list[dict] = []
    aligned_model_mae: dict[tuple[str, str, int], np.ndarray] = {}
    aligned_baseline_mae: dict[tuple[str, int], np.ndarray] = {}

    # Six models x three horizons = 18 comparisons in each target family.
    comparisons_per_target = len(models) * len(HORIZONS)

    print("=" * 96)
    print("FINAL SIX-MODEL PAIRED VM-LEVEL BOOTSTRAP")
    print("=" * 96)
    print("Held-out test VMs:", len(test_ids))
    print("Bootstrap repetitions:", f"{N_BOOT:,}")
    print("Models:", ", ".join(models))
    print(
        "Correction: Bonferroni family-wise 95% intervals, "
        f"separately for each target ({comparisons_per_target} comparisons per target)."
    )

    for target in TARGETS:
        print(f"\nTARGET: {target}")
        for horizon in HORIZONS:
            selection_key = f"{target}_{horizon}m"
            if selection_key not in baseline_selection:
                raise KeyError(f"Missing baseline selection: {selection_key}")
            selected_baseline = baseline_selection[selection_key][
                "selected_baseline"
            ]

            model_baseline_arrays = []
            for model, (_, model_col) in MODEL_FILES.items():
                rows = get_aligned_rows(
                    tables[model], model, model_col, target,
                    horizon, test_ids,
                )
                model_values = rows[model_col].to_numpy(dtype=float)
                baseline_values = rows["baseline_MAE"].to_numpy(dtype=float)

                aligned_model_mae[(model, target, horizon)] = model_values
                model_baseline_arrays.append((model, baseline_values))

            # Baseline MAEs must be identical across models because all use
            # the same saved evaluation masks and validation-selected method.
            reference_name, reference_baseline = model_baseline_arrays[0]
            for model, values in model_baseline_arrays[1:]:
                if not np.allclose(
                    values, reference_baseline, rtol=1e-5, atol=1e-7
                ):
                    max_error = float(np.max(np.abs(values - reference_baseline)))
                    raise ValueError(
                        f"Baseline mismatch for {target}/{horizon}m: "
                        f"{reference_name} vs {model}, max abs diff={max_error:.3e}"
                    )

            aligned_baseline_mae[(target, horizon)] = reference_baseline

            for model in models:
                model_values = aligned_model_mae[(model, target, horizon)]
                difference = reference_baseline - model_values
                (
                    observed_pct,
                    ci_lower,
                    ci_upper,
                    positive_fraction,
                    mean_absolute_reduction,
                ) = bootstrap_ratio(
                    difference,
                    reference_baseline,
                    bootstrap_indices,
                    comparisons_per_target,
                )

                baseline_mean = float(reference_baseline.mean())
                model_mean = float(model_values.mean())
                result = {
                    "model": model,
                    "target": target,
                    "horizon_minutes": horizon,
                    "selected_baseline": selected_baseline,
                    "test_vms": len(test_ids),
                    "baseline_macro_VM_MAE": baseline_mean,
                    "model_macro_VM_MAE": model_mean,
                    "mean_absolute_MAE_reduction": mean_absolute_reduction,
                    "improvement_pct": observed_pct,
                    "bonferroni_CI_lower_pct": ci_lower,
                    "bonferroni_CI_upper_pct": ci_upper,
                    "VMs_beating_baseline_pct": 100.0 * float(
                        np.mean(difference > 0.0)
                    ),
                    "bootstrap_fraction_positive": positive_fraction,
                    "significant_after_target_correction": ci_lower > 0.0,
                    "significantly_worse_after_target_correction": ci_upper < 0.0,
                    "significance_direction": (
                        "better" if ci_lower > 0.0
                        else "worse" if ci_upper < 0.0
                        else "no_detected_difference"
                    ),
                }
                baseline_results.append(result)

                if ci_lower > 0.0:
                    marker = "significantly better"
                elif ci_upper < 0.0:
                    marker = "significantly worse"
                else:
                    marker = "no significant difference"
                print(
                    f"  {model:13s} {horizon:2d}m | "
                    f"gain={observed_pct:7.3f}% | "
                    f"adj CI=[{ci_lower:7.3f}, {ci_upper:7.3f}] | "
                    f"VMs better={result['VMs_beating_baseline_pct']:5.1f}% | "
                    f"result={marker}"
                )

    baseline_output = (
        METRICS_DIR / "final_model_vs_baseline_bootstrap_1139_v4.csv"
    )
    baseline_frame = pd.DataFrame(baseline_results)
    baseline_frame.to_csv(baseline_output, index=False)

    # Secondary model-vs-model analysis: TCN against every other architecture
    # for the primary memory target. There are 5 x 3 = 15 comparisons.
    if REFERENCE_MODEL not in models:
        raise ValueError(f"Reference model {REFERENCE_MODEL!r} is not configured.")

    competitors = [model for model in models if model != REFERENCE_MODEL]
    pairwise_family_size = len(competitors) * len(HORIZONS)
    pairwise_results: list[dict] = []

    print("\n" + "=" * 96)
    print(f"TCN PAIRWISE COMPARISONS: {PRIMARY_TARGET}")
    print("=" * 96)
    print(
        "Correction: Bonferroni family-wise 95% intervals across "
        f"{pairwise_family_size} TCN-versus-competitor comparisons."
    )

    for horizon in HORIZONS:
        tcn_values = aligned_model_mae[(REFERENCE_MODEL, PRIMARY_TARGET, horizon)]

        for competitor in competitors:
            competitor_values = aligned_model_mae[
                (competitor, PRIMARY_TARGET, horizon)
            ]
            # Positive values mean TCN has lower per-VM MAE.
            difference = competitor_values - tcn_values
            (
                observed_pct,
                ci_lower,
                ci_upper,
                positive_fraction,
                mean_reduction,
            ) = bootstrap_ratio(
                difference,
                competitor_values,
                bootstrap_indices,
                pairwise_family_size,
            )

            row = {
                "reference_model": REFERENCE_MODEL,
                "competitor_model": competitor,
                "target": PRIMARY_TARGET,
                "horizon_minutes": horizon,
                "test_vms": len(test_ids),
                "competitor_macro_VM_MAE": float(competitor_values.mean()),
                "tcn_macro_VM_MAE": float(tcn_values.mean()),
                "mean_absolute_MAE_reduction": mean_reduction,
                "tcn_improvement_pct": observed_pct,
                "bonferroni_CI_lower_pct": ci_lower,
                "bonferroni_CI_upper_pct": ci_upper,
                "VMs_where_TCN_is_better_pct": 100.0 * float(
                    np.mean(difference > 0.0)
                ),
                "bootstrap_fraction_positive": positive_fraction,
                "tcn_significantly_better_after_correction": ci_lower > 0.0,
                "tcn_significantly_worse_after_correction": ci_upper < 0.0,
                "significance_direction": (
                    "tcn_better" if ci_lower > 0.0
                    else "tcn_worse" if ci_upper < 0.0
                    else "no_detected_difference"
                ),
            }
            pairwise_results.append(row)
            if ci_lower > 0.0:
                marker = "TCN significantly better"
            elif ci_upper < 0.0:
                marker = "TCN significantly worse"
            else:
                marker = "no significant difference"
            print(
                f"  TCN vs {competitor:13s} {horizon:2d}m | "
                f"gain={observed_pct:7.3f}% | "
                f"adj CI=[{ci_lower:7.3f}, {ci_upper:7.3f}] | "
                f"VMs TCN better={row['VMs_where_TCN_is_better_pct']:5.1f}% | "
                f"result={marker}"
            )

    pairwise_output = METRICS_DIR / "final_tcn_pairwise_bootstrap_1139_v4.csv"
    pairwise_frame = pd.DataFrame(pairwise_results)
    pairwise_frame.to_csv(pairwise_output, index=False)

    print("\nSaved baseline comparisons:", baseline_output)
    print("Saved TCN pairwise comparisons:", pairwise_output)
    print("\nInterpretation:")
    print("- Positive improvement means the first-listed model has lower MAE.")
    print("- The resampling unit is the VM; forecast windows are not treated as independent.")
    print("- Memory is the primary target; CPU is reported as a secondary target.")
    print("- These intervals describe this held-out VM cohort, not all possible cloud workloads.")


if __name__ == "__main__":
    main()
