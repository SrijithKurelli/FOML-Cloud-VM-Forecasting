"""Independently train each matched context/seed, then select and test.

Training jobs write validation metrics and a model-only checkpoint; no test
forecasts are computed in those jobs. Selection requires every planned
artifact, and uses equal weights over seeds, horizons and validation VMs.
The final job tests only the selected configuration for all planned seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
METRICS = ROOT / "results/metrics"
SEEDS = (7, 21, 42, 84, 123, 2026)
CONTEXTS = (12, 24)
HORIZONS = (15, 30, 60)
PREFIX = "memory_context_seed_"
SUFFIX = "_1139_v1.csv"
CHECKSUM = METRICS / "context_prepared_sha256.txt"
# Data and inverse scaling use float32. Independent CPU runners can differ
# by a few rounding ULPs; the previous 1e-8 relative / 1e-10 absolute
# tolerance rejected identical-input baselines (max observed 2.30e-8 GB).
EWMA_RTOL = 5e-7
EWMA_ATOL_GB = 5e-8


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def metric_path(name: str) -> Path:
    return METRICS / (PREFIX + name + SUFFIX)


def read_split_ids(split: str) -> list[str]:
    config = json.loads((ROOT / "results/cross_vm_split_1139_v3.json").read_text())
    return [str(x) for x in config[f"{split}_vm_ids"]]


def assert_trial_grid(
    frame: pd.DataFrame, split: str, vm_ids: list[str], seeds: tuple[int, ...],
    contexts: tuple[int, ...],
) -> pd.DataFrame:
    """Reject missing/duplicate keys, nonfinite metrics or unmatched references."""
    keys = ["seed", "context_steps", "horizon_minutes", "vm_id"]
    frame = frame.copy()
    frame["vm_id"] = frame["vm_id"].astype(str)
    if set(frame["split"]) != {split}:
        raise ValueError(f"Unexpected split in {split} results.")
    if set(frame["feature_set"]) != {"all_usage_features"}:
        raise ValueError("Unexpected feature set.")
    if not (frame["context_minutes"] == frame["context_steps"] * 5).all():
        raise ValueError("Inconsistent context units.")
    expected = pd.MultiIndex.from_product(
        [seeds, contexts, HORIZONS, vm_ids], names=keys
    )
    actual = pd.MultiIndex.from_frame(frame[keys])
    if not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError(f"Incomplete or duplicate {split} seed/context/horizon/VM grid.")
    numeric = frame[["samples", "MAE_GB", "RMSE_GB", "EWMA_MAE_GB"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (numeric[:, 0] <= 0).any() or (numeric[:, 1:] < 0).any():
        raise ValueError("Invalid sample counts or error metrics.")
    if not np.equal(numeric[:, 0], np.floor(numeric[:, 0])).all():
        raise ValueError("Noninteger sample counts.")
    for _, group in frame.groupby(["horizon_minutes", "vm_id"], sort=False):
        if group["samples"].nunique() != 1:
            raise ValueError("Matched windows have different sample counts.")
        ewma = group["EWMA_MAE_GB"].to_numpy(float)
        if not np.allclose(ewma, ewma[0], rtol=EWMA_RTOL, atol=EWMA_ATOL_GB):
            raise ValueError("EWMA reference differs across matched trials.")
    if not (frame["model_beats_EWMA"] == (frame["MAE_GB"] < frame["EWMA_MAE_GB"])).all():
        raise ValueError("Inconsistent VM win indicators.")
    return frame.sort_values(keys).reset_index(drop=True)


def select_on_validation(frame: pd.DataFrame) -> tuple[int, dict[str, float]]:
    # Full grid validation guarantees equal weighting within each horizon.
    scores = frame.groupby(["context_steps", "seed", "horizon_minutes"])["MAE_GB"].mean()
    scores = scores.groupby("context_steps").mean().sort_index()
    # Deterministic tie break: shorter history.
    selected = int(scores.idxmin())
    return selected, {str(int(k) * 5): float(v) for k, v in scores.items()}


def trial_directory(parent: Path, seed: int, steps: int) -> Path:
    return parent / f"context-train-{seed}-{steps}"


def train_one(seed: int, steps: int, epochs: int, parent: Path) -> None:
    import torch
    import train_memory_feature_ablation_1139 as ablation
    import train_memory_context_ablation_1139 as context

    if seed not in SEEDS or steps not in CONTEXTS:
        raise ValueError("Unexpected planned seed/context pair.")
    output = trial_directory(parent, seed, steps)
    output.mkdir(parents=True, exist_ok=True)
    ablation.seed_everything(seed)
    data = ablation.load_project_data()
    context.SEED = seed
    context.ROOT = output.resolve()
    model, training = context.train_context_model(data, steps, epochs)
    rows = context.evaluate_context(model, data, steps, "validation")
    validation = pd.DataFrame(rows).assign(seed=seed)
    validation = assert_trial_grid(validation, "validation", read_split_ids("validation"), (seed,), (steps,))
    metrics_file = output / "validation.csv"
    model_file = output / "model.pt"
    validation.to_csv(metrics_file, index=False)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_file)
    # Use a relative name so the artifact can be moved independently.
    training["checkpoint"] = model_file.name
    json_write(output / "training.json", {
        "training": training,
        "epochs_requested": epochs,
        "prepared_manifest_sha256": sha256(CHECKSUM),
        "validation_sha256": sha256(metrics_file),
        "model_sha256": sha256(model_file),
    })
    print(f"Completed validation/checkpoint artifact: seed={seed}, context={steps * 5}m")


def load_trials(parent: Path, epochs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, training = [], []
    manifest = sha256(CHECKSUM)
    for seed in SEEDS:
        for steps in CONTEXTS:
            root = trial_directory(parent, seed, steps)
            record = json.loads((root / "training.json").read_text())
            item = record["training"]
            if (item["seed"], item["context_steps"], record["epochs_requested"]) != (seed, steps, epochs):
                raise ValueError(f"Incorrect trial metadata: {root}")
            if record["prepared_manifest_sha256"] != manifest:
                raise ValueError(f"Prepared dataset mismatch: {root}")
            for filename, key in (("validation.csv", "validation_sha256"), ("model.pt", "model_sha256")):
                if sha256(root / filename) != record[key]:
                    raise ValueError(f"Corrupt trial artifact: {root / filename}")
            frame = pd.read_csv(root / "validation.csv", dtype={"vm_id": str})
            frames.append(assert_trial_grid(frame, "validation", read_split_ids("validation"), (seed,), (steps,)))
            training.append(item)
    complete = assert_trial_grid(pd.concat(frames, ignore_index=True), "validation", read_split_ids("validation"), SEEDS, CONTEXTS)
    train_df = pd.DataFrame(training)
    for name in ("training_examples", "validation_monitor_examples"):
        if train_df[name].nunique() != 1:
            raise ValueError(f"Unmatched {name} across contexts/seeds.")
    return complete, train_df


def validation_contrasts(frame: pd.DataFrame, robust, reps: int) -> pd.DataFrame:
    """Paired context comparisons, on validation only (not test)."""
    rows = []
    for horizon in HORIZONS:
        matrix = frame.loc[frame.horizon_minutes == horizon].pivot(
            index=["seed", "vm_id"], columns="context_steps", values="MAE_GB"
        )
        difference = (matrix[12] - matrix[24]).unstack("vm_id").to_numpy()
        low, high = robust.hierarchical_bootstrap(
            difference, reps, robust.BOOTSTRAP_SEED + 1000 + horizon, len(HORIZONS)
        )
        mean60 = float(matrix[12].mean())
        mean120 = float(matrix[24].mean())
        rows.append({
            "horizon_minutes": horizon, "seeds": len(SEEDS),
            "validation_vms": difference.shape[1], "bootstrap_repetitions": reps,
            "context_60m_macro_VM_MAE_GB": mean60,
            "context_120m_macro_VM_MAE_GB": mean120,
            "120m_MAE_reduction_vs_60m_GB": float(difference.mean()),
            "120m_improvement_vs_60m_pct": 100 * float(difference.mean()) / max(mean60, 1e-12),
            "bonferroni_CI_lower_reduction_GB": low,
            "bonferroni_CI_upper_reduction_GB": high,
            "corrected_CI_excludes_zero": bool(low > 0 or high < 0),
        })
    return pd.DataFrame(rows)


def select_trials(parent: Path, epochs: int, reps: int) -> None:
    import train_memory_context_seed_stability_1139 as robust
    METRICS.mkdir(parents=True, exist_ok=True)
    frame, training = load_trials(parent, epochs)
    summary, by_horizon, by_seed, old_selected = robust.validation_summaries(frame)
    selected, scores = select_on_validation(frame)
    if old_selected != selected and scores["60"] != scores["120"]:
        raise ValueError("Selection rules disagree.")
    summary["selected_on_validation"] = summary.context_steps == selected
    outputs = {
        "validation_per_vm": frame, "validation_summary": summary,
        "validation_by_seed_horizon": by_horizon, "validation_by_seed": by_seed,
        "validation_context_bootstrap": validation_contrasts(frame, robust, reps),
        "training": training,
    }
    for name, table in outputs.items():
        table.to_csv(metric_path(name), index=False)
    ewma_ranges = frame.groupby(["horizon_minutes", "vm_id"])["EWMA_MAE_GB"].agg(["min", "max"])
    drift = float((ewma_ranges["max"] - ewma_ranges["min"]).max())
    print(f"Maximum cross-trial EWMA drift: {drift:.12g} GB (float32 tolerance verified)")
    config = {
        "source_training_run_id": os.environ.get("SOURCE_TRAINING_RUN_ID", os.environ.get("GITHUB_RUN_ID", "local")),
        "validation_EWMA_matching_rtol": EWMA_RTOL,
        "validation_EWMA_matching_atol_GB": EWMA_ATOL_GB,
        "validation_EWMA_max_cross_trial_range_GB": drift,
        "experiment": "memory_tcn_60m_vs_120m_context_multi_seed",
        "feature_set": "all_usage_features", "selected_context_steps": selected,
        "selected_context_minutes": selected * 5, "candidate_context_steps": list(CONTEXTS),
        "validation_selection_scores_macro_VM_MAE_GB": scores,
        "selection_metric": "equal_weight_validation_macro_VM_MAE_over_seeds_and_horizons",
        "tie_break": "shorter_context", "seeds": list(SEEDS),
        "epochs_max": epochs, "bootstrap_repetitions": reps,
        "horizons_minutes": list(HORIZONS), "common_window_eligibility_context_steps": 24,
        "ewma_reference_context_minutes": 60, "test_used_for_context_selection": False,
        "prepared_manifest_sha256": sha256(CHECKSUM),
        "validation_per_vm_sha256": sha256(metric_path("validation_per_vm")),
        "selected_checkpoint_sha256_by_seed": {
            str(seed): sha256(trial_directory(parent, seed, selected) / "model.pt") for seed in SEEDS
        },
        "dataset_archive_sha256": (METRICS / "experiment_dataset_sha256.txt").read_text().split()[0],
        "note": "Same held-out cohort as earlier experiments; not an independent external test.",
    }
    json_write(METRICS / (PREFIX + "selection_1139_v1.json"), config)
    print(summary.to_string(index=False))
    print(outputs["validation_context_bootstrap"].to_string(index=False))
    print(f"Context selected using validation only: {selected * 5}m; scores={scores}")


def evaluate_selected(parent: Path, epochs: int, reps: int) -> None:
    import torch
    import train_memory_feature_ablation_1139 as ablation
    import train_memory_context_ablation_1139 as context
    import train_memory_context_seed_stability_1139 as robust

    path = METRICS / (PREFIX + "selection_1139_v1.json")
    config = json.loads(path.read_text())
    selected = int(config["selected_context_steps"])
    if selected not in CONTEXTS or config["seeds"] != list(SEEDS) or config["epochs_max"] != epochs or config["bootstrap_repetitions"] != reps:
        raise ValueError("Selection config does not match planned experiment.")
    if config["prepared_manifest_sha256"] != sha256(CHECKSUM):
        raise ValueError("Selection originates from different prepared dataset.")
    frame, _ = load_trials(parent, epochs)
    validated = pd.read_csv(metric_path("validation_per_vm"), dtype={"vm_id": str})
    if config["validation_per_vm_sha256"] != sha256(metric_path("validation_per_vm")):
        raise ValueError("Validation selection evidence has changed.")
    pd.testing.assert_frame_equal(frame, validated, check_exact=False, rtol=1e-12, atol=1e-12)
    if select_on_validation(frame)[0] != selected:
        raise ValueError("Selected context does not match validation results.")
    ablation.seed_everything(ablation.SEED)
    data = ablation.load_project_data()
    rows = []
    for seed in SEEDS:
        model_file = trial_directory(parent, seed, selected) / "model.pt"
        if sha256(model_file) != config["selected_checkpoint_sha256_by_seed"][str(seed)]:
            raise ValueError("Selected checkpoint changed after selection.")
        model = ablation.MemoryOnlyTCN(
            n_features=len(context.SELECTED_FEATURES), lookback=selected,
            forecast_steps=ablation.FORECAST_STEPS, channels=64, kernel_size=3, dropout=0.1,
        ).to(torch.device("cpu"))
        model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
        model.eval()
        rows.extend(dict(row, seed=seed) for row in context.evaluate_context(model, data, selected, "test"))
        del model
    test = assert_trial_grid(pd.DataFrame(rows), "test", read_split_ids("test"), SEEDS, (selected,))
    by_seed = robust.build_test_seed_summary(test)
    overall = robust.build_test_overall_summary(by_seed)
    bootstrap = robust.test_hierarchical_comparisons(test, list(SEEDS), reps, selected)
    for name, table in (("selected_test_per_vm", test), ("selected_test_by_seed", by_seed),
                        ("selected_test_summary", overall), ("selected_test_bootstrap", bootstrap)):
        table.to_csv(metric_path(name), index=False)
    config["test_evaluated_contexts"] = [selected * 5]
    config["test_vms"] = len(read_split_ids("test"))
    config["test_bootstrap_unit"] = "hierarchical_seed_and_VM"
    json_write(METRICS / "memory_context_seed_stability_config_1139_v1.json", config)
    archive_path = METRICS / "memory_context_seed_stability_results_1139_v1.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zipout:
        for file in sorted(METRICS.glob(PREFIX + "*")):
            if file.suffix in {".csv", ".json"}:
                zipout.write(file, file.name)
        for file in (CHECKSUM, METRICS / "experiment_dataset_sha256.txt"):
            zipout.write(file, file.name)
    print("HELD-OUT TEST RESULTS — VALIDATION-SELECTED CONTEXT")
    print(overall.to_string(index=False))
    print("HIERARCHICAL PAIRED BOOTSTRAP — SELECTED TCN VS EWMA")
    print(bootstrap.to_string(index=False))
    print(f"Saved {archive_path}; only the selected context was test-evaluated.")


def self_test() -> None:
    ids = ["1", "2", "3"]
    rows = [
        {"split": "validation", "seed": seed, "context_steps": steps, "context_minutes": 5 * steps,
         "feature_set": "all_usage_features", "vm_id": vm, "horizon_minutes": horizon,
         "samples": 100, "MAE_GB": 0.08 if steps == 24 else 0.09,
         "RMSE_GB": 0.11, "EWMA_MAE_GB": 0.10, "model_beats_EWMA": True}
        for seed in SEEDS for steps in CONTEXTS for horizon in HORIZONS for vm in ids
    ]
    frame = pd.DataFrame(rows)
    valid = assert_trial_grid(frame, "validation", ids, SEEDS, CONTEXTS)
    assert select_on_validation(valid)[0] == 24
    # Identical float32-input computations on separate CPU runners may differ
    # in the final rounding digits. Accept tiny drift but reject real drift.
    near = frame.assign(EWMA_MAE_GB=np.where(frame.index == 0, 0.100000023, 0.10))
    assert_trial_grid(near, "validation", ids, SEEDS, CONTEXTS)
    tied = valid.assign(MAE_GB=0.09)
    assert select_on_validation(tied)[0] == 12
    for bad in (frame.iloc[:-1], pd.concat([frame, frame.iloc[[0]]]),
                frame.assign(samples=np.where(frame.index == 0, 101, 100)),
                frame.assign(EWMA_MAE_GB=np.where(frame.index == 0, 0.12, 0.10)),
                frame.assign(split="test")):
        try:
            assert_trial_grid(bad, "validation", ids, SEEDS, CONTEXTS)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid matrix accepted")
    print("PASS complete-grid, paired baseline/sample, selection, tie and rejection tests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "select", "test"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--context-steps", type=int)
    parser.add_argument("--matrix-dir", type=Path, default=ROOT / "matrix_runs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bootstrap-reps", type=int, default=50_000)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.epochs < 1 or args.bootstrap_reps < 1000:
        parser.error("Invalid epochs or bootstrap repetitions.")
    if args.mode == "train":
        if args.seed not in SEEDS or args.context_steps not in CONTEXTS:
            parser.error("Training requires one planned seed and context.")
        train_one(args.seed, args.context_steps, args.epochs, args.matrix_dir)
    elif args.mode == "select":
        select_trials(args.matrix_dir, args.epochs, args.bootstrap_reps)
    elif args.mode == "test":
        evaluate_selected(args.matrix_dir, args.epochs, args.bootstrap_reps)
    else:
        parser.error("Specify --mode or --self-test.")


if __name__ == "__main__":
    main()
