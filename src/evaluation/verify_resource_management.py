"""Verify archived downstream evidence without data, PyTorch or model fitting.

Recompute the forecast/allocation summaries and paired VM bootstrap from the
original per-VM CSV bytes (stored losslessly as gzip). Check source identity,
cohort membership, validation-only selection evidence and artifact hashes.
Alert ranking metrics are hash-checked, not recomputed: full predictions
are needed for that. --artifact-zip verifies the optional complete backup.

Run from the repo root:
    python src/evaluation/verify_resource_management.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
METRICS = ROOT / "results/metrics/resource_management_1139_v1"
PLOTS = ROOT / "results/plots/resource_management_1139_v1"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"vm_id": str, "nominal_upper_coverage": str},
                       keep_default_na=False)


def matching_table(actual: pd.DataFrame, expected: pd.DataFrame, name: str) -> None:
    pd.testing.assert_frame_equal(actual[expected.columns].reset_index(drop=True),
                                  expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=False,
                                  rtol=2e-8, atol=2e-9)
    print(f"PASS {name}: {len(expected)} rows reproduced")


def validate_groups(frame: pd.DataFrame, keys: list[str], vm_ids: set[str],
                    group_count: int, blocks: int) -> None:
    require(not frame.duplicated(keys + ["vm_id"]).any(), "Duplicate VM/group")
    block_counts = None
    groups = list(frame.groupby(keys, sort=True))
    require(len(groups) == group_count, "Unexpected number of experiment groups")
    for key, group in groups:
        require(set(group.vm_id) == vm_ids, f"VM cohort mismatch: {key}")
        this = group.set_index("vm_id").blocks.sort_index()
        require((this > 0).all() and (this <= 216).all() and this.sum() == blocks,
                f"Block coverage mismatch: {key}")
        if block_counts is None:
            block_counts = this
        else:
            pd.testing.assert_series_equal(block_counts, this)


def bootstrap(diff: np.ndarray, reps: int, family: int, seed: int) -> tuple[float, float]:
    """The frozen experiment resamples whole VMs, not individual hours."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, reps, 500):
        indices = rng.integers(len(diff), size=(min(500, reps-i), len(diff)))
        samples.append(diff[indices].mean(axis=1))
    return tuple(np.quantile(np.concatenate(samples), [.025/family, 1-.025/family]))


def verify(artifact_zip: Path | None = None) -> None:
    provenance = load_json(METRICS / "artifact_provenance.json")
    source_hashes = provenance["artifact_files_sha256"]
    checked = 0
    for name, sha in source_hashes.items():
        rel = Path(name)
        if rel.parts[0] == "metrics":
            path = METRICS / rel.name
            raw = (gzip.decompress(path.with_suffix(".csv.gz").read_bytes())
                   if rel.name in {"forecast_per_vm.csv", "allocation_per_vm.csv"}
                   else path.read_bytes())
        elif rel.parts[0] == "plots":
            raw = (PLOTS / rel.name).read_bytes()
        else:
            # The large per-window prediction archive is intentionally external.
            require(rel.parts[0] == "predictions", f"Unrecognized archive path: {name}")
            continue
        require(digest(raw) == sha, f"Archived original bytes changed: {name}")
        checked += 1
    require(checked == 10, "Expected 10 committed original artifact components")
    print("PASS original CSV, protocol and plot byte hashes (including decompressed per-VM CSVs)")
    if artifact_zip is not None:
        require(digest(artifact_zip.read_bytes()) == provenance["artifact_sha256"],
                "Full artifact ZIP hash mismatch")
        with zipfile.ZipFile(artifact_zip) as z:
            require(z.testzip() is None and set(z.namelist()) == set(source_hashes),
                    "Artifact ZIP integrity/entry mismatch")
            for name, sha in source_hashes.items():
                require(digest(z.read(name)) == sha, f"Artifact ZIP component mismatch: {name}")
        print("PASS complete external artifact ZIP and all component hashes")

    cfg = load_json(METRICS / "protocol.json")
    selection_file = ROOT / "results/metrics/memory_context_seed_selection_1139_v1.json"
    manifest_file = ROOT / "results/metrics/context_prepared_sha256.txt"
    selection = load_json(selection_file)
    require(digest(selection_file.read_bytes()) == cfg["source_selection_sha256"]
            and digest(manifest_file.read_bytes()) == cfg["source_manifest_sha256"]
            and cfg["source_manifest_sha256"] == selection["prepared_manifest_sha256"],
            "Source selection/prepared input identity mismatch")
    require(cfg["archived_seeds"] == selection["seeds"] and
            cfg["context_minutes"] == selection["selected_context_minutes"] == 120,
            "Wrong frozen seed/context")
    split = load_json(ROOT / "results/cross_vm_split_1139_v3.json")
    val = np.array(sorted(map(str, split["validation_vm_ids"])))
    test = set(map(str, split["test_vm_ids"]))
    original_training = set(map(str, split["train_vm_ids"]))
    require(len(val) == len(test) == 171 and len(original_training) == 797 and
            not set(val) & test and not original_training & (set(val) | test),
            "Invalid original cohorts")
    perm = np.random.default_rng(cfg["seed"]).permutation(val)
    for role, expected in zip(("fit", "tune", "calibration"), np.split(perm, 3)):
        require(set(cfg["role_vm_ids"][role]) == set(expected), f"Validation partition changed: {role}")
    require(set(cfg["role_vm_ids"]["test"]) == test, "Test cohort changed")
    positive = test - set(cfg["test_vms_without_positive_capacity"])
    require(len(positive) == cfg["positive_capacity_test_vms"] == 162, "Capacity cohort mismatch")
    require(cfg["role_block_counts"] == {"fit":11941, "tune":12015, "calibration":11919, "test":35627},
            "Block counts changed")
    print("PASS disjoint fit/tune/calibration VM groups, original test cohort and positive-capacity subset")

    methods = cfg["candidate_methods"]
    targets = cfg["forecast_targets"]
    require(methods == ["ewma", "persistence", "tcn_ensemble", "equal_blend", "fixed_blend", "adaptive_blend"]
            and targets == ["15m", "30m", "60m", "peak60m"], "Unplanned candidates or targets")
    for target in targets:
        entry = cfg["targets"][target]
        scores = entry["selection_tune_macro_MAE_GB"]
        require(set(scores) == set(methods) and np.isfinite(list(scores.values())).all(),
                f"Invalid tune scores: {target}")
        require(min(methods, key=scores.__getitem__) == entry["selected_method"],
                f"Selection does not match validation-only score: {target}")
    print("PASS validation-only candidate selection evidence")

    forecasts = read_csv(METRICS / "forecast_per_vm.csv.gz")
    require(np.isfinite(forecasts.select_dtypes(include="number")).all().all(), "Nonfinite forecast metrics")
    validate_groups(forecasts, ["target", "method", "interval"], test, 28,
                    cfg["role_block_counts"]["test"])
    require((forecasts[["MAE_GB", "RMSE_GB", "interval_width_GB"]] >= 0).all().all(),
            "Negative forecast error or width")
    require(forecasts[["interval_coverage","upper_coverage"]].apply(
        lambda col: col.between(0, 1)).all().all(), "Coverage outside [0,1]")
    fs = forecasts.groupby(["target", "method", "interval"], as_index=False).agg(
        VMs=("vm_id","nunique"), blocks=("blocks","sum"), macro_MAE_GB=("MAE_GB","mean"),
        macro_RMSE_GB=("RMSE_GB","mean"), macro_interval_coverage=("interval_coverage","mean"),
        macro_upper_coverage=("upper_coverage","mean"), macro_interval_width_GB=("interval_width_GB","mean"))
    matching_table(fs, read_csv(METRICS / "forecast_summary.csv"), "forecast summary")

    allocation = read_csv(METRICS / "allocation_per_vm.csv.gz")
    require(np.isfinite(allocation.select_dtypes(include="number")).all().all(), "Nonfinite allocation metrics")
    validate_groups(allocation, ["policy", "nominal_upper_coverage"], positive, 25,
                    cfg["positive_capacity_test_blocks"])
    require(allocation[["block_shortfall_rate", "sample_shortfall_rate"]].apply(
        lambda col: col.between(0,1)).all().all(), "Invalid simulated shortfall probability")
    require((allocation.resizing_operations <= allocation.resize_opportunities).all()
            and (allocation.resize_opportunities < allocation.blocks).all(), "Invalid resizing counts")
    for key in ["allocated_GB_hours","excess_GB_hours","shortfall_GB_hours","mean_demand_GB"]:
        require((allocation[key] >= 0).all(), f"Negative allocation metric: {key}")
    # For any demand and allocation: excess - shortfall = allocation - demand.
    np.testing.assert_allclose(allocation.excess_GB_hours - allocation.shortfall_GB_hours,
                               allocation.allocated_GB_hours-allocation.mean_demand_GB*allocation.blocks,
                               rtol=3e-5, atol=2e-4)
    np.testing.assert_allclose(allocation.mean_allocated_GB*allocation.blocks,
                               allocation.allocated_GB_hours, rtol=3e-5, atol=2e-4)
    a = allocation.groupby(["policy","nominal_upper_coverage"], as_index=False).agg(
        VMs=("vm_id","nunique"), blocks=("blocks","sum"),
        allocated_GB_hours=("allocated_GB_hours","sum"), excess_GB_hours=("excess_GB_hours","sum"),
        shortfall_GB_hours=("shortfall_GB_hours","sum"),
        macro_mean_allocated_GB=("mean_allocated_GB","mean"),
        macro_block_shortfall_rate=("block_shortfall_rate","mean"),
        macro_sample_shortfall_rate=("sample_shortfall_rate","mean"),
        resizing_operations=("resizing_operations","sum"), resize_opportunities=("resize_opportunities","sum"))
    baseline = a.loc[a.policy=="observed_origin_capacity","allocated_GB_hours"].iloc[0]
    a["allocated_GB_hours_reduction_vs_observed_pct"] = 100*(1-a.allocated_GB_hours/baseline)
    matching_table(a, read_csv(METRICS / "allocation_summary.csv"), "allocation summary")

    contrasts = []
    for target in targets:
        method = cfg["targets"][target]["selected_method"]
        rows = forecasts[(forecasts.target==target)&(forecasts.interval=="constant_residual")]
        pivot = rows.pivot(index="vm_id",columns="method",values="MAE_GB")
        for ref in ("ewma","tcn_ensemble"):
            contrasts.append(("forecast_MAE_GB",target,method,ref,(pivot[ref]-pivot[method]).to_numpy()))
    at95 = allocation[allocation.nominal_upper_coverage=="95"]
    for method in ("selected","selected_spread_scaled"):
        for metric in ("excess_GB_hours_per_hour","block_shortfall_rate","shortfall_GB_hours_per_hour"):
            pivot = at95.pivot(index="vm_id",columns="policy",values=metric)
            contrasts.append((metric,"peak60m",method,"ewma",(pivot.ewma-pivot[method]).to_numpy()))
    require(len(contrasts)==14 and cfg["bootstrap_repetitions"]==10000, "Unexpected bootstrap family")
    ci=[]
    for i,(metric,target,method,ref,diff) in enumerate(contrasts):
        lo,hi=bootstrap(diff,cfg["bootstrap_repetitions"],len(contrasts),cfg["seed"]+i)
        ci.append(dict(metric=metric,target=target,method=method,baseline=ref,VMs=len(diff),
                       mean_baseline_minus_method=diff.mean(),CI_lower=lo,CI_upper=hi,
                       family_size=len(contrasts)))
    matching_table(pd.DataFrame(ci),read_csv(METRICS / "paired_vm_bootstrap.csv"),"paired VM bootstrap")

    cal = read_csv(METRICS / "calibration.csv")
    require(len(cal)==52 and (cal.lower_residual_quantile <= 0).all() and
            (cal.upper_residual_quantile >= 0).all(), "Calibration records invalid")
    alerts = read_csv(METRICS / "alert_summary.csv")
    require(len(alerts)==8 and (alerts.blocks==cfg["positive_capacity_test_blocks"]).all()
            and (alerts.positive_blocks==135).all(), "Alert cohort mismatch")
    np.testing.assert_allclose(alerts.prevalence,alerts.positive_blocks/alerts.blocks)
    pr = alerts.precision * alerts.recall
    denom = alerts.precision + alerts.recall
    np.testing.assert_allclose(alerts.F1,np.divide(2*pr,denom,out=np.zeros(len(alerts)),where=denom>0))
    print("PASS calibration and alert-record sanity checks (full per-window replay needed to recompute ranking metrics)")
    print("RESOURCE MANAGEMENT EVIDENCE VERIFICATION PASSED")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-zip",type=Path,help="Optional original complete result ZIP")
    verify(parser.parse_args().artifact_zip)
