"""Validation-only adaptive TCN/EWMA fusion and trace-replay allocation study.

All candidates, calibration levels, alert threshold and rounding are fixed
before test evaluation. The frozen forecasting models have already used the
validation cohort for early stopping; these are empirical prediction bounds,
not distribution-free guarantees. The test cohort was reused in earlier work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
from sklearn.tree import DecisionTreeRegressor

ROOT = Path.cwd()
INPUT = ROOT / "results/predictions/resource_management_blocks_1139_v1.npz"
OUT = ROOT / "results/metrics/resource_management_1139_v1"
TARGETS = ("15m", "30m", "60m", "peak60m")
METHODS = ("ewma", "persistence", "tcn_ensemble", "equal_blend", "fixed_blend", "adaptive_blend")
LEVELS = (.90, .95, .99)
ALERT_THRESHOLD = .80
QUANTUM_GB = .25
SCALE_FLOOR_GB = .05
RNG_SEED = 20261228
BOOTSTRAPS = 10000


def vm_weights(ids: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def macro_mae(y: np.ndarray, pred: np.ndarray, ids: np.ndarray) -> float:
    return float(np.average(np.abs(y - pred), weights=vm_weights(ids)))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if not 0 <= quantile <= 1 or len(values) == 0 or len(values) != len(weights):
        raise ValueError("Bad quantile input")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Nonfinite/nonpositive quantile input")
    order = np.argsort(values, kind="stable")
    cumul = np.cumsum(weights[order])
    return float(values[order[min(np.searchsorted(cumul, quantile * cumul[-1], side="left"), len(order) - 1)]])


def partition(d: dict) -> dict[str, np.ndarray]:
    val = np.unique(d["vm_id"][d["split"] == "validation"])
    test = np.unique(d["vm_id"][d["split"] == "test"])
    if len(val) != 171 or len(test) != 171 or np.intersect1d(val, test).size:
        raise ValueError("Expected disjoint original 171 validation and 171 test VMs")
    shuffled = np.random.default_rng(RNG_SEED).permutation(val)
    roles = {}
    for role, chosen in zip(("fit", "tune", "calibration"), np.split(shuffled, 3)):
        roles[role] = (d["split"] == "validation") & np.isin(d["vm_id"], chosen)
    roles["test"] = d["split"] == "test"
    assert np.stack(list(roles.values())).sum(axis=0).min() == 1
    assert np.stack(list(roles.values())).sum(axis=0).max() == 1
    return roles


def target_arrays(d: dict, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed = d["seed_predictions"].astype(np.float64)
    # The peak forecast is the maximum of the mean predicted trajectory;
    # the seed dispersion is over each individual seed's peak forecast.
    if target == "peak60m":
        return d["actual"].max(1), seed.mean(1).max(1), seed.max(2).std(1)
    step = {"15m": 2, "30m": 5, "60m": 11}[target]
    return d["actual"][:, step], seed[:, :, step].mean(1), seed[:, :, step].std(1)


def gate_features(d: dict, tcn: np.ndarray, spread: np.ndarray) -> np.ndarray:
    return np.column_stack([d[k] for k in (
        "persistence", "ewma", "capacity", "mean_history", "std_history",
        "range_history", "trend_history")] + [tcn, spread, tcn - d["ewma"]])


def fit_candidates(d: dict, roles: dict, y: np.ndarray, tcn: np.ndarray,
                   spread: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    # This function obtains outcomes only through fit/tune masks; test outcome
    # rows are never used by the gate, fixed weight or candidate selection.
    e = d["ewma"]
    fit, tune = roles["fit"], roles["tune"]
    ids = d["vm_id"]
    delta = tcn - e
    grid = np.linspace(0, 1, 21)
    losses = [macro_mae(y[fit], (e + a * delta)[fit], ids[fit]) for a in grid]
    weight = float(grid[int(np.argmin(losses))])
    candidates = {
        "ewma": e, "persistence": d["persistence"], "tcn_ensemble": tcn,
        "equal_blend": e + .5 * delta, "fixed_blend": e + weight * delta,
    }
    features = gate_features(d, tcn, spread)
    usable = fit & (np.abs(delta) > 1e-8)
    if usable.sum() < 200:
        raise ValueError("Too few distinguishable training forecasts for the predeclared gate")
    ideal = np.clip((y[usable] - e[usable]) / delta[usable], 0, 1)
    # For a convex mixture, absolute error is proportional to |TCN-EWMA|
    # times distance from the ideal mixture weight. Fit a shallow regression
    # tree to that bounded target; the tune set selects the final predictor.
    gate = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=RNG_SEED)
    gate.fit(features[usable], ideal,
             sample_weight=vm_weights(ids[usable]) * np.abs(delta[usable]))
    alpha = np.clip(gate.predict(features), 0, 1)
    candidates["adaptive_blend"] = e + alpha * delta
    tune_loss = {name: macro_mae(y[tune], pred[tune], ids[tune])
                 for name, pred in candidates.items()}
    selected = min(METHODS, key=lambda name: tune_loss[name])
    tree = gate.tree_
    cfg = {"fixed_tcn_weight": weight, "selection_tune_macro_MAE_GB": tune_loss,
           "selected_method": selected, "gate_depth": int(gate.get_depth()),
           "gate_leaves": int(gate.get_n_leaves()), "gate_features": [
               "persistence", "ewma", "capacity", "mean_history", "std_history",
               "range_history", "trend_history", "tcn", "seed_spread", "tcn_minus_ewma"],
           "gate_tree": {"children_left": tree.children_left.tolist(),
                         "children_right": tree.children_right.tolist(),
                         "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                         "value": tree.value.reshape(-1).tolist()}}
    return candidates, cfg


def bounds(y_cal: np.ndarray, pred_cal: np.ndarray, weights: np.ndarray,
           scale_cal: np.ndarray, pred: np.ndarray, scale: np.ndarray,
           upper_level: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    residual = (y_cal - pred_cal) / scale_cal
    low = min(0., weighted_quantile(residual, weights, 1 - upper_level))
    high = max(0., weighted_quantile(residual, weights, upper_level))
    return np.maximum(0., pred + low * scale), np.maximum(0., pred + high * scale), low, high


def per_vm_forecast(ids: np.ndarray, actual: np.ndarray, pred: np.ndarray,
                    lo: np.ndarray, hi: np.ndarray, target: str, method: str,
                    interval: str) -> pd.DataFrame:
    frame = pd.DataFrame({"vm_id": ids, "mae": abs(actual-pred),
                          "squared_error": (actual-pred)**2,
                          "inside": (actual >= lo) & (actual <= hi),
                          "upper_covered": actual <= hi,
                          "interval_width_GB": hi-lo})
    out = frame.groupby("vm_id", sort=True).agg(
        blocks=("mae", "size"), MAE_GB=("mae", "mean"), MSE=("squared_error", "mean"),
        interval_coverage=("inside", "mean"), upper_coverage=("upper_covered", "mean"),
        interval_width_GB=("interval_width_GB", "mean")).reset_index()
    out["RMSE_GB"] = np.sqrt(out.pop("MSE"))
    return out.assign(target=target, method=method, interval=interval)


def round_allocation(upper: np.ndarray) -> np.ndarray:
    # Explicit hypothetical sizing granularity; observed capacity is unrounded.
    return np.maximum(QUANTUM_GB, np.ceil(np.maximum(0., upper)/QUANTUM_GB)*QUANTUM_GB)


def allocation_per_vm(ids: np.ndarray, origin: np.ndarray, actual: np.ndarray,
                      allocation: np.ndarray, policy: str, nominal: str) -> pd.DataFrame:
    if actual.shape != (len(ids), 12) or len(origin) != len(ids) or len(allocation) != len(ids):
        raise ValueError("Block shape mismatch")
    gap = allocation[:, None] - actual
    # Each non-overlapping block is one hour. 1/12 h per five-minute sample.
    frame = pd.DataFrame({"vm_id": ids, "origin": origin, "allocated_GB": allocation,
                          "demand_mean_GB": actual.mean(1), "excess_GB_hours": np.maximum(gap, 0).mean(1),
                          "shortfall_GB_hours": np.maximum(-gap, 0).mean(1),
                          "block_shortfall": (gap < -1e-7).any(1),
                          "sample_shortfall": (gap < -1e-7).mean(1)})
    frame = frame.sort_values(["vm_id", "origin"]).reset_index(drop=True)
    adjacent = frame.vm_id.eq(frame.vm_id.shift()) & frame.origin.diff().eq(12)
    frame["resize"] = adjacent & frame.allocated_GB.diff().abs().gt(1e-7)
    frame["resize_opportunity"] = adjacent
    out = frame.groupby("vm_id", sort=True).agg(
        blocks=("origin", "size"), allocated_GB_hours=("allocated_GB", "sum"),
        mean_allocated_GB=("allocated_GB", "mean"),
        excess_GB_hours=("excess_GB_hours", "sum"),
        shortfall_GB_hours=("shortfall_GB_hours", "sum"),
        block_shortfall_rate=("block_shortfall", "mean"),
        sample_shortfall_rate=("sample_shortfall", "mean"),
        mean_demand_GB=("demand_mean_GB", "mean"),
        resizing_operations=("resize", "sum"), resize_opportunities=("resize_opportunity", "sum")).reset_index()
    out["excess_GB_hours_per_hour"] = out.excess_GB_hours / out.blocks
    out["shortfall_GB_hours_per_hour"] = out.shortfall_GB_hours / out.blocks
    return out.assign(policy=policy, nominal_upper_coverage=nominal)


def alert_row(actual_peak: np.ndarray, capacity: np.ndarray, score_peak: np.ndarray,
              name: str) -> dict:
    # Hypothetical high-utilization event relative to capacity known at origin,
    # not an observed SLA breach. The outcome uses future measured peak only.
    label = actual_peak >= ALERT_THRESHOLD * capacity
    score = score_peak / capacity
    pred = score >= ALERT_THRESHOLD
    p, r, f, _ = precision_recall_fscore_support(label, pred, average="binary", zero_division=0)
    return dict(method=name, blocks=len(label), positive_blocks=int(label.sum()),
                prevalence=float(label.mean()), threshold_utilization=ALERT_THRESHOLD,
                precision=float(p), recall=float(r), F1=float(f),
                false_positive_rate=float(pred[~label].mean()) if (~label).any() else None,
                PR_AUC_average_precision=float(average_precision_score(label, score)) if label.any() else None,
                ROC_AUC=float(roc_auc_score(label, score)) if label.any() and (~label).any() else None)


def paired_ci(delta: np.ndarray, family: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = np.concatenate([delta[rng.integers(len(delta), size=(min(500, BOOTSTRAPS-i),len(delta)))].mean(1)
                            for i in range(0, BOOTSTRAPS, 500)])
    return tuple(float(x) for x in np.quantile(draws, [.025/family, 1-.025/family]))


def evaluate(d: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    roles = partition(d)
    ids = d["vm_id"]
    fit, tune, cal, test = (roles[r] for r in ("fit", "tune", "calibration", "test"))
    if len(np.unique(np.stack([d["vm_id"][test], d["origin"][test].astype(str)], axis=1), axis=0)) != test.sum():
        raise ValueError("Duplicate test blocks")
    weights_cal = vm_weights(ids[cal])
    positive_cal = cal & (d["capacity"] > 0)
    positive_test = test & (d["capacity"] > 0)
    weights_positive_cal = vm_weights(ids[positive_cal])
    if not positive_cal.any() or not positive_test.any():
        raise ValueError("No positive-capacity blocks for allocation simulation")
    cfg = {"dataset": "Bitbrains FastStorage 1139vm_v3", "seed": RNG_SEED,
           "source_manifest_sha256": str(d["manifest_sha256"]), "source_selection_sha256": str(d["selection_sha256"]),
           "archived_seeds": d["seeds"].tolist(), "context_minutes": 120,
           "block_minutes": 60, "target_buckets_per_block": 12,
           "role_vm_ids": {role: sorted(np.unique(ids[mask]).tolist()) for role, mask in roles.items()},
           "role_block_counts": {role: int(mask.sum()) for role, mask in roles.items()},
           "positive_capacity_calibration_blocks": int(positive_cal.sum()),
           "positive_capacity_calibration_vms": int(len(np.unique(ids[positive_cal]))),
           "positive_capacity_test_blocks": int(positive_test.sum()),
           "positive_capacity_test_vms": int(len(np.unique(ids[positive_test]))),
           "test_vms_without_positive_capacity": sorted(set(ids[test]) - set(ids[positive_test])),
           "forecast_targets": list(TARGETS), "candidate_methods": list(METHODS),
           "upper_coverage_levels": list(LEVELS), "allocation_quantum_GB": QUANTUM_GB,
           "ensemble_spread_scale_floor_GB": SCALE_FLOOR_GB, "alert_threshold": ALERT_THRESHOLD,
           "bootstrap_repetitions": BOOTSTRAPS, "notes": [
               "Non-overlapping hourly origins; eligible only with complete past 120m all features, future 60m memory; simulation and alerting additionally require positive origin capacity. Allocation margins are calibrated on positive-capacity calibration blocks.",
               "Forecast gate fit, model selection and calibration use disjoint validation VM groups; original TCNs used the whole validation cohort for early stopping.",
               "Calibration is empirical, VM-weighted residual calibration; no formal coverage guarantee under dependence or temporal shift.",
               "Historical test cohort reused; exploratory extension, not independent confirmation.",
               "Simulation assumes hourly decisions are instantly applied and held fixed; observed usage is a demand proxy, not counterfactual demand or SLA.",
               "Origin memory capacity is an observed-capacity reference, not hindsight capacity. Recommendations are not constrained to actual host capacity."],
           "targets": {}}
    forecast_rows, allocations, alerts, cal_rows = [], [], [], []
    peak_predictions, peak_intervals = {}, {}
    for target in TARGETS:
        y, tcn, spread = target_arrays(d, target)
        candidates, details = fit_candidates(d, roles, y, tcn, spread)
        cfg["targets"][target] = details
        selected = details["selected_method"]
        print(f"{target} tune selected {selected}; MAE {details['selection_tune_macro_MAE_GB'][selected]:.6f} GB", flush=True)
        for method, p in candidates.items():
            lo, hi, low, high = bounds(y[cal], p[cal], weights_cal, np.ones(cal.sum()),
                                        p[test], np.ones(test.sum()), .95)
            forecast_rows.append(per_vm_forecast(ids[test], y[test], p[test], lo, hi,
                                                  target, method, "constant_residual"))
            cal_rows.append(dict(target=target, method=method, interval="constant_residual",
                                 upper_level=.95, lower_residual_quantile=low, upper_residual_quantile=high))
        p = candidates[selected]
        scale = np.maximum(spread, SCALE_FLOOR_GB)
        lo, hi, low, high = bounds(y[cal], p[cal], weights_cal, scale[cal], p[test], scale[test], .95)
        forecast_rows.append(per_vm_forecast(ids[test], y[test], p[test], lo, hi,
                                              target, "selected", "ensemble_spread_scaled"))
        cal_rows.append(dict(target=target, method="selected", interval="ensemble_spread_scaled",
                             upper_level=.95, lower_residual_quantile=low, upper_residual_quantile=high))
        if target != "peak60m":
            continue

        peak_predictions = candidates
        for level in LEVELS:
            nominal = str(int(100*level))
            for method in (*METHODS, "selected", "selected_spread_scaled"):
                pred = candidates[selected] if method.startswith("selected") else candidates[method]
                s = scale if method == "selected_spread_scaled" else np.ones(len(ids))
                _, upper, low, high = bounds(y[positive_cal], pred[positive_cal], weights_positive_cal, s[positive_cal], pred[positive_test], s[positive_test], level)
                cal_rows.append(dict(target=target, method=method, interval="allocation_upper",
                                     upper_level=level, lower_residual_quantile=low, upper_residual_quantile=high))
                if method in {"selected", "selected_spread_scaled"} and level == .95:
                    peak_intervals[method] = upper
                allocations.append(allocation_per_vm(ids[positive_test], d["origin"][positive_test], d["actual"][positive_test],
                                                      round_allocation(upper), method, nominal))

    (out/"protocol.json").write_text(json.dumps(cfg, indent=2) + "\n")
    forecasts = pd.concat(forecast_rows, ignore_index=True)
    forecasts.to_csv(out/"forecast_per_vm.csv", index=False)
    fs = forecasts.groupby(["target","method","interval"], as_index=False).agg(
        VMs=("vm_id","nunique"), blocks=("blocks","sum"), macro_MAE_GB=("MAE_GB","mean"),
        macro_RMSE_GB=("RMSE_GB","mean"), macro_interval_coverage=("interval_coverage","mean"),
        macro_upper_coverage=("upper_coverage","mean"), macro_interval_width_GB=("interval_width_GB","mean"))
    fs.to_csv(out/"forecast_summary.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out/"calibration.csv", index=False)

    allocations.append(allocation_per_vm(ids[positive_test], d["origin"][positive_test], d["actual"][positive_test],
                                          d["capacity"][positive_test], "observed_origin_capacity", "n/a"))
    alloc = pd.concat(allocations, ignore_index=True)
    alloc.to_csv(out/"allocation_per_vm.csv", index=False)
    a = alloc.groupby(["policy","nominal_upper_coverage"], as_index=False).agg(
        VMs=("vm_id","nunique"), blocks=("blocks","sum"),
        allocated_GB_hours=("allocated_GB_hours","sum"), excess_GB_hours=("excess_GB_hours","sum"),
        shortfall_GB_hours=("shortfall_GB_hours","sum"),
        macro_mean_allocated_GB=("mean_allocated_GB","mean"),
        macro_block_shortfall_rate=("block_shortfall_rate","mean"),
        macro_sample_shortfall_rate=("sample_shortfall_rate","mean"),
        resizing_operations=("resizing_operations","sum"), resize_opportunities=("resize_opportunities","sum"))
    baseline = a.loc[a.policy=="observed_origin_capacity","allocated_GB_hours"].iloc[0]
    a["allocated_GB_hours_reduction_vs_observed_pct"] = 100*(1-a.allocated_GB_hours/baseline)
    a.to_csv(out/"allocation_summary.csv", index=False)

    actual_peak = d["actual"][positive_test].max(1)
    cap = d["capacity"][positive_test]
    for name, p in peak_predictions.items():
        alerts.append(alert_row(actual_peak, cap, p[positive_test], name))
    for name, upper in peak_intervals.items():
        alerts.append(alert_row(actual_peak, cap, upper, name+"_upper95"))
    pd.DataFrame(alerts).to_csv(out/"alert_summary.csv", index=False)

    # Paired VM-level uncertainty for a predeclared family of differences.
    contrasts = []
    for target in TARGETS:
        selected = cfg["targets"][target]["selected_method"]
        rows = forecasts[(forecasts.target==target)&(forecasts.interval=="constant_residual")]
        pivot = rows.pivot(index="vm_id", columns="method", values="MAE_GB")
        for baseline in ("ewma", "tcn_ensemble"):
            contrasts.append(("forecast_MAE_GB", target, selected, baseline, (pivot[baseline]-pivot[selected]).to_numpy()))
    p95 = alloc[alloc.nominal_upper_coverage == "95"]
    for method in ("selected","selected_spread_scaled"):
        for metric in ("excess_GB_hours_per_hour", "block_shortfall_rate", "shortfall_GB_hours_per_hour"):
            pivot = p95.pivot(index="vm_id",columns="policy",values=metric)
            contrasts.append((metric,"peak60m",method,"ewma",(pivot["ewma"]-pivot[method]).to_numpy()))
    ci = []
    for i,(metric,target,method,baseline,diff) in enumerate(contrasts):
        lo,hi = paired_ci(diff,len(contrasts),RNG_SEED+i)
        ci.append(dict(metric=metric,target=target,method=method,baseline=baseline,VMs=len(diff),
                       mean_baseline_minus_method=float(diff.mean()), CI_lower=lo,CI_upper=hi,
                       family_size=len(contrasts)))
    pd.DataFrame(ci).to_csv(out/"paired_vm_bootstrap.csv",index=False)
    print(fs.to_string(index=False), flush=True)
    print(a.to_string(index=False), flush=True)
    print(pd.DataFrame(alerts).to_string(index=False), flush=True)


def self_test() -> None:
    ids = np.array(["a", "a", "b", "b"])
    w = vm_weights(ids)
    assert weighted_quantile(np.array([1.,2.,3.,4.]), w, .5) == 2.
    assert np.isclose(macro_mae(np.zeros(4), np.array([1.,1.,3.,3.]), ids), 2)
    lo,hi,_,_ = bounds(np.array([1.,2.,3.,4.]),np.zeros(4),w,np.ones(4),np.array([1.]),np.ones(1),.95)
    assert lo[0]==1 and hi[0]==5
    v = allocation_per_vm(ids,np.array([0,12,0,24]),np.ones((4,12)),np.array([.5,1.5,1.,2.]),"unit","95")
    assert v.blocks.sum()==4 and v.resizing_operations.sum()==1
    assert v.excess_GB_hours.sum()==1.5 and v.shortfall_GB_hours.sum()==.5
    assert np.allclose(round_allocation(np.array([0.,.26,1.])), [.25,.5,1.])
    alert = alert_row(np.array([.5,1.]),np.ones(2),np.array([.5,1.]),"unit")
    assert alert["F1"]==1 and alert["positive_blocks"]==1
    # Ensure the selected gate and its outputs are unaffected by test outcomes.
    rng = np.random.default_rng(1)
    n=1200
    roles={"fit":np.arange(n)<400,"tune":(np.arange(n)>=400)&(np.arange(n)<800)}
    data={k:rng.random(n)+.1 for k in ("ewma","persistence","capacity","mean_history","std_history","range_history","trend_history")}
    data["vm_id"]=np.repeat(np.arange(12).astype(str),100)
    y=rng.random(n); tcn=rng.random(n); spread=rng.random(n)
    p,c=fit_candidates(data,roles,y,tcn,spread)
    y[800:]=1e6
    pp,cc=fit_candidates(data,roles,y,tcn,spread)
    assert c==cc and all(np.array_equal(p[k],pp[k]) for k in p)
    print("PASS weighted quantiles, allocation accounting, alerts, and gate test-outcome invariance",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=INPUT)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        with np.load(args.input,allow_pickle=False) as f:
            evaluate({k:f[k] for k in f.files},args.output)
