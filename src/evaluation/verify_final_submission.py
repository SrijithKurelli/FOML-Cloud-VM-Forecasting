"""Offline evidence verification for the final six-seed context experiment.

No raw trace, network, or retraining is needed. --check-models additionally
loads the archived PyTorch state dicts and performs synthetic forward passes;
--reproduce-original regenerates the two original bootstrap analyses in an
isolated temporary directory, leaving the checked-in result files unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results/metrics"
TRIALS = ROOT / "artifacts/context_trials"
sys.path.insert(0, str(ROOT / "src/models"))
import run_memory_context_seed_matrix_1139 as matrix

matrix.ROOT = ROOT
matrix.METRICS = METRICS
matrix.CHECKSUM = METRICS / "context_prepared_sha256.txt"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(name):
    return pd.read_csv(matrix.metric_path(name), dtype={"vm_id": str})

def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11, err_msg=label)

def frame_equal(actual, expected, label):
    pd.testing.assert_frame_equal(actual, expected, check_exact=False,
                                  rtol=1e-9, atol=1e-11, obj=label)

def verify_split():
    cfg = json.loads((ROOT / "results/cross_vm_split_1139_v3.json").read_text())
    df = pd.read_csv(ROOT / "results/cross_vm_split_1139_v3.csv", dtype={"vm_id": str})
    all_ids, all_indices = set(), set()
    require(len(df) == 1139 and df.vm_id.is_unique and df.array_index.is_unique,
            "Invalid split CSV.")
    for role, count in (("train", 797), ("validation", 171), ("test", 171)):
        ids = [str(v) for v in cfg[f"{role}_vm_ids"]]
        indices = cfg[f"{role}_indices"]
        require(len(set(ids)) == len(ids) == count and len(set(indices)) == len(indices) == count,
                f"Invalid {role} VM count.")
        require(not all_ids.intersection(ids) and not all_indices.intersection(indices),
                f"Overlapping {role} VMs.")
        part = df.loc[df.split == role].set_index("array_index")
        require(part.loc[indices, "vm_id"].tolist() == ids and len(part) == count,
                f"CSV/JSON split mismatch in {role}.")
        all_ids.update(ids)
        all_indices.update(indices)
    require(all_indices == set(range(1139)), "VM array index coverage changed.")
    require(cfg["train_target_range"] == [0,6048], "Training boundary changed.")
    for role in ("validation","test"):
        require(cfg[f"{role}_target_range"] == [6048,8640], "Held-out boundary changed.")
    print("PASS: exact VM identities, disjoint splits (797/171/171), temporal boundaries")

def bootstrap(differences, random_seed, reps=50_000):
    """Replay the recorded seeded, paired two-way bootstrap without torch."""
    values = np.asarray(differences, dtype=np.float64)
    require(values.shape == (6,171), "Unexpected bootstrap matrix shape.")
    rng = np.random.default_rng(random_seed)
    draws = np.empty(reps, dtype=np.float64)
    for start in range(0,reps,500):
        size = min(500,reps-start)
        s = rng.integers(0,6,size=(size,6),dtype=np.int16)
        v = rng.integers(0,171,size=(size,171),dtype=np.int32)
        draws[start:start+size] = values[s[:,:,None],v[:,None,:]].mean(axis=(1,2))
    return np.percentile(draws,[100*.05/6,100*(1-.05/6)])

def verify_context():
    cfg = json.loads((METRICS / "memory_context_seed_stability_config_1139_v1.json").read_text())
    require(cfg["seeds"] == list(matrix.SEEDS) and cfg["candidate_context_steps"] == [12,24],
            "Unexpected context experiment design.")
    require(cfg["bootstrap_repetitions"] == 50_000 and cfg["test_used_for_context_selection"] is False,
            "Bootstrap/selection protocol changed.")
    require(cfg["prepared_manifest_sha256"] == matrix.sha256(matrix.CHECKSUM),
            "Prepared data manifest hash changed.")
    require(cfg["dataset_archive_sha256"] == (METRICS / "experiment_dataset_sha256.txt").read_text().split()[0],
            "Dataset archive checksum changed.")
    # The raw data and evaluation-mask arrays are intentionally NOT committed.
    # Verify only the tracked original reference files named by the manifest.
    for line in matrix.CHECKSUM.read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        if rel.startswith("data/") or rel.startswith("results/predictions/"):
            continue
        require(matrix.sha256(ROOT / rel) == digest, f"Original input changed: {rel}")
    val, training = matrix.load_trials(TRIALS, cfg["epochs_max"])
    frozen_val = read("validation_per_vm")
    frame_equal(val, frozen_val, "original trial validation records")
    frame_equal(training, read("training"), "training metadata")
    require(matrix.sha256(matrix.metric_path("validation_per_vm")) ==
            cfg["validation_per_vm_sha256"], "Validation evidence hash mismatch.")
    selected,scores=matrix.select_on_validation(val)
    require(selected == cfg["selected_context_steps"] == 24 and cfg["test_evaluated_contexts"] == [120],
            "Context selection changed.")
    close([scores["60"],scores["120"]],
          [cfg["validation_selection_scores_macro_VM_MAE_GB"][key] for key in ("60","120")],
          "validation scores")
    for seed in matrix.SEEDS:
        path=matrix.trial_directory(TRIALS,seed,selected)/"model.pt"
        require(matrix.sha256(path)==cfg["selected_checkpoint_sha256_by_seed"][str(seed)],
                f"Selected checkpoint hash changed for seed {seed}.")
    # Verify the complete selected-context test grid and fixed seed/VM weights.
    test=matrix.assert_trial_grid(read("selected_test_per_vm"),"test",
                                  matrix.read_split_ids("test"),matrix.SEEDS,(selected,))
    require(len(val)==6156 and len(test)==3078,"Unexpected number of metric rows.")
    summary=read("selected_test_summary").set_index("horizon_minutes")
    byseed=read("selected_test_by_seed").set_index(["seed","horizon_minutes"])
    testboot=read("selected_test_bootstrap").set_index("horizon_minutes")
    contrast=read("validation_context_bootstrap").set_index("horizon_minutes")
    for h in matrix.HORIZONS:
        vv=val[val.horizon_minutes==h]
        pivot=vv.pivot(index=["seed","vm_id"],columns="context_steps",values="MAE_GB")
        dif=(pivot[12]-pivot[24]).unstack("vm_id").to_numpy()
        vb=contrast.loc[h]
        close([pivot[12].mean(),pivot[24].mean(),dif.mean(),100*dif.mean()/pivot[12].mean()],
              [vb.context_60m_macro_VM_MAE_GB,vb.context_120m_macro_VM_MAE_GB,
               vb["120m_MAE_reduction_vs_60m_GB"],vb["120m_improvement_vs_60m_pct"]],
              f"{h}m validation context contrast")
        interval=bootstrap(dif,20261125+1000+h)
        close(interval,[vb.bonferroni_CI_lower_reduction_GB,vb.bonferroni_CI_upper_reduction_GB],
              f"{h}m validation bootstrap")
        require(bool(vb.corrected_CI_excludes_zero)==bool(interval[0]>0 or interval[1]<0),
                "Validation interval flag mismatch.")
        vv=test[test.horizon_minutes==h]
        means=vv.groupby("seed")[["MAE_GB","EWMA_MAE_GB"]].mean()
        wins=means.MAE_GB<means.EWMA_MAE_GB
        m,b=means.MAE_GB.mean(),means.EWMA_MAE_GB.mean()
        row=summary.loc[h]
        close([m,b,100*(b-m)/b,means.MAE_GB.std(),means.MAE_GB.min(),means.MAE_GB.max()],
              [row.mean_seed_macro_VM_MAE_GB,row.mean_seed_macro_EWMA_MAE_GB,row.improvement_vs_EWMA_pct,
               row.std_seed_macro_VM_MAE_GB,row.min_seed_macro_VM_MAE_GB,row.max_seed_macro_VM_MAE_GB],
              f"{h}m test summary")
        require(int(wins.sum())==int(row.seeds_beating_EWMA)==6,"Seed win count differs.")
        for seed in matrix.SEEDS:
            s=vv[vv.seed==seed]
            saved=byseed.loc[(seed,h)]
            close([s.MAE_GB.mean(),s.RMSE_GB.mean(),s.EWMA_MAE_GB.mean(),100*s.model_beats_EWMA.mean()],
                  [saved.macro_VM_MAE_GB,saved.macro_VM_RMSE_GB,saved.macro_EWMA_MAE_GB,saved.VMs_better_than_EWMA_pct],
                  f"{h}m seed {seed}")
            require(int(s.samples.sum())==saved.pooled_samples,"Test sample total differs.")
        dif=vv.assign(difference=vv.EWMA_MAE_GB-vv.MAE_GB).pivot(index="seed",columns="vm_id",values="difference").to_numpy()
        tb=testboot.loc[h]
        interval=bootstrap(dif,20261125+h)
        close([dif.mean(),100*dif.mean()/b,*interval],
              [tb.mean_MAE_reduction_GB,tb.improvement_vs_EWMA_pct,tb.bonferroni_CI_lower_reduction_GB,tb.bonferroni_CI_upper_reduction_GB],
              f"{h}m test bootstrap")
        require(bool(tb.corrected_CI_excludes_zero)==bool(interval[0]>0 or interval[1]<0),"Test interval flag mismatch.")
        print(f"PASS: {h}m forecast: {b:.6f} -> {m:.6f} GB, {(b-m)/b*100:.2f}% observed reduction; 6/6 seeds")
    print("PASS: all 12 archived trial checksums, 6,156 validation and 3,078 test rows, selection, exact summaries and both 50,000-repetition bootstrap analyses")

def verify_original():
    """Rerun original two analyses from a clean, minimal temporary data tree."""
    models=("xgboost","lstm","itransformer","tcn","tsmixer","patchtst")
    files=["results/cross_vm_split_1139_v3.csv","results/cross_vm_split_1139_v3.json",
           "results/metrics/cross_vm_baseline_selection_1139_v3.json"]
    files.extend(f"results/metrics/cross_vm_{model}_per_vm_metrics_1139_v3.csv" for model in models)
    analyses={
        "final_model_comparison_bootstrap_1139.py": ["final_model_vs_baseline_bootstrap_1139_v4.csv",
                                                    "final_tcn_pairwise_bootstrap_1139_v4.csv"],
        "memory_workload_cluster_analysis_1139.py": ["memory_workload_cluster_metrics_1139_v1.csv",
                                                    "memory_tcn_vs_ewma_cluster_bootstrap_1139_v1.csv"],
    }
    with tempfile.TemporaryDirectory(prefix="foml-audit-") as temp:
        root=Path(temp)
        for name in files:
            dest=root/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,dest)
        for script,outputs in analyses.items():
            run=subprocess.run([sys.executable,str(ROOT/"src/evaluation"/script)],cwd=root,
                               capture_output=True,text=True,timeout=240)
            if run.returncode:
                raise RuntimeError(run.stdout+"\n"+run.stderr)
            for name in outputs:
                actual=pd.read_csv(root/"results/metrics"/name)
                expected=pd.read_csv(METRICS/name)
                frame_equal(actual,expected,name)
            print(f"PASS: clean temporary reproduction of {script}")
    print("PASS: all four original statistical CSV outputs match committed evidence")

def verify_models():
    import torch
    from train_memory_feature_ablation_1139 import MemoryOnlyTCN
    torch.set_num_threads(1)
    for seed in matrix.SEEDS:
        for steps in matrix.CONTEXTS:
            model=MemoryOnlyTCN(n_features=6,lookback=steps,forecast_steps=12,
                                channels=64,kernel_size=3,dropout=0.1).to("cpu")
            state=torch.load(matrix.trial_directory(TRIALS,seed,steps)/"model.pt",
                             map_location="cpu",weights_only=True)
            model.load_state_dict(state,strict=True)
            model.eval()
            with torch.inference_mode():
                out=model(torch.zeros(2,steps,6))
            require(tuple(out.shape)==(2,12) and bool(torch.isfinite(out).all()),
                    f"Invalid forward pass for seed {seed}, context {steps}.")
    print("PASS: all 12 actual saved PyTorch models load and produce finite synthetic forecasts (no retraining)")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce-original",action="store_true")
    parser.add_argument("--check-models",action="store_true")
    args=parser.parse_args()
    verify_split()
    matrix.self_test()
    verify_context()
    if args.reproduce_original:verify_original()
    if args.check_models:verify_models()
    print("FINAL SUBMISSION EVIDENCE VERIFICATION PASSED")

if __name__=="__main__":
    main()
