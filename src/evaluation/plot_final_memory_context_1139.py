"""Regenerate final matched-context figures using committed full-precision metrics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results/metrics"
OUT = ROOT / "results/plots"
HORIZONS = [15, 30, 60]
BLUE = "#2267A8"
TEAL = "#16827F"
GRAY = "#929DAA"

def read(name):
    return pd.read_csv(METRICS / f"memory_context_seed_{name}_1139_v1.csv")

def prepare(title, ylabel):
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    ax.set_title(title, weight="bold", pad=14)
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
    return fig, ax

def finish(fig, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=180, facecolor="white")
    plt.close(fig)

def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    validation = read("validation_summary")
    v = validation.pivot(index="horizon_minutes", columns="context_steps", values="mean_seed_macro_VM_MAE_GB").loc[HORIZONS]
    x = np.arange(3)
    fig, ax = prepare("Context selection on matched validation windows", "Macro-VM MAE (GB)")
    ax.bar(x-.19, v[12], width=.38, label="60-minute history", color=GRAY)
    ax.bar(x+.19, v[24], width=.38, label="120-minute history", color=TEAL)
    ax.set_xticks(x, HORIZONS); ax.set_ylim(0, .205)
    for i, (a,b) in enumerate(zip(v[12],v[24])):
        ax.text(i-.19, a+.003, f"{a:.4f}", ha="center", fontsize=9)
        ax.text(i+.19, b+.003, f"{b:.4f}", ha="center", fontsize=9)
    ax.legend(loc="upper left", frameon=False)
    finish(fig, "memory_context_validation_1139.png")

    test = read("selected_test_summary").set_index("horizon_minutes").loc[HORIZONS]
    seeds = read("selected_test_by_seed")
    fig, ax = prepare("Selected 120-minute TCN vs EWMA on held-out VMs", "Macro-VM MAE (GB)")
    ax.bar(x-.19, test.mean_seed_macro_EWMA_MAE_GB, .38, color=GRAY, label="EWMA")
    ax.bar(x+.19, test.mean_seed_macro_VM_MAE_GB, .38, color=BLUE, label="TCN (six-seed mean)")
    for i,h in enumerate(HORIZONS):
        vals=seeds.loc[seeds.horizon_minutes==h,"macro_VM_MAE_GB"].to_numpy()
        ax.scatter(np.full(vals.size,x[i]+.19),vals,s=22,color="white",edgecolors=BLUE,zorder=4,
                   label="Individual seed" if i==0 else None)
        diff=test.loc[h,"improvement_vs_EWMA_pct"]
        ax.text(i,float(test.loc[h,"mean_seed_macro_EWMA_MAE_GB"])+.012,f"{diff:.2f}% lower",
                fontsize=10,ha="center",weight="bold",color=BLUE)
    ax.set_xticks(x,HORIZONS);ax.set_ylim(0,.315);ax.legend(loc="upper left",frameon=False,ncols=1)
    finish(fig,"memory_context_test_1139.png")

    boot = read("selected_test_bootstrap").set_index("horizon_minutes").loc[HORIZONS]
    y = boot.mean_MAE_reduction_GB.to_numpy()
    lo = boot.bonferroni_CI_lower_reduction_GB.to_numpy()
    hi = boot.bonferroni_CI_upper_reduction_GB.to_numpy()
    fig,ax=prepare("Paired seed/VM bootstrap: TCN vs EWMA", "MAE reduction (GB; positive is better)")
    ax.axhline(0,color="#333333",linewidth=1,linestyle="--")
    ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o",capsize=6,markersize=7,color=BLUE,label="Bonferroni-adjusted 95% intervals")
    ax.set_xticks(x,HORIZONS);ax.legend(loc="upper left",frameon=False)
    finish(fig,"memory_context_uncertainty_1139.png")

if __name__ == "__main__":
    main()
