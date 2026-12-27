"""Regenerate exploratory forecasting and memory allocation figures from CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = Path("results/metrics/resource_management_1139_v1")
OUT = Path("results/plots/resource_management_1139_v1")
OUT.mkdir(parents=True, exist_ok=True)
FORECAST_LABELS = {"ewma":"EWMA","persistence":"Persistence","tcn_ensemble":"TCN ensemble",
                   "equal_blend":"50/50 blend","fixed_blend":"Fixed blend","adaptive_blend":"Adaptive blend"}
f = pd.read_csv(METRICS/"forecast_summary.csv")
f = f[f.interval=="constant_residual"].pivot(index="target",columns="method",values="macro_MAE_GB")
f = f.loc[["15m","30m","60m","peak60m"],list(FORECAST_LABELS)]
gain = 100*(1-f.div(f.ewma,axis=0))
fig, ax = plt.subplots(figsize=(10,5.4),layout="constrained")
x=np.arange(len(f))
width=.15
for i,name in enumerate([x for x in FORECAST_LABELS if x!="ewma"]):
    ax.bar(x+(i-2)*width,gain[name],width,label=FORECAST_LABELS[name])
ax.axhline(0,color="black",linewidth=.9)
ax.set_xticks(x,["15 min","30 min","60 min","60-min peak"])
ax.set_ylabel("Macro-VM MAE reduction vs EWMA (%)")
ax.set_title("Forecast performance on common non-overlapping hourly origins")
ax.legend(ncols=3,fontsize=9)
fig.savefig(OUT/"forecast_comparison.png",dpi=180)
plt.close(fig)

a=pd.read_csv(METRICS/"allocation_summary.csv",dtype={"nominal_upper_coverage":str})
names={"persistence":"Reactive (last usage)","ewma":"EWMA","tcn_ensemble":"TCN ensemble",
       "adaptive_blend":"Adaptive blend","selected":"Validation-selected",
       "selected_spread_scaled":"Selected + spread"}
fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
for method,label in names.items():
    q=a[a.policy==method].sort_values("nominal_upper_coverage")
    if q.empty: continue
    ax.plot(q.macro_block_shortfall_rate*100,q.macro_mean_allocated_GB,marker="o",label=label)
    for _,r in q.iterrows():
        if method in {"ewma","selected_spread_scaled"}:
            ax.annotate(r.nominal_upper_coverage+"%",(100*r.macro_block_shortfall_rate,r.macro_mean_allocated_GB),
                        xytext=(3,3),textcoords="offset points",fontsize=8)
s=a[a.policy=="observed_origin_capacity"].iloc[0]
ax.scatter([100*s.macro_block_shortfall_rate],[s.macro_mean_allocated_GB],
           marker="X",s=90,color="black",label="Observed origin capacity")
ax.set_xlabel("Macro-VM hourly block shortfall rate (%)")
ax.set_ylabel("Macro-VM mean allocated memory (GB)")
ax.set_title("Simulated memory allocation: efficiency vs shortfall risk")
ax.legend(fontsize=9,loc="best")
fig.savefig(OUT/"allocation_tradeoff.png",dpi=180)
plt.close(fig)
print(f"Wrote figures to {OUT}")
