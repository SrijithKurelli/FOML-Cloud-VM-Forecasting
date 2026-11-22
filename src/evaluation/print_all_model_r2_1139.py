from pathlib import Path
import pandas as pd

root = Path("results/metrics")

files = {
    "xgboost": "cross_vm_xgboost_metrics_1139_v3.csv",
    "lstm": "cross_vm_lstm_metrics_1139_v3.csv",
    "itransformer": "cross_vm_itransformer_metrics_1139_v3.csv",
    "tcn": "cross_vm_tcn_metrics_1139_v3.csv",
    "tsmixer": "cross_vm_tsmixer_metrics_1139_v3.csv",
    "statistical": "cross_vm_statistical_metrics_1139_v3.csv",
}

frames = []

for model, filename in files.items():
    path = root / filename

    if not path.exists():
        print("MISSING:", path)
        continue

    df = pd.read_csv(path)
    df = df[df["split"].astype(str).str.lower() == "test"].copy()

    if model != "statistical":
        df["model"] = model

    frames.append(df[["model", "target", "horizon_minutes", "R2"]])

if not frames:
    raise RuntimeError("No metric files were found.")

all_results = pd.concat(frames, ignore_index=True)

order = [
    "persistence", "moving_average", "ewma",
    "xgboost", "lstm", "itransformer", "tcn", "tsmixer"
]

for target in ["memory_usage_gb", "cpu_usage_pct"]:
    subset = all_results[all_results["target"] == target]

    print("\n" + "=" * 75)
    print("TEST R2:", target)
    print("=" * 75)

    table = subset.pivot_table(
        index="model",
        columns="horizon_minutes",
        values="R2",
        aggfunc="first"
    ).reindex(order)

    table.columns = [f"{int(c)} min" for c in table.columns]
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
