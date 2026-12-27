# Cross-VM Memory Demand Forecasting and Proactive Memory Management

A multivariate time-series forecasting study using the Bitbrains GWA-T-12 FastStorage trace. The main question is whether models trained on one group of virtual machines (VMs) can predict future memory demand for different VMs that were not used during training.

Memory usage is the **primary forecasting target**. CPU utilisation is retained as a secondary target. The downstream extension turns archived forecasts into adaptive hourly peak prediction, empirical uncertainty bounds and trace-replay memory allocation decisions, rather than evaluating forecasting accuracy alone.

## Quick evaluator verification (no training required)

Use [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md) for setup, the offline evidence
check, actual-model smoke test and optional full replay. The repository archives
all 12 original final-context trial checkpoints and their validation metrics, plus the full downstream per-VM evidence (losslessly gzip-compressed).
After installing `requirements-audit.txt`, run:

```bash
python src/evaluation/verify_final_submission.py --reproduce-original
python src/evaluation/verify_resource_management.py
```

The course-format-independent [report content plan](reports/REPORT_OUTLINE.md)
can be adapted once the professor issues submission guidelines.

## Final results and submission audit

See [the final experiment audit](reports/FINAL_AUDIT.md) for verified result tables, source workflow runs, limitations, and reproduction instructions. The original six-model TCN has the lowest memory MAE among the original learned models. In the six-seed memory-specific TCN experiment with 60-minute history, mean macro-VM MAE was 10.18%, 6.94% and 5.10% lower than EWMA at 15, 30 and 60 minutes respectively.

The completed matched-context extension trains 60- and 120-minute histories using six seeds each. On common validation windows, the 120-minute context has lower MAE at all three horizons and is selected on mean validation MAE. On its common held-out windows, this selected six-seed model lowers average MAE relative to EWMA by **9.38%, 6.63% and 6.51%**, respectively. All six seeds beat EWMA in macro-VM MAE at all three horizons. Corrected test confidence intervals are reported in the audit and exact CSVs; they include zero for this extension. The earlier 60-minute experiment has different window eligibility; its figures cannot be compared directly as a matched test comparison. CPU is retained as a secondary result.

The original six-model bootstrap, workload-cluster analysis and complete multi-seed context result CSVs and configuration are committed under [`results/metrics/`](results/metrics/). The older feature-ablation and 60-minute seed experiment summary numbers are sourced from successful workflow logs; their original short-retention artifacts must be preserved separately or regenerated for full-precision per-VM evidence.

- [Matched validation context comparison](results/plots/memory_context_validation_1139.png)
- [Six-seed selected-context test results](results/plots/memory_context_test_1139.png)
- [Paired uncertainty intervals](results/plots/memory_context_uncertainty_1139.png)

Recreate the figures from the committed result CSVs with `python src/evaluation/plot_final_memory_context_1139.py`.

## Forecast-driven memory management (downstream extension)

The [completed resource management experiment](reports/RESOURCE_MANAGEMENT_EXPERIMENT.md) reuses the six archived 120-minute TCNs without retraining. It compares standard EWMA, persistence, a six-seed ensemble, fixed/equal blends and a lightweight decision-tree gate for adaptive TCN–EWMA fusion. The validation VMs are partitioned into disjoint fitting, tuning and calibration groups; candidate selection precedes test evaluation. All methods share non-overlapping hourly test origins (35,627 blocks across 171 VMs). This is a separate eligibility protocol from the original forecasting benchmark.

| Target | Validation-selected method | EWMA MAE (GB) | Selected MAE (GB) | Reduction |
|---|---|---:|---:|---:|
| 15-minute endpoint | TCN ensemble | 0.197325 | 0.176061 | 10.78% |
| 30-minute endpoint | TCN ensemble | 0.228806 | 0.216642 | 5.32% |
| 60-minute endpoint | TCN ensemble | 0.245029 | 0.231317 | 5.60% |
| Hourly peak | Adaptive hybrid | 0.415911 | 0.390328 | 6.15% |

For hourly peak demand, the validation-selected adaptive hybrid also reduces MAE by **3.52% versus the TCN ensemble**. Corrected paired-VM bootstrap intervals exclude zero against both EWMA and the ensemble for this peak target; the three endpoint targets select the ensemble, not the hybrid.

The offline allocation simulation uses 32,576 positive-capacity blocks across 162 test VMs. At the primary nominal 95% upper calibration level, the adaptive constant-margin policy uses **4.12% fewer allocated GB-hours and 6.24% fewer excess GB-hours**, with 22.85% fewer resizing operations than calibrated EWMA. Its simulated block shortfall rate is slightly higher (7.28% versus 7.03%), while total shortfall GB-hours decrease by 3.87%. The spread-scaled risk-oriented policy reduces shortfall GB-hours by **44.66%** at the cost of 8.37% more allocated GB-hours. These are distinct operational trade-offs, not actual cloud savings or SLA measurements. Rare high-utilization alerts remain a supplementary analysis; the old test cohort is reused, so this is an exploratory extension rather than independent external confirmation.

- [Forecast comparison](results/plots/resource_management_1139_v1/forecast_comparison.png)
- [Allocation risk/efficiency trade-off](results/plots/resource_management_1139_v1/allocation_tradeoff.png)
- [Full numerical evidence, including per-VM tables](results/metrics/resource_management_1139_v1/)
- [Successful no-retraining experiment](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/52129645495)

The offline verifier reconstructs the downstream summary tables and corrected VM-level intervals without the large prediction arrays. See the run instructions for replaying the six existing checkpoints or checking the complete result ZIP.

## Dataset

**GWA-T-12 Bitbrains FastStorage**

- Official description: https://atlarge-research.com/gwa-t-12/
- Direct download: https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip
- The trace contains 1,250 VMs with approximately one month of measurements at five-minute intervals.
- Features include CPU utilisation and capacity, memory usage and capacity, disk read/write throughput, and network throughput.

The raw archive, processed arrays and ordinary generated training checkpoints are intentionally excluded from Git. The 12 small archived final-context trial checkpoints under `artifacts/context_trials/` are included for durable reproducibility. Download the archive from the official source and place/extract the raw CSVs under the directory expected by the preprocessing script: `data/raw/bitbrains/fastStorage/2013-8/`.

## Research setup

- **Main cohort:** 1,139 VMs that satisfy the full common-grid coverage criteria.
- **VM-level split:** 797 training VMs, 171 validation VMs and 171 test VMs. VM identities are disjoint across the three groups.
- **Temporal split:** training targets are in the first 70% of the trace; validation and test targets are in the final 30% for their respective held-out VM cohorts.
- **Input:** 12 five-minute observations (one hour) across nine resource features.
- **Forecasts:** direct 12-step output, evaluated at 15, 30 and 60 minutes.
- **Targets:** CPU utilisation (%) and memory usage (GB).

The VM split uses KMeans workload profiles computed from the first 70% of each VM's trace. The profiles include mean, standard deviation, 90th percentile and 99th percentile for CPU and memory. These labels are used to stratify the split. An additional exploratory analysis reuses the fixed labels to examine held-out memory-model performance by cluster; it does not use test-period targets to train models or select hyperparameters. Because the original KMeans profiles and clusters were computed jointly across all VMs, this subgroup analysis is transductive with respect to the initial-period profiles and should not be described as a fully inductive deployment experiment.

## Models

Statistical baselines:
- Persistence
- Moving average
- Exponentially weighted moving average (EWMA)

Learned models:
- XGBoost
- LSTM encoder-decoder
- iTransformer
- Temporal Convolutional Network (TCN)
- TSMixer
- PatchTST

All model comparisons use the same saved held-out evaluation masks. Baseline choice is made using validation data: persistence is selected for CPU and EWMA for memory in the current experiment.

## Evaluation

Primary metrics:
- MAE
- RMSE
- R²
- MASE using a training-only scale

The analysis reports pooled metrics and macro averages across VMs. Paired VM-level bootstrap comparisons are used because forecast windows from the same VM should not be treated as independent observations. Memory is the primary hypothesis family; CPU is secondary.

## Repository layout

```text
src/
  data/         Dataset audits, preprocessing and VM split creation
  models/       XGBoost and deep-learning model implementations
  evaluation/   Statistical baselines, evaluation, bootstrap and offline audit
  management/   Archived-model replay, hybrid inference and allocation simulation
results/
  metrics/      Dataset diagnostics and model/per-VM metric tables
  plots/        Figures (when generated)
reports/        Project reports and related material
notebooks/      Exploratory analysis
data/            Local data; excluded from Git
checkpoints/     Local trained model weights; excluded from Git
```

## Environment

The experiments were developed with Python 3.11 on Windows, using CPU execution.

Create and activate an environment, then install the project dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the CPU build of PyTorch separately:

```powershell
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Run the commands below from the repository root. The data and prerequisite files must already exist locally.

## Main experiment commands

Create the 1,139-VM processed array using the committed eligibility list and split. The split files are already provided and should be reused for exact comparison; the split creation script is optional when reconstructing the split itself:

```powershell
python src/data/preprocess_bitbrains_1139vm.py
python src/evaluation/cross_vm_statistical_baselines_1139.py
```

Train the conventional ML and sequence models in the following order. The LSTM checkpoint supplies the training-only scaler used by iTransformer, TCN, TSMixer and PatchTST:

```powershell
python src/models/train_cross_vm_xgboost_1139.py
python src/models/train_cross_vm_lstm_1139.py
python src/models/train_cross_vm_itransformer_1139.py
python src/models/train_cross_vm_encoder_1139.py --model tcn
python src/models/train_cross_vm_encoder_1139.py --model tsmixer
python src/models/train_cross_vm_patchtst_1139.py
```

The TCN and TSMixer evaluators are run separately after training:

```powershell
python src/evaluation/evaluate_cross_vm_encoder_1139.py --model tcn
python src/evaluation/evaluate_cross_vm_encoder_1139.py --model tsmixer
python src/evaluation/evaluate_cross_vm_patchtst_1139.py
```

The LSTM, XGBoost and iTransformer training pipelines also perform their corresponding evaluations and save metric files. Model weights, processed arrays and prediction archives are generated locally and are not tracked in this repository.

## Final statistical comparison

After all six models have produced their per-VM test metrics, run:

```powershell
python src/evaluation/final_model_comparison_bootstrap_1139.py
```

This checks that every learned model has metrics for the same 171 test VMs and that the validation-selected baseline MAEs agree across model files. It then computes paired VM-level bootstrap intervals with Bonferroni correction for each target family, plus TCN-versus-competitor comparisons for the primary memory target.

Outputs:
- `results/metrics/final_model_vs_baseline_bootstrap_1139_v4.csv`
- `results/metrics/final_tcn_pairwise_bootstrap_1139_v4.csv`

## Memory workload-profile analysis

To examine whether the TCN's memory-forecasting performance varies across workload profiles, run:

```powershell
python src/evaluation/memory_workload_cluster_analysis_1139.py
```

The script reports all six learned models against EWMA within each of the 20 fixed test clusters. For TCN versus EWMA, it also computes paired VM-level bootstrap intervals in clusters with at least 10 held-out test VMs. The intervals are for absolute macro-VM MAE reduction in GB and use Bonferroni correction across the eligible cluster-by-horizon comparisons. This is a secondary subgroup analysis; it does not replace the full-cohort comparison, and cluster IDs should not be interpreted as named VM categories.

Outputs:
- `results/metrics/memory_workload_cluster_metrics_1139_v1.csv`
- `results/metrics/memory_tcn_vs_ewma_cluster_bootstrap_1139_v1.csv`

The GitHub Actions workflow runs the full-cohort bootstrap and the workload-profile analysis and uploads their CSV outputs together.

In the current held-out test cohort, TCN's advantage over EWMA is concentrated in particular workload-profile clusters. After Bonferroni correction across 15 cluster-by-horizon comparisons, TCN has lower MAE in cluster 3 (11 test VMs) at 15, 30 and 60 minutes, with absolute macro-VM MAE reductions of approximately 0.253 GB, 0.239 GB and 0.317 GB. In cluster 0 (30 test VMs), the advantage is significant at 15 minutes only (approximately 0.0049 GB). The other eligible clusters do not show a significant difference after correction. These subgroup results help explain why the full-cohort comparison is inconclusive; they do not establish that TCN is better for every VM or every workload.

## Interpretation and limitations

The test VMs are unseen during model fitting, but they come from the same Bitbrains trace collection and time period as the training VMs. A separate 36-VM cohort was also evaluated for some of the earlier models; it is an additional cohort from the same source, not an independent cloud-provider dataset.

Results should therefore be interpreted as evidence about cross-VM generalisation within this workload trace, not as proof of transfer to every modern cloud environment. The trace is historical, and model performance may differ for contemporary infrastructure and workloads.

## Data acknowledgement

The dataset is provided by the Bitbrains GWA-T-12 trace release. Please cite/acknowledge the dataset according to the instructions on the official GWA-T-12 page: https://atlarge-research.com/gwa-t-12/.
