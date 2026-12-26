# Cross-VM Memory Demand Forecasting for Cloud Virtual Machines

A multivariate time-series forecasting study using the Bitbrains GWA-T-12 FastStorage trace. The main question is whether models trained on one group of virtual machines (VMs) can predict future memory demand for different VMs that were not used during training.

Memory usage is the **primary forecasting target**. CPU utilisation is retained as a secondary target so that the project can also examine where machine-learning models do and do not improve on statistical baselines.

## Final results and submission audit

See [the final experiment audit](reports/FINAL_AUDIT.md) for verified result tables, source workflow runs, limitations, and reproduction instructions. The original six-model TCN has the lowest memory MAE among the original learned models. In the later six-seed memory-specific TCN experiment, mean macro-VM MAE was 10.18%, 6.94% and 5.10% lower than EWMA at 15, 30 and 60 minutes respectively; the corrected confidence interval excludes zero only at 15 minutes. The validation-selected 120-minute history experiment is a separate, single-seed study (11.06%, 7.86%, 7.63% reductions on its matched cohort), not a six-seed result. CPU is retained as a negative/secondary result. The additional context multi-seed extension was cancelled during training and is not reported as completed.

The original six-model bootstrap and workload-cluster CSVs are committed under `results/metrics/`. Later experiment summary numbers are sourced from successful workflow logs; the original short-retention result archives must be preserved separately or regenerated for full-precision per-VM evidence.

## Dataset

**GWA-T-12 Bitbrains FastStorage**

- Official description: https://atlarge-research.com/gwa-t-12/
- Direct download: https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip
- The trace contains 1,250 VMs with approximately one month of measurements at five-minute intervals.
- Features include CPU utilisation and capacity, memory usage and capacity, disk read/write throughput, and network throughput.

The raw archive, processed arrays and model checkpoints are intentionally excluded from Git. Download the archive from the official source and place/extract the raw CSVs under the directory expected by the preprocessing script: `data/raw/bitbrains/fastStorage/2013-8/`.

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
  evaluation/   Statistical baselines, evaluation and bootstrap analysis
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
