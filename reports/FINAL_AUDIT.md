# Final experiment audit and submission status

Audit date: 2026-12-26. Source branch: `dev/final-audit`, inspected at commit
`26fe330f742f270ab9e3b7f71a2d97c55491d2a9`.

## Scope and protocol

This project investigates cross-VM memory demand forecasting on the historical
Bitbrains FastStorage trace. CPU forecasting is secondary. The trace contains
1,250 raw VM CSV files; the fixed common-grid eligible cohort contains 1,139
VMs, each with 8,640 five-minute buckets and nine resource features. Exact
duplicate records are removed, multiple observations within a bucket are
aggregated by median, and missing buckets are retained rather than interpolated.

The committed split has 797 training, 171 validation and 171 test VMs and no
overlapping VM indices. Training targets use the first 6,048 time steps;
held-out validation and test targets use the last 2,592. The training
normalizer is fitted to training-VM observations in the first 70% only.
Models use historical observations available at forecast origin and the
validation-selected statistical baseline is EWMA for memory, persistence
for CPU. The original model comparison uses a shared 12-step history and
common evaluation masks. The context experiment separately uses a matched
24-step eligibility cohort, so its raw MAEs must not be compared directly with
the original cohort's MAEs without recomputing both methods on matching windows.

The split's KMeans clustering uses initial-period profiles from all VMs;
this is transductive split construction, not proof of fully inductive
deployment. Subsequent memory-only feature and context investigations reused
the same test cohort after earlier comparisons. Model fitting and within-run
context selection are held out from test targets, but the overall research
sequence is exploratory and does not establish a fresh, independently
pre-registered test of the later design.

## Original benchmark: six learned models

The following are pooled-window test MAE reductions relative to the
validation-selected EWMA baseline, computed from the committed metric CSVs.
Positive values denote lower MAE. These are descriptive results, not
confidence intervals.

| Model | 15 min | 30 min | 60 min |
|---|---:|---:|---:|
| XGBoost | 4.33% | -1.46% | -1.94% |
| LSTM | 5.30% | 1.82% | 4.02% |
| iTransformer | 7.79% | 4.60% | 4.98% |
| TCN | 8.50% | 6.59% | 6.01% |
| TSMixer | -0.98% | -0.50% | -1.72% |
| PatchTST | 5.88% | 4.84% | 0.49% |

The separately reproduced paired VM-level bootstrap (50,000 repetitions,
18 comparisons per target) finds no statistically significant original
learned-model improvement over EWMA for memory after correction. All original
CPU models have significantly higher macro-VM MAE than persistence across the
three horizons after correction. Macro-VM TCN gains versus EWMA are 8.58%,
6.67% and 6.13%. See the regenerated full-cohort and subgroup outputs in
`results/metrics/`. The original six-model TCN has the lowest mean memory MAE
among the tested original learned models, not a statistically demonstrated
win against all competitors.

## Memory-specific experiments

The later experiment artifacts had 14-day retention and are no longer listed
in their Actions runs at the time of audit. The following tables are rounded
values independently checked against the successful GitHub Actions job logs;
they are **not replacements for the original full-precision per-VM artifact
CSVs**. Recover those archives from the local experiment downloads or rerun
the corresponding workflows if full machine-readable evidence is required.
The runs regenerated and verified the preprocessing reference and baseline
metrics before training. The archive SHA-256 reported by all three runs was
`aad02bd1fe408deb1eee312b14a693e7fceeb4974bce25a616c947947679743a`
(Zenodo mirror, MD5 also verified in CI).

### 1. Feature ablation

[Successful run 45040784590](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45040784590),
commit `9ec52a7`. Three memory-only forecasting models with matched windows:
memory-history alone, six usage features (CPU, memory, disk R/W, network
RX/TX) and all nine features including provisioned capacity.

| Input | 15 min reduction | 30 min reduction | 60 min reduction |
|---|---:|---:|---:|
| Memory only | 7.34% | 3.98% | 4.66% |
| Six usage features | 11.56% | 8.77% | 6.79% |
| All nine features | 10.60% | 6.64% | 7.13% |

These are macro-VM MAE reductions against EWMA. Six usage features versus
memory only achieved corrected confidence intervals excluding zero at 15 min
(0.00196 to 0.01673 GB) and 30 min (0.00277 to 0.02196 GB), but not 60 min.
Adding capacity features was not shown to yield a statistically significant
improvement. Result is exploratory because of test-cohort reuse.

### 2. Six-seed robustness (recommended principal memory-specific result)

[Successful run 45125761619](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45125761619),
commit `12d7b73`. Fixed six-feature, 60-minute historical-context memory TCN;
seeds 7, 21, 42, 84, 123, 2026. Six seeds beat the same EWMA baseline in
macro-VM MAE at each horizon. The hierarchical paired seed/VM bootstrap
corrects across three horizons.

| Horizon | Mean TCN MAE (GB) | EWMA MAE (GB) | Reduction | Corrected reduction CI (GB) | Significant |
|---|---:|---:|---:|---|---|
| 15 min | 0.17972 | 0.20009 | 10.18% | [0.00695, 0.03431] | Yes |
| 30 min | 0.20845 | 0.22400 | 6.94% | [-0.00129, 0.03004] | No |
| 60 min | 0.24363 | 0.25673 | 5.10% | [-0.02252, 0.03557] | No |

These results support an average improvement across initializations, not a
guarantee for every individual VM or a claim of significant gains at all
horizons.

### 3. Historical-context ablation

[Successful run 45147212585](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45147212585),
commit `27bbf79`. At seed 42, train and compare three contexts on common
120-minute history eligibility. Selection criterion is validation macro-VM
MAE averaged over the three horizons. Only the selected context is evaluated
on the test cohort within this experiment.

| Context | Validation MAE 15 min | Validation MAE 30 min | Validation MAE 60 min |
|---|---:|---:|---:|
| 30 min | 0.14118 | 0.16078 | 0.17633 |
| 60 min | 0.13766 | 0.15681 | 0.17476 |
| 120 min | 0.13583 | 0.15466 | 0.17363 |

All MAEs in GB. The validation-selected 120-minute history has these matched
test-cohort results (171 VMs):

| Horizon | TCN MAE (GB) | EWMA MAE (GB) | Reduction | Corrected reduction CI (GB) | Significant |
|---|---:|---:|---:|---|---|
| 15 min | 0.17689 | 0.19888 | 11.06% | [0.00927, 0.03617] | Yes |
| 30 min | 0.20477 | 0.22224 | 7.86% | [-0.00141, 0.03445] | No |
| 60 min | 0.23523 | 0.25465 | 7.63% | [-0.00988, 0.04332] | No |

This is a single-seed result. It is not evidence that 120-minute history
outperforms 60-minute history on test or across seeds. Multi-seed matched
context runs [45156831426](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45156831426)
and [45156878828](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45156878828)
were cancelled during training after the four-hour job limit; their
preprocessing and baseline verification steps passed. No completed
multi-seed context results are claimed. This extension is optional, not a
requirement for the completed six-seed 60-minute result.

## Verification performed and remaining work

- Verified the committed split counts and disjointness (1,139 distinct indices).
- Compiled the retrieved 1,139-VM Python source files successfully.
- Executed the original final model comparison and memory workload cluster
  analyses locally against committed per-VM metric files; both succeeded.
  Four generated CSV files are included in the repository. The matching
  GitHub workflow also [passed](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/45026538655).
- Verified the successful later workflow logs, including dataset
  reconstruction and baseline checks, model evaluation and reported results.
  No fresh full neural-model training was performed in this audit.
- Recovered summary statistics from logs only for the expired later artifacts.
  Preserve the original ZIPs and exact per-VM CSVs from local downloads before
  submission, if available. Do not fabricate missing CSV rows.
- Final report and figures were not present in the audited repository.
  Verify course-specific deliverables and grading instructions, prepare the
  report and final code package, and perform a clean-environment run or smoke
  test as feasible. Keep main unchanged until submission branch approval.

## Reproduction from repository root

Python 3.11 and requirements.txt, plus CPU PyTorch 2.6.0. The full experiments
need the original FastStorage archive; see the README and successful workflow
files for the download/extraction and reproducibility checks. Use the
committed eligibility list and split for an exact comparison. Do not regenerate
the split unless auditing its construction.

To reproduce the existing benchmark statistical analyses without raw data
or PyTorch, install NumPy and pandas and run:

```bash
python src/evaluation/final_model_comparison_bootstrap_1139.py
python src/evaluation/memory_workload_cluster_analysis_1139.py
```

To recreate the shared processed data and windows after extracting the trace:

```bash
python src/data/preprocess_bitbrains_1139vm.py
python src/evaluation/cross_vm_statistical_baselines_1139.py
```

Follow the README's original model training order; the LSTM checkpoint
contains the training-only feature scaler used by iTransformer, TCN,
TSMixer and PatchTST. For the memory-specific studies, run the appropriate
CPU training scripts after processing and baseline reconstruction:

```bash
python src/models/train_memory_feature_ablation_1139.py --self-test
python src/models/train_memory_feature_ablation_1139.py
python src/models/train_memory_seed_stability_1139.py --self-test
python src/models/train_memory_seed_stability_1139.py
python src/models/train_memory_context_ablation_1139.py --self-test
python src/models/train_memory_context_ablation_1139.py
```

Alternatively, manually dispatch the corresponding completed workflows from
the development branch. The workflows currently explicitly check out
`dev/final-audit`; update this convention if designating a different final
submission branch. Download experiment results promptly after completion.
