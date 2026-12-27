# Exploratory extension: cross-VM forecasting to proactive memory management

The original verified forecasting study was frozen on `main` before the extension was developed on `dev/resource-management`. The extension leaves the existing forecasts, weights, metrics and training scripts unchanged. It evaluates whether frozen TCN predictions can support more useful downstream decisions, rather than presuming that an additional model must improve performance.

## Predeclared experiment

- Replay all six original validation-selected 120-minute memory TCN checkpoints (seeds 7, 21, 42, 84, 123, 2026), reconstructing the training-only scaler and verifying the prepared-data/checkpoint SHA-256 hashes. No TCN retraining.
- Use the same original 171 validation and 171 test VMs, on non-overlapping 60-minute blocks in the final 30% of the trace. Each block uses the latest 24 five-minute observations at its origin and predicts the following 12 observations. A common block requires complete 24-step all-feature history, complete future memory observations. Allocation and alert evaluation additionally require positive known-origin capacity; zero-capacity observations are retained for forecasting where otherwise eligible. Allocation calibration uses only positive-capacity calibration blocks. Report both cohort sizes. This is a different, explicitly matched eligibility/window protocol from the original per-horizon results, so report the new baseline and forecast values separately.
- Compare 15-, 30-, and 60-minute endpoints and the maximum memory usage across each hour. The ensemble averages the six independent predicted trajectories; its peak forecast is the maximum of that mean trajectory. Seed dispersion is the standard deviation of the individual endpoint forecasts or individual seed peaks.
- Randomly partition validation VMs once into three disjoint groups of 57 (seed 20261228): fit, tune, calibration. Fit a fixed convex EWMA/TCN weight (21-point grid minimizing macro-VM MAE) and an adaptive convex gate (depth-3 decision tree, minimum 100 samples per leaf) predicting an ideal blend weight using causal historical features, the archived model outputs and seed dispersion. The gate minimizes a weighted regression loss on clipped ideal weights, not the test MAE directly. Compare against EWMA, persistence, TCN ensemble and equal blend. The candidate with minimum tune macro-VM MAE is selected separately for each target, with fixed order for ties.
- The original TCN checkpoints used the entire validation cohort during early stopping. These groups are disjoint for the downstream stages, but calibration is empirical rather than formally distribution-free. Learn VM-weighted signed residual quantiles on the calibration group. Report 90% two-sided interval coverage and width (5th/95th residual quantiles, containing the point prediction), and 95% one-sided upper coverage. Compare constant margins against a spread-normalized margin for the selected method (scale floor 0.05 GB).
- Simulate hourly memory allocation: allocate the calibrated upper peak estimate, round up in hypothetical 0.25 GB increments, minimum 0.25 GB, hold constant over the next hour. Run sensitivity at nominal upper coverage 90%, 95% (primary), 99%. Reference policies: capacity observed at the origin held constant, calibrated persistence (reactive), EWMA, TCN ensemble, fixed/equal/adaptive blends, selected method with/without spread calibration. No capacity at the future target time enters the decision.
- Metrics: total allocated/excess/shortfall GB-hours, macro-VM hourly block and five-minute shortfall rates, resizing actions between adjacent eligible hours, and matched forecast MAE/RMSE. A simulated shortfall is a discrepancy between allocated amount and observed memory usage, not an observed SLA breach. Resource savings are simulated, not actual cost savings; the trace measures usage, not counterfactual unmet demand. Allocation may exceed observed capacity and assumes instant unconstrained resizing rather than physical host feasibility.
- Optional downstream alerts: classify if the observed future-hour peak is at least 80% of the capacity known at the origin; compare point and selected upper forecasts for precision, recall, F1, false-positive rate, average precision (PR-AUC summary) and ROC-AUC. Report prevalence. This label represents a hypothetical high-utilization event, not a recorded incident.
- Predeclared paired VM bootstrap (10,000 replicates, correction across the fixed family of forecast and primary allocation contrasts). The test cohort was already used in prior forecasting work; all new results remain exploratory, not an independent replication. No repeated test-driven tuning. Promote this branch only after reviewing results and their limitations.

## Reproduction

Extract the verified prepared-data backup (exact original ZIP from Actions run 51916169007, artifact 17899777308) at repository root. It includes processed arrays, evaluation masks, and the source checksum manifest. The original trial checkpoints and selection evidence are committed. Install the audit requirements and CPU PyTorch plus scikit-learn:

```bash
python -m pip install -r requirements-audit.txt scikit-learn==1.6.1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python src/management/evaluate_management.py --self-test
python src/management/generate_predictions.py --threads 4
python src/management/evaluate_management.py
python src/management/plot_management.py
```

The branch's Actions workflow reuses the original prepared artifact while available. After expiry use the saved ZIP locally. Outputs include aligned hourly predictions, protocol/validation decisions, calibration constants, per-VM and aggregate forecast/allocation tables, alert metrics, paired intervals and exploratory figures. These were uploaded as an Actions artifact; the reviewed original per-VM CSV bytes, summary metrics, protocol and plots are now archived in Git for offline verification.

## Completed experiment results

[Successful experiment run 52129645495](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/52129645495) executed the frozen workflow, verified the source data and all six archived checkpoints, replayed the forecasts, fitted/calibrated the downstream models, generated plots and uploaded the exact result artifact. Forecasting used 35,875 validation hourly blocks and 35,627 test hourly blocks across 171 VMs in each split; allocation/alerting used 32,576 test hourly blocks across 162 VMs with positive capacity. Nine test VMs had no positive capacity on eligible hourly origins. The calibration subset for allocation contained 10,728 blocks across 52 VMs.

### Forecasting results on matched hourly origins

| Target | Validation-selected method | EWMA macro-VM MAE (GB) | Selected MAE (GB) | MAE reduction vs EWMA |
|---|---|---:|---:|---:|
| 15-minute endpoint | TCN ensemble | 0.197325 | 0.176061 | 10.78% |
| 30-minute endpoint | TCN ensemble | 0.228806 | 0.216642 | 5.32% |
| 60-minute endpoint | TCN ensemble | 0.245029 | 0.231317 | 5.60% |
| 60-minute peak | Adaptive TCN–EWMA blend | 0.415911 | 0.390328 | 6.15% |

The validation-selected adaptive blend reduces hourly peak MAE by 3.52% relative to the TCN ensemble (0.404571 GB). In the paired VM-level bootstrap with correction across 14 contrasts, the hourly peak MAE reduction intervals are [0.011309, 0.038572] GB versus EWMA and [0.006142, 0.025816] GB versus TCN ensemble. The 15-minute TCN-ensemble versus EWMA interval also excludes zero [0.002348, 0.041077] GB; the 30- and 60-minute endpoint intervals span zero. Adaptive fusion is not the validation-selected method for the three point endpoints and is not a universal forecasting improvement. We retain the frozen original forecasting results separately, because the new non-overlapping hourly block protocol is different.

### Forecast-guided memory allocation — primary nominal 95% upper level

| Simulation policy | Allocated GB-hours | Excess GB-hours | Shortfall GB-hours | Macro-VM block shortfall rate | Resizing operations |
|---|---:|---:|---:|---:|---:|
| Observed capacity at origin | 324,277.72 | 303,250.26 | 1.14 | 0.012% | 849 |
| Calibrated persistence | 59,593.00 | 40,555.54 | 1,991.14 | 7.092% | 8,762 |
| Calibrated EWMA | 59,723.50 | 40,587.36 | 1,892.46 | 7.029% | 7,090 |
| Calibrated TCN ensemble | 57,761.75 | 38,748.03 | 2,014.88 | 7.513% | 4,983 |
| Adaptive blend, constant margin | 57,262.75 | 38,053.46 | 1,819.31 | 7.280% | 5,470 |
| Adaptive blend, spread-scaled margin | 64,722.25 | 44,740.96 | 1,047.31 | 5.224% | 6,540 |

Compared with equally calibrated EWMA, constant-margin fusion uses 4.12% fewer allocated GB-hours, 6.24% fewer excess GB-hours, 3.87% fewer shortfall GB-hours and 22.85% fewer resizing operations, but its block shortfall rate is 0.251 percentage points higher. The corrected paired interval for the reduction in excess GB-hours per evaluated hour is [0.055820, 0.096844] GB-hours/hour. The spread-scaled approach reduces shortfall GB-hours by 44.66% relative to EWMA at the cost of 8.37% more allocated GB-hours; the corrected paired interval for shortfall reduction per hour is [0.007822, 0.049810]. The actual shortfall rates do not necessarily attain the nominal calibration target. These are two distinct risk/efficiency operating points, not an unconditional improvement on every metric. The 90% and 99% sensitivity points are preserved in the CSV. The observed-capacity reference exhibits very little shortfall and should not be treated as a like-for-like safety target; large allocation reductions relative to that reference sacrifice reliability.

### Prediction uncertainty and alerts

For hourly peak prediction with all 171 test VMs, the adaptive blend's empirical upper coverage improves from 91.71% with a constant margin to 94.03% with seed-spread scaling; two-sided coverage increases from 85.31% to 87.57%, with mean interval width increasing from 0.850 to 1.078 GB. The 95% nominal one-sided level is not a guarantee of 95% realized coverage.

Only 135 of 32,576 positive-capacity test blocks (0.414%) cross the 80% hypothetical utilization threshold. Adaptive peak point forecasts have 96.55% precision, 20.74% recall and F1 0.341; EWMA gives 95.65%, 16.30% and F1 0.278, respectively. Persistence has slightly better F1 (0.382), and EWMA has higher average precision than the adaptive blend (0.360 versus 0.352). Upper-bound alerts produce excessive false positives, so alerting is a secondary limitation/diagnostic, not a recommended deployment policy.

### Verification and evidence

The source artifact was downloaded and the original ZIP SHA-256 matched GitHub's recorded digest. Every CSV (including both full per-VM tables) was independently recomputed locally from the exact replay predictions; all matched within relative tolerance 2e-5 and absolute tolerance 1e-7, with exact validation VM partitions and model choices. The complete original artifact ZIP (including the large prediction array) remains separate from Git. Aggregate tables, the original per-VM CSVs in lossless gzip form, protocol, calibration values, paired-VM intervals and the artifact's component checksums are preserved under [results/metrics/resource_management_1139_v1](../results/metrics/resource_management_1139_v1/). Both figures were generated and inspected. Results support adding peak forecasting and risk-aware allocation as our principal exploratory extension; alerts should remain supplementary. The original test cohort is reused, and no real cloud allocation actions or costs were measured.

The submission-grade offline verifier `python src/evaluation/verify_resource_management.py` reconstructs all 28 forecast summary rows, 25 allocation summary rows and 14 corrected paired-VM comparisons from the committed evidence. It verifies both original per-VM CSV byte hashes after decompression, the two committed figures, protocol and source identity, and independently checks group membership and numerical accounting. The full ZIP is optional (pass `--artifact-zip` to verify all component bytes). Alert ranking metrics require the externally backed-up per-window predictions for replay. No training or raw dataset is required for the standard offline verification.
