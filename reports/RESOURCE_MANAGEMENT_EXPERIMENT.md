# Exploratory extension: cross-VM forecasting to proactive memory management

The final verified forecasting study is preserved on `main`. This extension is isolated on `dev/resource-management`; it does not modify existing forecasts, weights, metrics or training scripts. It evaluates whether frozen TCN predictions can support more useful downstream decisions, rather than presuming that an additional model must improve performance.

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

The branch's Actions workflow reuses the original prepared artifact while available. After expiry use the saved ZIP locally. Outputs include aligned hourly predictions, protocol/validation decisions, calibration constants, per-VM and aggregate forecast/allocation tables, alert metrics, paired intervals and exploratory figures. Initially these are uploaded as an Actions artifact; final result evidence will be reviewed before making any submission changes.
