# Report content plan (format-independent)

This is a working content outline to adapt to the professor's final template.
The numerical evidence, source runs, tables and limitations are preserved in
[FINAL_AUDIT.md](FINAL_AUDIT.md) and [RESOURCE_MANAGEMENT_EXPERIMENT.md](RESOURCE_MANAGEMENT_EXPERIMENT.md). Do not claim this is the final submitted report.

## Research question and contribution

Can a memory demand forecaster learn across virtual machines and predict
unseen VM workloads at 15-, 30- and 60-minute horizons? Compare simple
statistical predictors with cross-VM learned models and investigate
feature/context choices using controlled comparisons. The primary target is
memory usage; CPU is a secondary negative result that clarifies the scope.
The contribution is an empirical, reproducible comparison, a validation-selected memory-specific TCN, and a lightweight adaptive forecasting-to-resource-management pipeline. We propose the decision-tree fusion and simulated allocation approach; the base TCN and other standard architectures are existing model families.

## Data and preprocessing

Bitbrains GWA-T-12 FastStorage: 1,250 source VMs, 1,139 eligible VMs, 8,640
buckets per VM at five-minute intervals. Deduplicate exact records, aggregate
conflicting observations within each bucket by median and retain missing
buckets as NaN. Nine resource features span usage, capacity and throughput.
Use disjoint VM splits (797 training, 171 validation, 171 test) and distinct
time ranges (first 6,048 steps for training targets, last 2,592 for held-out
validation/test). KMeans profile stratification uses initial-period
statistics from all VMs; this is transductive split construction, not an
independent external provider test. Model scaling uses training VMs and
training period only. Use shared eligible windows for fair comparisons.

## Methods

Baselines: last observation persistence, moving average and EWMA.
Learned models: XGBoost, encoder-decoder LSTM, iTransformer, TCN, TSMixer,
PatchTST. Compare direct 12-step horizon outputs at 3/6/12 steps. Select
statistical reference on validation (EWMA for memory, persistence for CPU).
TCN uses causal dilated temporal residual blocks (dilations 1, 2, 4),
a prediction head, AdamW, Smooth L1 loss and validation early stopping.
The memory-specific variant uses six resource-usage features (CPU, memory,
disk R/W, network RX/TX) and one target. The final context study trains
both 12- and 24-step histories at six identical seeds with common
24-step eligible windows. Choose context from the mean validation
macro-VM MAE before testing the selected context.

### Downstream pipeline

Replay all six archived 120-minute TCNs on aligned, non-overlapping hourly blocks; compare the six-seed mean trajectory with EWMA, persistence, fixed/equal blends and a shallow decision-tree convex gate. Divide validation VMs into 57 fit, 57 tune and 57 calibration VMs; test cohort remains fixed. Predict endpoints and hourly peak separately; select candidates by tune macro-VM MAE. Fit empirical residual bounds with constant or seed-spread-normalized margins. Simulate a fixed hourly allocation, rounded in 0.25 GB increments; compare calibrated methods and observed capacity. Only positive capacity records enter allocation/alerting. Report resource consumption and excess/shortfall GB-hours, resizing and shortfall rate; analyze 90%, 95% and 99% nominal calibration levels with 95% as primary. Alerting is supplementary.

## Results and evidence

1. Original benchmark: report pooled MAE reductions relative to EWMA for all
   six models, then show VM-macro results and corrected paired uncertainty.
   Original TCN pooled reductions: 8.50%, 6.59%, 6.01%; lowest MAE among
   original learned models, not established superior to every comparator.
2. Feature ablation: six usage features improve average MAE vs EWMA by
   11.56%, 8.77%, 6.79% (single seed). Compare resource information to a
   memory-only input. Nine-feature capacity inclusion does not establish a
   clear advantage. Older summary data comes from verified workflow logs.
3. Six-seed 60-minute memory-only forecasting: 10.18%, 6.94%, 5.10% mean
   macro-VM MAE reductions vs EWMA; 15-minute corrected interval excludes
   zero. This is a different window cohort from the final matched study.
4. Matched validation context: 60-minute versus 120-minute history MAEs
   (GB): 0.137608/0.136760, 0.157183/0.155181, 0.174929/0.174197.
   Mean score 0.156573 vs 0.155379; 120-minute selected. The 30-minute
   validation contrast's adjusted interval excludes zero.
5. Selected final context: EWMA MAEs 0.198876, 0.222244, 0.254651 GB;
   TCN 0.180223, 0.207509, 0.238065 GB; observed reductions 9.38%, 6.63%,
   6.51%, with all six seeds lower on average at each horizon. Report
   corrected CIs in the evaluation section (all include zero). Do not
   misrepresent consistent observed reductions as population significance.
6. CPU: the original learned models do not beat persistence in MAE;
   present as secondary evidence, not failed primary memory methodology.
7. Downstream on 35,627 hourly blocks from 171 test VMs: validation-selected
   TCN ensemble endpoint MAE reductions vs EWMA 10.78%, 5.32%, 5.60%.
   Adaptive hybrid selected for peak forecast (MAE 0.390328 GB vs EWMA
   0.415911 GB and ensemble 0.404571 GB): 6.15% and 3.52% reductions,
   respectively; corrected paired intervals exclude zero for both peak contrasts.
   Do not directly compare this block protocol to the original dense-window MAEs.
8. Allocation using 32,576 blocks from 162 positive-capacity VMs: at nominal
   95% calibration, constant-margin adaptive fusion reduces allocated/excess
   GB-hours by 4.12%/6.24%, resizing operations by 22.85%, and shortfall
   GB-hours by 3.87% versus calibrated EWMA; block shortfall frequency rises
   from 7.03% to 7.28%. The spread-scaled approach reduces shortfall GB-hours
   by 44.66% while allocating 8.37% more. Show the risk/efficiency trade-off,
   not unconditional superiority. Allocation is simulated, unconstrained by
   real host capacity and based on observed usage rather than unmet demand.
9. Uncertainty: empirical all-VM peak upper coverage improves from 91.71%
   to 94.03% with spread scaling, with wider intervals. Alerts are rare
   (135 positive blocks); adaptive point forecasts improve recall vs EWMA
   but persistence has better F1, and upper bounds produce many false alerts.
   Include as a secondary limitation, not a deployment claim.

## Figures and statistical analysis

Use the three regenerated context plots and the two downstream figures in `results/plots/`. Cite the
original six-model and ablation tables in the audit; keep pooled versus
macro-VM MAE clearly distinct. Use 50,000 paired bootstrap repetitions with
VM resampling, hierarchical seed/VM resampling for the robustness studies,
and family-specific Bonferroni corrections. For downstream, use the predeclared 10,000-repetition paired VM bootstrap and correction across the 14 planned contrasts. The held-out VMs remain a same-source,
historical cohort and were reused during exploratory extensions.

## Conclusion and limitations

Memory forecasting with a learned temporal model yields consistent
observed average improvement over EWMA in this cohort across seeds.
The alternative longer historical context improves matched validation MAE
at each tested horizon. Test only the validation-selected context. The extension demonstrates a useful peak-demand hybrid and the practical risk/efficiency trade-off of forecast-driven allocation.
Limitations: fixed historical cloud trace, same-source VM/profile split,
test cohort reuse between research iterations, heterogeneous workloads,
missing windows, and uncertainty of generalization beyond this trace.
Future work: independent provider/time cohorts, host-constrained scheduling, resize latency/cost, independently calibrated uncertainty and prospective validation.

## Reproducibility and sources to include in the final bibliography

- Official Bitbrains GWA-T-12 dataset description:
  https://atlarge-research.com/gwa-t-12/
- Full experimental configurations and provenance in FINAL_AUDIT.md and RESOURCE_MANAGEMENT_EXPERIMENT.md.
- No-training verifier and original compressed per-VM downstream tables in the repository.
- Archived 12 training trial artifacts and exact final metrics.
- Cite the original publications for the six standard ML architectures,
  EWMA and bootstrap methods using verified bibliographic details when
  the final report template and bibliography requirements are known.
