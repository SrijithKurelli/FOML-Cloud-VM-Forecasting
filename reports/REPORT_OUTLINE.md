# Report content plan (format-independent)

This is a working content outline to adapt to the professor's final template.
The numerical evidence, source runs, tables and limitations are preserved in
[FINAL_AUDIT.md](FINAL_AUDIT.md). Do not claim this is the final submitted report.

## Research question and contribution

Can a memory demand forecaster learn across virtual machines and predict
unseen VM workloads at 15-, 30- and 60-minute horizons? Compare simple
statistical predictors with cross-VM learned models and investigate
feature/context choices using controlled comparisons. The primary target is
memory usage; CPU is a secondary negative result that clarifies the scope.
The contribution is an empirical, reproducible comparison and a
validation-selected memory-specific TCN, not a newly invented architecture.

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

## Figures and statistical analysis

Use the three regenerated context plots in `results/plots/`. Cite the
original six-model and ablation tables in the audit; keep pooled versus
macro-VM MAE clearly distinct. Use 50,000 paired bootstrap repetitions with
VM resampling, hierarchical seed/VM resampling for the robustness studies,
and family-specific Bonferroni corrections. The held-out VMs remain a same-source,
historical cohort and were reused during exploratory extensions.

## Conclusion and limitations

Memory forecasting with a learned temporal model yields consistent
observed average improvement over EWMA in this cohort across seeds.
The alternative longer historical context improves matched validation MAE
at each tested horizon. Test only the validation-selected context.
Limitations: fixed historical cloud trace, same-source VM/profile split,
test cohort reuse between research iterations, heterogeneous workloads,
missing windows, and uncertainty of generalization beyond this trace.
Future work: independent provider/time cohorts and prospective validation.

## Reproducibility and sources to include in the final bibliography

- Official Bitbrains GWA-T-12 dataset description:
  https://atlarge-research.com/gwa-t-12/
- Full experimental configuration and provenance in FINAL_AUDIT.md.
- Archived 12 training trial artifacts and exact final metrics.
- Cite the original publications for the six standard ML architectures,
  EWMA and bootstrap methods using verified bibliographic details when
  the final report template and bibliography requirements are known.
