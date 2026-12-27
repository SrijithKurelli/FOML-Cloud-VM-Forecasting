# Run instructions — cross-VM forecasting and proactive memory management

## 1. Choose the verification level

| Level | What it demonstrates | Raw dataset | CPU PyTorch |
|---|---|---|---|
| A — offline evidence verification | VM-disjoint splits, archived trial and checkpoint hashes, matched validation/test rows, selection, final metrics and both 50,000-repetition paired bootstraps | No | No |
| B — original benchmark analysis | Recompute the four six-model/bootstrap and workload-cluster CSVs in an isolated temporary directory | No | No |
| C — saved-model smoke test | Strictly load all 12 actual saved TCN state dictionaries and forward-pass synthetic inputs | No | Yes |
| D — full forecast replay/training | Regenerate original forecasting predictions or train the original models | Yes | Yes |
| E — offline downstream evidence | Verify exact per-VM evidence, forecast/allocation summaries and corrected VM bootstrap | No | No |
| F — downstream replay | Generate hourly predictions from the six archived TCNs, fit the lightweight gate and simulate allocations | Prepared data | Yes |

Levels A–C and E require **no model training** and are the recommended first checks for the evaluator. They cannot establish independently recreated raw-data predictions; those require levels D (original forecasts) or F (downstream replay). The full training and final selected-context evaluation were actually run in GitHub Actions (see [audit](reports/FINAL_AUDIT.md)).

## 2. Setup

Use Python 3.11 (as in GitHub Actions) and Git. From a fresh clone of the main branch:

```bash
git clone --branch main https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting.git
cd FOML-Cloud-VM-Forecasting
python -m venv .venv
```

If the repository is private, clone using an authorized GitHub account. On Linux/macOS activate with:

```bash
source .venv/bin/activate
```

On Windows PowerShell activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

With the environment active:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-audit.txt
```

Run all subsequent commands from the repository root. If a final submission branch or ZIP is supplied instead, use that checked-out/extracted repository rather than the main branch.

## 3. Offline verification (levels A and B)

```bash
python src/evaluation/verify_final_submission.py --reproduce-original
```

This verifies the 797/171/171 VM split and time boundaries, every archived validation trial and checkpoint hash, validation-only context selection, 6,156 validation rows, 3,078 test rows, per-seed and aggregate MAE, confidence intervals, and the four original statistical CSVs. The original analyses run in a temporary directory; committed metrics are not overwritten.

Expected final line:

```text
FINAL SUBMISSION EVIDENCE VERIFICATION PASSED
```

To regenerate figures from the exact committed CSVs:

```bash
python src/evaluation/plot_final_memory_context_1139.py
```

The figures are saved to `results/plots/`. Minor font/rendering differences may occur on different operating systems.

## 4. Load the actual archived models (level C)

Install PyTorch CPU 2.6.0, the original training environment version:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python src/evaluation/verify_final_submission.py --reproduce-original --check-models
```

The extra flag strictly loads all 12 checkpoint state dictionaries and verifies the expected input/output shapes and finite outputs. It uses synthetic inputs solely for interface/weight compatibility verification, not to estimate prediction accuracy.

## 5. Reproduce actual forecasts (level D, optional)

The processed arrays and original raw trace are not version-controlled. This is deliberate: the verified metrics and small final checkpoint archive are bundled, not the raw dataset. To use the exact prepared arrays, obtain the `context-seed-prepared` artifact from the original [training run](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/51916169007) while available, and extract at the repo root so the paths match the manifest. The prepared artifact has limited retention, unlike the archived model weights and result records in this repository.

If the artifact has expired, obtain the Bitbrains FastStorage dataset from its [official source](https://atlarge-research.com/gwa-t-12/). The successful workflows document the specific verified Zenodo mirror (MD5) and exact archive SHA-256 in `results/metrics/experiment_dataset_sha256.txt`. Extract the 1,250 CSVs directly under `data/raw/bitbrains/fastStorage/2013-8/`.

Install the full project requirements (core numerical dependencies are pinned) and CPU PyTorch from section 4:

```bash
python -m pip install -r requirements.txt
python src/data/preprocess_bitbrains_1139vm.py
python src/evaluation/cross_vm_statistical_baselines_1139.py
```

Use the committed eligible-VM list and split files; do not regenerate them for exact reproduction. For exact checkpoint replay, first compare source hashes and all prepared array hashes with the frozen manifest. On POSIX:

```bash
sha256sum --check results/metrics/context_prepared_sha256.txt
```

Cross-platform archive bytes may differ; investigate any mismatch against the documented preprocessing and baseline checks, rather than disabling verification. Exact input bytes are needed to claim exact replay.

To evaluate the saved **validation-selected** 120-minute TCN across all six seeds, from a **disposable copy** of the repository with verified inputs:

```bash
python src/models/run_memory_context_seed_matrix_1139.py --mode test --matrix-dir artifacts/context_trials --epochs 10 --bootstrap-reps 50000
```

This writes evaluation files to `results/metrics/`; using a separate copy protects the original frozen evidence. Forecasts are evaluated only for the context selected by the recorded validation results. Tiny numeric differences are possible across CPU/platform builds.

For the complete original six-model training procedure and order (LSTM checkpoint supplies the training-only scaler for subsequent deep models), follow the [README](README.md). The full matched-context training workflow is manual because it is expensive: `memory-context-seed-stability-full.yml`. It is not necessary for routine grading when the checkpoints and results are already provided.

## 6. Downstream resource management verification (level E)

From the repository root, using only the audit requirements:

```bash
python src/evaluation/verify_resource_management.py
```

Expected final line:

```text
RESOURCE MANAGEMENT EVIDENCE VERIFICATION PASSED
```

This independently rebuilds the 28 forecasting summary rows, 25 allocation-policy summary rows and 14 corrected paired-VM bootstrap comparisons from the **original per-VM CSV bytes** (stored as `.csv.gz`). It checks the source selection/manifest identity, exact validation VM partition, validation-only selection scores, matched block cohorts, accounting identities, artifact hashes, and calibration/alert record sanity. It does not rerun checkpoint inference, gate fitting or alert ranking without the prediction windows.

The committed figures are hash-checked against the original successful [workflow artifact](https://github.com/SrijithKurelli/FOML-Cloud-VM-Forecasting/actions/runs/52129645495/artifacts/17984242447). To regenerate them from the archived summary CSVs, use a disposable checkout, since platform-dependent figure bytes may differ:

```bash
python src/management/plot_management.py
```

If the full result backup named `FOML-Cloud-VM-Forecasting_Resource_Management_Results.zip` is supplied separately, check its complete ZIP and all component hashes:

```bash
python src/evaluation/verify_resource_management.py --artifact-zip path/to/FOML-Cloud-VM-Forecasting_Resource_Management_Results.zip
```

This backup contains the original per-window predictions and all uncompressed result tables. It is not needed for the default grading checks.

## 7. Reproduce the downstream experiment (level F, optional)

In a **disposable copy**, extract the exact prepared input backup (`FOML-Cloud-VM-Forecasting_Prepared_Dataset_Backup.zip`, or the original prepared artifact from section 5) at the repository root. This replay requires six existing checkpoints but **no TCN retraining**. Set up the audit packages, CPU PyTorch from section 4, and scikit-learn:

```bash
python -m pip install scikit-learn==1.6.1
python src/management/evaluate_management.py --self-test
python src/management/generate_predictions.py --threads 4
python src/management/evaluate_management.py
python src/management/plot_management.py
```

This verifies the prepared dataset and all six checkpoint hashes, recreates the fixed non-overlapping hourly blocks, fits the downstream gate on the fitting VMs, selects candidates on tuning VMs, calibrates margins on calibration VMs and assesses the fixed test cohort. The simulated allocation decisions are made from observed history at each hour's origin. Replaying the full experiment writes into the disposable copy; do not overwrite the frozen submitted evidence in the grading copy.

Alternatively, unpack the already verified prediction ZIP to an auxiliary folder and run only the downstream fitting/calibration/evaluation using its prediction file (no PyTorch required):

```bash
python src/management/evaluate_management.py --input path/to/predictions/resource_management_blocks_1139_v1.npz --output replay_metrics
```

Compare the reconstructed tables with the original `metrics/resource_management_1139_v1/` files from the ZIP. The independently performed local replay matched all seven CSVs within relative tolerance 2e-5 and absolute tolerance 1e-7; validation partitions and selected methods matched exactly. See [the experiment report](reports/RESOURCE_MANAGEMENT_EXPERIMENT.md) for limitations.

## 8. Key files for grading

- `README.md`: problem, dataset, method and quick results.
- `reports/FINAL_AUDIT.md`: original forecasting evidence, limitations, run provenance.
- `reports/RESOURCE_MANAGEMENT_EXPERIMENT.md`: exact downstream protocol, results and interpretation.
- `reports/REPORT_OUTLINE.md`: format-independent report content, not the final required course report.
- `results/metrics/`: full-precision context evaluation and original benchmark CSVs; experiment configuration and hashes.
- `results/plots/`: final context selection, test comparison and confidence interval figures.
- `artifacts/context_trials/`: all 12 original training trial artifacts (weights, validation scores, provenance).
- `src/evaluation/verify_final_submission.py`: original no-training verification entry point.
- `src/evaluation/verify_resource_management.py`: downstream no-training verification.
- `src/management/`: frozen checkpoint replay, adaptive fusion, uncertainty calibration, allocation and alert evaluation.

Older feature-ablation and 60-minute seed stability result archives expired on GitHub; their logged summary values and workflow links remain in the audit, and their original ZIPs should be recovered separately if available. Do not cite the earlier 60-minute and final 120-minute test MAEs as a matched head-to-head comparison: their eligibility sets differ.

The professor's final course submission format has not yet been released. This guide covers technical evaluation and reproduction, not unannounced submission rules.
