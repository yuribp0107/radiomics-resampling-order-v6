# radiomics-resampling (Protocol `v6.0` · Release `v6.0.2`)

Reproducible benchmarking framework evaluating the paired effect of fold-internal resampling order (**Route E2**: `resample -> select` vs. **Route E1**: `select -> resample`), alongside unweighted (`R0_NONE`) and inverse-class-weighted (`R0_CW`) baselines, across **37 clean imbalanced `radMLBench` cohorts** (`IR >= 1.15`, `7,214` rows, `2,436` minority events) under leakage-free `5 x 15 x 3` stratified nested cross-validation (`5,328` atomic tasks; `CALIBRATION_FREE` primary AUPRC endpoint).

## Packaging Lineage & Cryptographic Provenance

- **Executed Confirmatory Tag:** `v6.0.1-pre-results` (commit `3d57b1d474e02e037470b0874a07e611260edf78`, original package name `radiomics_codex`).
- **Publication Release:** `v6.0.2` (refactored package `radiomics_resampling`, distribution `radiomics-resampling`), preserving bit-identical frozen contracts and manifests:
  - `configs/scientific_contract.yaml` SHA-256: `8d32ee6ac0b9380d184588ee67f94d19b5578733cca67196ce2f097ea56cfc98`
  - `configs/confirmatory_experiment.yaml` SHA-256: `ebd18b774818e903f69a12ae650d358abdafffd6eced0b9efc031a0e7d678931` (canonical `9324d60e9c5c34be3a0006f09f9176a55ea9f34f73e4c54a2d0128b26c39b1a8`)
  - `docs/manifests/dataset_sampling_manifest.csv` SHA-256: `862ab2a0eb0a8b5ac0aad6931fef2e55d28681c555c551808d19c94b51a6b4a0`
  - `docs/manifests/frozen_candidates.json` SHA-256: `51a8c37ebc518cce481b64d01dcc053d47238c6ac9f825aa947e43789ddf6a1b`
- **Pinned Upstream Dataset Corpus:** `radMLBench` commit `f757f7b2f2659800a5c0951ec91ff9b37abab130` (`37` `READY` cohorts + `1` primary exclusion `Hosny2018B`; `12` excluded pre-manifest by `IR < 1.15`).

## Dual-Infrastructure Reproducibility Ledger

All `5,328` nested-CV tasks were executed independently on two compute infrastructures using the identical `configuration_sha256` (`9324d60e...`) and `manifest_sha256` (`862ab2a0...`):

1. **Primary Compute Ledger — SLURM HPC Leftraru (`run_id: v60_full`):**
   - Execution index: `slurm_v60_full_execution_index.json` (SHA-256 `0ad29510093488809dc5b462a09b800c42ebc824dc78a436cbc10457ecbb3792`, `5,328 / 5,328` `SUCCESS`, `1,970.49 h` total wall time).
2. **Independent Replication — Google Cloud VM (`run_id: h1_v60`, `attempt_id: gcp_std32_full`):**
   - Execution index: `gcp_h1_v60_execution_index.json` (SHA-256 `55a3f584a9d62560a749dea825162338f4a0c009c1ee5f926e224eb8c19e34e2`, `5,328 / 5,328` `SUCCESS`).
   - Complete raw out-of-fold predictions and fold traces (`10,656` files = `5,328` OOF + `5,328` traces) are archived in Zenodo (`raw_h1_v60_complete.tar.gz`).
- **Zenodo Archive:** `https://doi.org/10.5281/zenodo.25581942` (reserved DOI `10.5281/zenodo.25581942`; hosts frozen 38-cohort CSV cache, SLURM + GCP task summaries, raw OOF/fold traces, parity report, and near-duplicate audit outputs).

## Repository Layout

- `configs/` — Frozen scientific contract, confirmatory experiment YAML, and SLURM `.sbatch` templates.
- `docs/manifests/` — Frozen 37-cohort sampling manifest, candidate ledger, and per-cohort feature schemas.
- `src/radiomics_resampling/` — Leakage-free nested-CV engine, selectors, samplers, classifiers, prior-shift/STRATOS calibrators, and provenance validators.
- `scripts/` — Manifest freeze, SLURM/GCP runners, and confirmatory statistical analyzer.
- `tests/unit/` — Unit test suite verifying leakage isolation, KKT active-set behavior, MNAR guards, and statistical estimators.
- `manuscript_reproducibility/` — Publication figure generators (`assets_final/`, `generate_graphical_abstract.py`), `audit_near_duplicates_35_unlinked.py`, `verify_cross_infra_parity.py`, `verify_ere_revised.py`, and `verification_reports/`.

## Quick Verification Commands

```bash
# 1. Install in editable mode and run unit tests
pip install -e ".[dev,statistics]"
pytest -q

# 2. Verify frozen manifest (37 READY + 1 EXCLUDED_PRIMARY)
python scripts/freeze_radmlbench_manifest.py --verify-existing-manifest

# 3. Verify 5,328-task SLURM vs. GCP scientific parity (against Zenodo archives)
python manuscript_reproducibility/verify_cross_infra_parity.py \
  --slurm-tar /path/to/confirmatory_runs_v60_summary.tar.gz \
  --gcp-zip /path/to/summary_v60.zip \
  --out-dir ./parity_out

# 4. Run feature-space near-duplicate audit across all 37 cohorts
python manuscript_reproducibility/audit_near_duplicates_35_unlinked.py \
  --csv-dir /path/to/radmlbench_frozen_csvs \
  --manifest docs/manifests/dataset_sampling_manifest.csv \
  --out-dir ./near_duplicate_audit_out

# 5. Regenerate all 18 publication figures (PNG + PDF)
python manuscript_reproducibility/assets_final/generate_all_figures_aligned.py
python manuscript_reproducibility/generate_graphical_abstract.py
```

## License

Distributed under the MIT License ([LICENSE](LICENSE)).
