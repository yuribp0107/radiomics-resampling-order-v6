# Feature-Space Near-Duplicate Audit Report (37 Retained `radMLBench` Cohorts)

- **Script:** `audit_near_duplicates_35_unlinked.py`
- **Dataset Cache:** `radMLBench` pinned commit `f757f7b2f2659800a5c0951ec91ff9b37abab130` (37 `READY` cohorts from `dataset_sampling_manifest.csv`, SHA-256 `862ab2a0eb0a8b5ac0aad6931fef2e55d28681c555c551808d19c94b51a6b4a0`)
- **Thresholds:** `exact_frac >= 0.95` ($|x_i - x_j| \le 10^{-12}$), OR `feature_pearson_r >= 0.999`, OR `rms_z_l2_dist <= 0.05`

## Key Findings

1. **Full Coverage:** `37 / 37` `READY` cohorts scanned (`0` missing).
2. **Positive Control (`Huang2023`):** `5 / 5` bit-identical minority-class pairs (`(191,206)`, `(192,207)`, `(193,208)`, `(194,209)`, `(195,210)`; `852–854 / 855` exact-equal features, `Target = 1`) recovered.
3. **Linked Multi-Lesion Control (`Wang2024`):** `0` feature-space near-duplicate pairs (native `ID` suffix grouping `MCH3032_1/_2` and `MCH3251_1/_2` remains the sole multi-lesion source).
4. **35 Unlinked Cohorts:** `34 / 35` unlinked cohorts returned **0 flagged pairs** (`max_r <= 0.99328`, `min_rms_l2 >= 0.12327`).
5. **Single Flagged Unlinked Pair (`Hosny2018A`):** `1` pair flagged (`row_i=150, row_j=240`, `ID=151` vs `ID=241`, `Target=0` vs `Target=1`, `same_target=False`, `983/984` exact-equal near-zero-imputed features, `rms_z_l2_dist=0.034603`). This is the exact upstream near-zero imputation anomaly already disclosed in ESM Table S4 (`L152`, `L242`) and isolated in the reduced sensitivity tiers (`N = 33`, `N = 29`, `N = 26`, `N = 25`).

## Conclusion

No undetected feature-space near-duplicate or same-class duplicate leakage exists across any of the 35 unlinked `radMLBench` cohorts.
