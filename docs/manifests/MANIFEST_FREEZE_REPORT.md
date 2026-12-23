# Frozen Confirmatory Manifest Report (`radMLBench`, v6.0 / Full Imbalanced Benchmark)

> **Anti-peeking (`RAD-LEAK-06`):** Congelamiento determinista 100 % libre de entrenamiento de modelos.
> **Protocolo:** `v6.0` | `cv=5×15×3` | `min_minority_count=12` | `min_imbalance_ratio=1.15` | `k_values=[2, 4, 8, 16]` (`5328` tareas = `37 × 144`)

## Resumen de Cobertura y Compuertas

- **Universo auditado:** `50` datasets (`12` descartados antes de manifiesto por `IR < 1.15` o `n_min < 12`).
- **Elegibles confirmatorios congelados (`READY`):** **`37`** — estratos preespecificados: `IR >= 1.85` (`18`), `1.50 <= IR < 1.85` (`7`), `1.15 <= IR < 1.50` (`12`); estrato de paridad `v5.2` (`IR >= 1.50`): `25`.
- **Excluidos primarios en manifiesto (`EXCLUDED_PRIMARY`):** `1` (Hosny2018B).
- **Agrupación `StratifiedGroupKFold` (`requires_group_kfold=TRUE`):** `2` (Huang2023, Wang2024).
- **Solapamiento GBM (`BraTS-2021`/`UPENN-GBM`):** resuelto pre-manifiesto (`BraTS-2021`, `IR=1.091 < 1.15`, excluido pre-manifiesto; solo `UPENN-GBM` entra en las cohortes elegibles, sin solapamiento GBM).
- **Compuertas:** `validate_manifest=True`, `preflight_ok=True`, `loader_verified=37/37`.

## Tabla de Cohortes en el Manifiesto Congelado

| Dataset | Estado | `n` | `n_min` | `IR` | Features Schema | Z-score Frac | Exact-0 Cols | `E2+RUS` Rank-Def k | Vol Cols | Notas / Exclusiones |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `UCSF-PDGM` | `READY` | 418 | 45 | 8.29 | 7105 | 1.0000 | 0 | `[]` | 14 | `SENSITIVITY_IR_GE_1.85` |
| `HCC-TACE-Seg` | `READY` | 84 | 12 | 6.00 | 420 | 1.0000 | 0 | `[16]` | 8 | `SENSITIVITY_IR_GE_1.85` |
| `Colorectal-Liver-Metastases` | `READY` | 90 | 14 | 5.43 | 525 | 1.0000 | 0 | `[16]` | 10 | `SENSITIVITY_IR_GE_1.85` |
| `NSCLC-Radiogenomics` | `READY` | 144 | 23 | 5.26 | 105 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `Prostate-MRI-US-Biopsy` | `READY` | 773 | 177 | 3.37 | 1015 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `QIN-HEADNECK` | `READY` | 59 | 15 | 2.93 | 210 | 1.0000 | 0 | `[]` | 4 | `SENSITIVITY_IR_GE_1.85` |
| `Granata2024` | `READY` | 51 | 13 | 2.92 | 851 | 1.0000 | 0 | `[16]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `Dai2023` | `READY` | 119 | 31 | 2.84 | 851 | 1.0000 | 0 | `[]` | 0 | `SENSITIVITY_IR_GE_1.85` |
| `Lu2019` | `READY` | 75 | 20 | 2.75 | 657 | 1.0000 | 0 | `[]` | 0 | `SENSITIVITY_IR_GE_1.85` |
| `HNSCC` | `READY` | 93 | 25 | 2.72 | 105 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `Hosny2018C` | `READY` | 183 | 50 | 2.66 | 984 | 1.0000 | 0 | `[]` | 1 | `SENSITIVITY_IR_GE_1.85` |
| `Hosny2018B` | `EXCLUDED_PRIMARY` | 207 | 60 | 2.45 | n/a | n/a | n/a | n/a | n/a | `RAW_NAN_ID_ROW_188_AND_99.9PCT_ZERO_ROW_173_AND_206_WHITESPACE_IDS` |
| `Veeraraghavan2020` | `READY` | 150 | 47 | 2.19 | 200 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `Head-Neck-PET-CT` | `READY` | 91 | 30 | 2.03 | 210 | 1.0000 | 0 | `[]` | 4 | `SENSITIVITY_IR_GE_1.85` |
| `LNDb` | `READY` | 173 | 58 | 1.98 | 105 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `Arita2018` | `READY` | 168 | 57 | 1.95 | 683 | 1.0000 | 12 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `PI-CAI` | `READY` | 969 | 332 | 1.92 | 3045 | 1.0000 | 0 | `[]` | 6 | `SENSITIVITY_IR_GE_1.85` |
| `C4KC-KiTS` | `READY` | 70 | 24 | 1.92 | 315 | 1.0000 | 0 | `[]` | 6 | `SENSITIVITY_IR_GE_1.85` |
| `Zhang2024B` | `READY` | 192 | 66 | 1.91 | 833 | 1.0000 | 0 | `[]` | 2 | `SENSITIVITY_IR_GE_1.85` |
| `WORC-Desmoid` | `READY` | 203 | 72 | 1.82 | 1015 | 1.0000 | 0 | `[]` | 2 | `MILD_IMBALANCE_1.50_TO_1.85` |
| `LGG-1p19qDeletion` | `READY` | 159 | 57 | 1.79 | 2030 | 1.0000 | 0 | `[]` | 4 | `MILD_IMBALANCE_1.50_TO_1.85` |
| `Deng2023` | `READY` | 261 | 94 | 1.78 | 217 | 1.0000 | 0 | `[]` | 0 | `filtered 8 diagnostics_* cols` |
| `Petrillo2023` | `READY` | 128 | 47 | 1.72 | 851 | 1.0000 | 0 | `[]` | 2 | `MILD_IMBALANCE_1.50_TO_1.85` |
| `Li2020` | `READY` | 51 | 19 | 1.68 | 396 | 1.0000 | 0 | `[]` | 2 | `MILD_IMBALANCE_1.50_TO_1.85` |
| `Fusco2022` | `READY` | 54 | 21 | 1.57 | 192 | 1.0000 | 0 | `[]` | 0 | `blinded pilot reusable` |
| `Brancato2023` | `READY` | 58 | 23 | 1.52 | 2380 | 1.0000 | 0 | `[]` | 2 | `MILD_IMBALANCE_1.50_TO_1.85` |
| `Wang2024` | `READY` | 67 | 27 | 1.48 | 280 | 1.0000 | 112 | `[]` | 0 | `LOW_IMBALANCE_1.15_TO_1.50; GroupKFold(ID:strip_lesion_suffix, subj=65)` |
| `UPENN-GBM` | `READY` | 187 | 79 | 1.37 | 11165 | 1.0000 | 0 | `[]` | 22 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `ISPY1` | `READY` | 161 | 69 | 1.33 | 370 | 1.0000 | 1 | `[]` | 1 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Zhang2024A` | `READY` | 255 | 110 | 1.32 | 3850 | 1.0000 | 0 | `[]` | 4 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Meningioma-SEG-CLASS` | `READY` | 88 | 38 | 1.32 | 2030 | 1.0000 | 0 | `[]` | 4 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Keek2020` | `READY` | 273 | 119 | 1.29 | 1322 | 1.0000 | 0 | `[]` | 1 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Head-Neck-Radiomics-HN1` | `READY` | 137 | 61 | 1.25 | 105 | 1.0000 | 0 | `[]` | 2 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Ahn2021` | `READY` | 114 | 51 | 1.24 | 108 | 1.0000 | 0 | `[]` | 1 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Ramella2018` | `READY` | 91 | 41 | 1.22 | 242 | 1.0000 | 0 | `[]` | 0 | `LOW_IMBALANCE_1.15_TO_1.50` |
| `Hosny2018A` | `READY` | 293 | 134 | 1.19 | 984 | 1.0000 | 983 | `[]` | 1 | `LOW_IMBALANCE_1.15_TO_1.50; max_row_zero=1.00` |
| `Huang2023` | `READY` | 212 | 97 | 1.19 | 854 | 1.0000 | 0 | `[]` | 2 | `LOW_IMBALANCE_1.15_TO_1.50; GroupKFold(Id, subj=207)` |
| `Hunter2023` | `READY` | 520 | 238 | 1.18 | 1998 | 1.0000 | 0 | `[]` | 0 | `LOW_IMBALANCE_1.15_TO_1.50` |
