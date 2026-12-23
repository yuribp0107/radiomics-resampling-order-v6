"""Regression and contract tests for Problem 4 (radMLBench universe, k-grid, and MAYOR-M4)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radiomics_resampling.configuration import (
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.evaluation.diagnostics import (
    audit_radiomics_table_diagnostics,
    detect_volume_columns,
)
from radiomics_resampling.loaders.dataset_loader import (
    DatasetLoader,
    DatasetValidationError,
)
from radiomics_resampling.scientific_contract import (
    H1_CONTEXTS_PER_SAMPLER,
    H1_CORE_CONTEXT_COUNT,
    H1_INCLUDED_K_VALUES,
    H1_PROPOSED_CONTEXT_COUNT,
    contract_approval_issues,
    load_scientific_contract,
)
from radiomics_resampling.validation.manifest import (
    REQUIRED_COLUMN_ORDER,
    recommended_min_imbalance_ratio,
    recommended_min_minority_count,
    validate_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_problem4_contract_and_config_144_grid_and_ir_150_bound():
    assert H1_INCLUDED_K_VALUES == (2, 4, 8, 16)
    assert H1_CONTEXTS_PER_SAMPLER == 36
    assert H1_CORE_CONTEXT_COUNT == 108
    assert H1_PROPOSED_CONTEXT_COUNT == 144

    contract_path = REPO_ROOT / "configs" / "scientific_contract.yaml"
    config_path = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"
    contract = load_scientific_contract(str(contract_path))
    config = load_experiment_config(str(config_path))

    assert contract_approval_issues(contract) == []
    assert confirmatory_configuration_issues(config, str(REPO_ROOT)) == []

    contextual = contract["hypothesis_hierarchy"][
        "contextual_multidimensional_proposal"
    ]
    assert contextual["included_k_values"] == [2, 4, 8, 16]
    assert contextual["proposed_context_count"] == 144

    assert config["search_space"]["k_values"] == [2, 4, 8, 16]
    assert config["inference"]["contextual_analysis"]["proposed_context_count"] == 144
    assert config["inference"]["contextual_analysis"]["contexts_per_sampler"] == 36
    assert config["eligibility"]["min_minority_count"] == 12
    assert config["eligibility"]["min_imbalance_ratio"] == pytest.approx(1.15)
    assert config["validation"]["outer_repeats"] == 15


def test_problem4_manifest_accepts_ir157_and_rejects_ir133(tmp_path: Path):
    assert recommended_min_minority_count() == 12
    assert recommended_min_imbalance_ratio() == pytest.approx(1.15)

    data_file = tmp_path / "dummy.csv"
    data_file.write_text("id,target,f1\n0,0,1.0\n", encoding="utf-8")
    data_sha = _sha256_bytes(data_file.read_bytes())

    schema_file = tmp_path / "schema.csv"
    schema_file.write_text("feature_name\nf1\n", encoding="utf-8")
    schema_sha = _sha256_bytes(schema_file.read_bytes())

    link_file = tmp_path / "link.json"
    link_file.write_text(json.dumps({"subjects": 1}), encoding="utf-8")
    link_sha = _sha256_bytes(link_file.read_bytes())

    # D000: Fusco2022-like IR = 22 / 14 = 1.5714 (>= 1.50 -> accepted)
    # D001: Near-balanced IR = 20 / 15 = 1.3333 (< 1.50 -> rejected)
    # D002: Minority-deficient n_min = 11 < 12, IR = 44 / 11 = 4.0 (-> rejected)
    specs = [(14, 36), (15, 35), (11, 55)]
    rows = []
    for idx, (n_pos, n_tot) in enumerate(specs):
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN")
        row.update(
            {
                "dataset_id": f"D{idx:03d}",
                "cohort_family": f"CF{idx:03d}",
                "n_samples": str(n_tot),
                "n_subjects": str(n_tot),
                "n_features": "1",
                "n_positives": str(n_pos),
                "p_over_n_ratio": format(1.0 / n_tot, ".6g"),
                "imbalance_ratio": format((n_tot - n_pos) / n_pos, ".6g"),
                "patient_id_column": "id",
                "requires_group_kfold": "FALSE",
                "phase": "confirmatory",
                "status": "READY",
                "artifact_status": "PRESENT_VERIFIED",
                "overlap_status": "NOT_APPLICABLE",
                "expected_file_path": data_file.name,
                "sha256_checksum": data_sha,
                "feature_schema_path": schema_file.name,
                "feature_schema_sha256": schema_sha,
                "linkage_artifact_path": link_file.name,
                "linkage_artifact_sha256": link_sha,
            }
        )
        rows.append(row)

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerows(rows)

    report = validate_manifest(
        str(manifest_path),
        str(tmp_path),
        min_minority_count=12,
        min_imbalance_ratio=1.50,
    )
    assert report.is_valid is False
    assert report.insufficient_imbalance_ratio == ["D001"]
    assert report.insufficient_minority_count == ["D002"]
    assert report.min_imbalance_ratio_enforced == pytest.approx(1.50)


def test_problem4_detect_volume_columns_radmlbench_coverage_and_exclusions():
    cols = [
        "original_shape_Volume",
        "edema_on_MNI_Total_Volume",
        "VolumeCC",
        "VolumeMM",
        "diff-Volume",
        "original_shape_VoxelVolume",
        "original_shape_MeshVolume",
        "original_shape_SurfaceVolumeRatio",
        "surface2volumeratio",
        "ratio_volume",
        "diagnostics_Mask-original_VolumeNum_t1c",
        "Shape_volumeNumber",
        "VolumeCount",
        "Shape_volumeDensityBB",
        "glcm_JointEnergy",
    ]
    detected = detect_volume_columns(cols)
    assert detected == [
        "original_shape_Volume",
        "edema_on_MNI_Total_Volume",
        "VolumeCC",
        "VolumeMM",
        "diff-Volume",
        "original_shape_VoxelVolume",
        "original_shape_MeshVolume",
    ]


def test_problem4_table_diagnostics_upstream_m4_and_rus_rank_deficiency():
    rng = np.random.default_rng(7)
    n_samples = 48  # 12 minority + 36 majority -> inner RUS n_fit_floor = 12 (< 16)
    y = np.array([1] * 12 + [0] * 36, dtype=int)

    def _zscore(arr: np.ndarray) -> np.ndarray:
        return (arr - np.mean(arr)) / np.std(arr, ddof=0)

    z1 = _zscore(rng.normal(10.0, 2.5, size=n_samples))
    z2_raw = rng.normal(-3.0, 1.5, size=n_samples)
    z2_raw[:3] = 0.0
    # Re-scale then overwrite 3 entries with exact zero and re-normalize weakly vs exact radMLBench signature:
    # radMLBench imputes exact 0.0 for missing after Z-score or keeps near-(0, 1) Z-scored stats
    z2 = _zscore(rng.normal(0.0, 1.0, size=n_samples))
    z2[:3] = 0.0
    z2[3:] = (z2[3:] - np.mean(z2[3:])) / np.std(z2[3:], ddof=0)
    # Shift slightly so z2 with zeros maintains mean ~ 0, std(ddof=0) ~ 1 while retaining >=2 exact 0.0
    z2_base = np.linspace(-1.5, 1.5, n_samples - 2)
    z2_base = (z2_base - np.mean(z2_base)) / np.std(z2_base, ddof=0)
    scale = float(np.sqrt(n_samples / (n_samples - 2)))
    z2_imputed = np.concatenate([[0.0, 0.0], z2_base * scale])

    unscaled_with_zeros = np.concatenate([[0.0, 0.0, 0.0], np.arange(1, n_samples - 2, dtype=float) * 5.0])
    constant_zero = np.zeros(n_samples, dtype=float)
    diag_col = _zscore(rng.uniform(0.0, 1.0, size=n_samples))

    df = pd.DataFrame(
        {
            "f_zscore_clean": z1,
            "f_zscore_zero_imp": z2_imputed,
            "f_raw_counts": unscaled_with_zeros,
            "f_const_zero": constant_zero,
            "diagnostics_Image-original_Mean": diag_col,
        }
    )

    diag_12 = audit_radiomics_table_diagnostics(df, y)
    assert list(diag_12["epv_by_k"].keys()) == ["2", "4", "8", "16"]
    assert diag_12["detected_diagnostics_columns"] == ["diagnostics_Image-original_Mean"]
    # 4 non-constant cols out of 5; 3 of the 4 keep_cols satisfy global Z-score signature -> 0.75
    assert diag_12["upstream_global_zscore_fraction"] == pytest.approx(0.75)
    # Only f_zscore_zero_imp (not f_raw_counts or f_const_zero) counts as Z-scored with >=2 exact zeros
    assert diag_12["upstream_exact_zero_imputed_cols"] == 1
    assert diag_12["e2_rus_inner_n_fit_floor"] == 12
    assert diag_12["e2_rus_inner_rank_deficient_k_values"] == [16]

    # With n_minority = 18 -> inner floor = 2 * (((18 * 4) // 5) * 2 // 3) = 2 * 9 = 18 >= 16 -> no rank deficiency
    y_18 = np.array([1] * 18 + [0] * (n_samples - 18), dtype=int)
    diag_18 = audit_radiomics_table_diagnostics(df, y_18)
    assert diag_18["e2_rus_inner_n_fit_floor"] == 18
    assert diag_18["e2_rus_inner_rank_deficient_k_values"] == []


def test_problem4_dataset_loader_fails_closed_on_nan_patient_id(tmp_path: Path):
    data_path = tmp_path / "hosny_like.csv"
    df = pd.DataFrame(
        {
            "ID": ["P001", "P002", np.nan, "P004", "P005", "P006"],
            "Target": [0, 1, 0, 1, 0, 1],
            "f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "f2": [1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        }
    )
    df.to_csv(data_path, index=False)

    manifest_path = tmp_path / "manifest.csv"
    manifest_df = pd.DataFrame(
        [
            {
                "dataset_id": "HosnyLike",
                "expected_file_path": data_path.name,
                "target_column": "Target",
                "patient_id_column": "ID",
                "requires_group_kfold": "FALSE",
                "phase": "sandbox",
            }
        ]
    )
    manifest_df.to_csv(manifest_path, index=False)

    loader = DatasetLoader(manifest_path=str(manifest_path), cache_dir=str(tmp_path))
    with pytest.raises(DatasetValidationError, match="valores ausentes"):
        loader.load_dataset("HosnyLike")


def test_problem4_run_benchmark_strips_diagnostics_and_computes_ir185_sensitivity(
    tmp_path: Path,
):
    from scripts import run_benchmark

    csv_dir = tmp_path / "bench_csvs"
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "bench_out"
    rng = np.random.default_rng(2026)

    specs = [
        ("DS_HIGH_1", 15, 45, 0.9, False),
        ("DS_HIGH_2", 16, 48, 1.3, False),
        ("DS_MILD_1", 25, 40, 0.7, True),
        ("DS_MILD_2", 24, 38, 1.1, False),
    ]
    for name, n_pos, n_neg, shift, with_diag in specs:
        y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
        rng.shuffle(y)
        cols = {"ID": [f"{name}_{i:03d}" for i in range(len(y))], "target": y}
        for j in range(6):
            vec = rng.normal(0.0, 1.0, size=len(y))
            if j < 2:
                vec[y == 1] += shift
            cols[f"rad_f{j:02d}"] = vec
        if with_diag:
            cols["diagnostics_Image-original_Mean"] = y.astype(float) * 100.0
        pd.DataFrame(cols).to_csv(csv_dir / f"{name}.csv", index=False, lineterminator="\n")

    # Add defective dataset with NaN ID that must be cleanly excluded pre-modeling
    y_bad = np.array([1] * 15 + [0] * 45, dtype=int)
    bad_cols = {
        "ID": [f"BAD_{i:03d}" for i in range(len(y_bad) - 1)] + [np.nan],
        "target": y_bad,
        **{f"rad_f{j:02d}": rng.normal(0.0, 1.0, size=len(y_bad)) for j in range(6)},
    }
    pd.DataFrame(bad_cols).to_csv(csv_dir / "HosnyLike.csv", index=False, lineterminator="\n")

    rc = run_benchmark.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"),
            "--project-root",
            str(REPO_ROOT),
            "--datasets-dir",
            str(csv_dir),
            "--output-dir",
            str(out_dir),
            "--selectors",
            "ANOVA",
            "--k-values",
            "2",
            "--samplers",
            "SMOTE",
            "ROS",
            "RUS",
            "--classifiers",
            "LR",
            "--outer-splits",
            "2",
            "--outer-repeats",
            "1",
            "--inner-splits",
            "2",
            "--bootstrap-draws",
            "999",
            "--min-minority-count",
            "6",
            "--min-imbalance-ratio",
            "1.5",
            "--overwrite",
        ]
    )
    assert rc == 0

    analysis = json.loads((out_dir / "benchmark_analysis.json").read_text(encoding="utf-8"))
    report_md = (out_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")

    elig = {row["dataset_id"]: row for row in analysis["eligibility_log"]}
    assert elig["HosnyLike"]["eligible"] is False
    assert elig["HosnyLike"]["exclusion_reason"] == "MISSING_IDS_IN_ID"
    assert elig["DS_MILD_1"]["eligible"] is True
    assert elig["DS_MILD_1"]["excluded_diagnostics_columns"] == ["diagnostics_Image-original_Mean"]
    assert elig["DS_MILD_1"]["n_features"] == 6

    ds_diag = analysis["dataset_diagnostics_summary"]
    assert "n_upstream_global_zscore_ge_99" in ds_diag
    assert "n_e2_rus_rank_deficient_any_k" in ds_diag
    mild1_diag = next(r for r in ds_diag["per_dataset"] if r["dataset_id"] == "DS_MILD_1")
    assert mild1_diag["detected_diagnostics_columns"] == []

    ir_sens = analysis["ir_sensitivity_stratum"]
    assert ir_sens["threshold"] == pytest.approx(1.85)
    assert ir_sens["status"] == "EVALUATED"
    assert ir_sens["n_datasets"] == 2
    assert set(ir_sens["dataset_ids"]) == {"DS_HIGH_1", "DS_HIGH_2"}
    assert ir_sens["mild_imbalance_n_datasets"] == 2
    assert set(ir_sens["mild_imbalance_dataset_ids"]) == {"DS_MILD_1", "DS_MILD_2"}
    assert ir_sens["spearman_ir_vs_delta_auprc"] is not None
    assert "## 10. Pre-Specified Imbalance Sensitivity Stratum" in report_md


def test_problem4_freeze_radmlbench_manifest_end_to_end_synthetic(tmp_path: Path):
    from scripts import freeze_radmlbench_manifest
    from scripts.run_confirmatory_experiment import build_task_grid, run_preflight_gates

    src_dir = tmp_path / "src_radml"
    manifest_dir = tmp_path / "manifests"
    cache_dir = tmp_path / "cache"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)

    def _write_ds(name: str, n_pos: int, n_neg: int, *, nan_last_id: bool = False, with_diag: bool = False):
        n_tot = n_pos + n_neg
        ids = [f"{name}_{i:03d}" for i in range(n_tot)]
        if nan_last_id:
            ids[-1] = np.nan
        y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
        data: dict[str, object] = {"ID": ids, "Target": y}
        for j in range(6):
            data[f"rad_{j:02d}"] = rng.normal(0.0, 1.0, size=n_tot)
        if with_diag:
            data["diagnostics_Image_Mean"] = rng.normal(0.0, 1.0, size=n_tot)
            data["diagnostics_Mask_Num"] = rng.normal(0.0, 1.0, size=n_tot)
        pd.DataFrame(data).to_csv(src_dir / f"{name}.csv.gz", index=False, lineterminator="\n")

    _write_ds("FuscoLike", 20, 32)  # IR = 1.60
    _write_ds("DengLike", 18, 32, with_diag=True)  # IR = 1.78
    _write_ds("Hosny2018B", 15, 37, nan_last_id=True)  # IR = 2.47, excluded for NaN ID
    _write_ds("Hosny2018C", 15, 40)  # IR = 2.67
    _write_ds("BalancedDrop", 25, 25)  # IR = 1.00, dropped pre-manifest (< 1.01)

    summary = freeze_radmlbench_manifest.freeze_manifest(
        config_path=REPO_ROOT / "configs" / "confirmatory_experiment.yaml",
        project_root=REPO_ROOT,
        manifest_dir=manifest_dir,
        cache_dir=cache_dir,
        source="local-dir",
        local_radmlbench_dir=src_dir,
    )
    assert summary["eligible_confirmatory_count"] == 3
    assert summary["excluded_primary_count"] == 1
    assert summary["pre_manifest_excluded_count"] == 1
    assert summary["gates"]["validate_manifest_is_valid"] is True
    assert summary["gates"]["preflight_ok"] is True
    assert summary["gates"]["total_tasks_144_grid"] == 3 * 144

    deng_schema = pd.read_csv(manifest_dir / "schemas" / "DengLike_features.csv")
    assert len(deng_schema) == 6
    assert not any(c.startswith("diagnostics_") for c in deng_schema["feature_name"])

    preflight = run_preflight_gates(
        config_path=REPO_ROOT / "configs" / "confirmatory_experiment.yaml",
        manifest_path=manifest_dir / "dataset_sampling_manifest.csv",
        cache_dir=cache_dir,
        frozen_candidates_path=manifest_dir / "frozen_candidates.json",
        project_root=REPO_ROOT,
        strict_release=False,
    )
    assert len(build_task_grid(preflight["config"], preflight["frozen_candidates"])) == 3 * 144

    loader = DatasetLoader(str(manifest_dir / "dataset_sampling_manifest.csv"), str(cache_dir))
    for ds_id in ("FuscoLike", "DengLike", "Hosny2018C"):
        X_loaded, _, _ = loader.load_dataset(ds_id)
        assert X_loaded.shape[1] == 6
    with pytest.raises(DatasetValidationError):
        loader.load_dataset("Hosny2018B")


def test_problem4_frozen_real_radmlbench_manifest_valid_when_cached():
    from scripts.run_confirmatory_experiment import build_task_grid, run_preflight_gates

    manifest_csv = REPO_ROOT / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    frozen_json = REPO_ROOT / "docs" / "manifests" / "frozen_candidates.json"
    cache_dir = REPO_ROOT / "data" / "radMLBench_cache"
    if not manifest_csv.is_file() or not frozen_json.is_file() or not cache_dir.is_dir():
        pytest.skip("Frozen real radMLBench manifest/cache not present in this checkout.")

    report = validate_manifest(
        str(manifest_csv),
        str(cache_dir),
        mode="confirmatory",
        min_minority_count=12,
        min_imbalance_ratio=1.15,
        min_datasets=2,
    )
    assert report.is_valid is True
    assert report.eligible_confirmatory_count == 37
    assert report.excluded_primary_count == 1

    preflight = run_preflight_gates(
        config_path=REPO_ROOT / "configs" / "confirmatory_experiment.yaml",
        manifest_path=manifest_csv,
        cache_dir=cache_dir,
        frozen_candidates_path=frozen_json,
        project_root=REPO_ROOT,
        strict_release=False,
    )
    assert len(preflight["frozen_candidates"]["dataset_ids"]) == 37
    assert len(build_task_grid(preflight["config"], preflight["frozen_candidates"])) == 5328
