"""Comprehensive regression tests for all radiomics ML audit & empirical Cycle 1-2 fixes."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    audit_effective_k_asymmetry,
    run_dataset_level_tost,
)
from radiomics_resampling.calibration import PostScoreCalibrator, apply_prior_shift_calibration
from radiomics_resampling.configuration import load_experiment_config, validate_experiment_config
from radiomics_resampling.evaluation import (
    audit_radiomics_table_diagnostics,
    compute_oof_bootstrap_cis,
    compute_paired_oof_bootstrap_delta,
    evaluate_calibration_cost_summary,
    expected_random_average_precision,
    run_label_permutation_audit,
)
from radiomics_resampling.loaders import DatasetLoader, is_identifier_column
from radiomics_resampling.models import ClassifierFactory
from radiomics_resampling.preprocessing import FeatureSelector, RadiomicsPreprocessor
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from radiomics_resampling.utils import IsotonicForbiddenError
from radiomics_resampling.validation import (
    recommended_min_imbalance_ratio,
    recommended_min_minority_count,
    validate_manifest,
)
from radiomics_resampling.validation.ingestion import register_dataset
from radiomics_resampling.validation.manifest import PROVENANCE_FIELDS, REQUIRED_COLUMN_ORDER
from scripts import run_pilot_engineering

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_glcm_table(seed: int = 101, n: int = 44) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.array([1] * 14 + [0] * (n - 14), dtype=int)
    rng.shuffle(y)
    return pd.DataFrame(
        {
            "ID": [f"PAT_{i:03d}" for i in range(n)],
            "patient_id": [f"SUBJ_{i:03d}" for i in range(n)],
            "nodule_id": np.arange(100, 100 + n),
            "study_id": np.arange(500, 500 + n),
            "original_glcm_Id": 0.4 + 0.25 * y + rng.normal(0.0, 0.05, size=n),
            "wavelet-HHH_glcm_Id": 0.2 - 0.15 * y + rng.normal(0.0, 0.04, size=n),
            "log-sigma-1-0-mm-3D_glcm_Idm": rng.normal(size=n),
            "rad_shape_Volume": 100.0 + 40.0 * y + rng.normal(0.0, 10.0, size=n),
            "Target": y,
        }
    )


def _write_minimal_linkage(path: Path) -> str:
    path.write_text(
        json.dumps(
            {
                "algorithm_version": "subject_linkage_v1",
                "status": "NO_OVERLAP",
                "pairs": [],
            }
        ),
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_glcm_id_preserved_and_identifiers_blocked_across_loaders_and_pilot(tmp_path: Path):
    for feat in (
        "original_glcm_Id",
        "wavelet-HHH_glcm_Id",
        "log-sigma-1-0-mm-3D_glcm_Idm",
        "original_firstorder_Mean",
    ):
        assert is_identifier_column(feat) is False
    for id_col in ("ID", "id", "patient_id", "nodule_id", "study_id", "case_id", "subject_id"):
        assert is_identifier_column(id_col) is True

    df = _build_glcm_table()
    # 1. Schema-free DatasetLoader (pilot mode without feature_schema_path)
    cache_free = tmp_path / "cache_free"
    cache_free.mkdir()
    csv_free = cache_free / "ds_free.csv"
    df.to_csv(csv_free, index=False)
    manifest_free = tmp_path / "manifest_free.csv"
    pd.DataFrame(
        [
            {
                "dataset_id": "ds_free",
                "patient_id_column": "patient_id",
                "target_column": "Target",
                "requires_group_kfold": "FALSE",
                "expected_file_path": "ds_free.csv",
                "sha256_checksum": hashlib.sha256(csv_free.read_bytes()).hexdigest(),
                "phase": "pilot",
            }
        ]
    ).to_csv(manifest_free, index=False)
    X_free, y_free, grp_free = DatasetLoader(
        manifest_path=str(manifest_free), cache_dir=str(cache_free)
    ).load_dataset("ds_free")
    assert grp_free is None
    assert len(y_free) == len(df)
    assert list(X_free.columns) == [
        "original_glcm_Id",
        "wavelet-HHH_glcm_Id",
        "log-sigma-1-0-mm-3D_glcm_Idm",
        "rad_shape_Volume",
    ]

    # 2. Onboarding (register_dataset) + schema-enforced DatasetLoader
    reg_dir = tmp_path / "reg"
    reg_dir.mkdir()
    raw_artifact = tmp_path / "raw_ds_schema.csv"
    df.to_csv(raw_artifact, index=False)
    raw_schema = tmp_path / "raw_schema.csv"
    pd.DataFrame(
        {
            "feature_name": [
                "original_glcm_Id",
                "wavelet-HHH_glcm_Id",
                "log-sigma-1-0-mm-3D_glcm_Idm",
                "rad_shape_Volume",
            ]
        }
    ).to_csv(raw_schema, index=False)
    reg_manifest = reg_dir / "manifest.csv"
    row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "PENDING")
    row.update(
        {
            "dataset_id": "ds_schema",
            "cohort_family": "SYN_GLCM",
            "target_column": "Target",
            "patient_id_column": "patient_id",
            "requires_group_kfold": "FALSE",
            "phase": "confirmatory",
            "status": "READY",
            "overlap_status": "NOT_APPLICABLE",
            "expected_file_path": "ds_schema.csv",
            "n_samples": str(len(df)),
            "n_subjects": str(len(df)),
            "n_features": "4",
            "n_positives": str(int((df["Target"] == 1).sum())),
        }
    )
    with reg_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerow(row)
    reg_cache = tmp_path / "reg_cache"
    provenance = {field: f"src_{field}" for field in PROVENANCE_FIELDS}
    if "target_column" in provenance:
        provenance["target_column"] = "Target"
    if "patient_id_column" in provenance:
        provenance["patient_id_column"] = "patient_id"
    if "requires_group_kfold" in provenance:
        provenance["requires_group_kfold"] = "FALSE"
    register_dataset(
        manifest_path=reg_manifest,
        cache_dir=reg_cache,
        dataset_id="ds_schema",
        artifact_path=raw_artifact,
        feature_schema_path=raw_schema,
        provenance=provenance,
    )
    X_sch, y_sch, _ = DatasetLoader(
        manifest_path=str(reg_manifest), cache_dir=str(reg_cache)
    ).load_dataset("ds_schema")
    assert list(X_sch.columns) == [
        "original_glcm_Id",
        "wavelet-HHH_glcm_Id",
        "log-sigma-1-0-mm-3D_glcm_Idm",
        "rad_shape_Volume",
    ]
    assert np.array_equal(y_sch, df["Target"].to_numpy(dtype=int))

    # 3. Pilot engineering runner table audit preserves *_glcm_Id while excluding IDs
    pilot_csv = tmp_path / "pilot_glcm.csv"
    df.to_csv(pilot_csv, index=False)
    pilot_out = tmp_path / "pilot_out"
    rc = run_pilot_engineering.main(
        [
            "--dataset",
            "Zhang2023",
            "--input-csv",
            str(pilot_csv),
            "--output-dir",
            str(pilot_out),
            "--selectors",
            "ANOVA",
            "--k-values",
            "3",
            "--samplers",
            "RUS",
            "--classifiers",
            "LR",
            "--outer-splits",
            "2",
            "--outer-repeats",
            "1",
            "--inner-splits",
            "2",
            "--compact-grid",
        ]
    )
    assert rc == 0
    rep = json.loads((pilot_out / "engineering_report.json").read_text(encoding="utf-8"))
    assert rep["table_audit"]["n_features"] == 4
    assert set(rep["table_audit"]["excluded_id_columns"]) == {
        "ID",
        "patient_id",
        "nodule_id",
        "study_id",
    }


def test_d2_grouped_cv_non_degenerate_on_distinct_and_heterogeneous_sizes():
    # (a) Strictly distinct cluster sizes 1..15 per class (previously collapsed to 1 partition!)
    g_a, y_a = [], []
    for cls in (0, 1):
        for s in range(1, 16):
            gid = f"C{cls}_S{s:02d}"
            g_a.extend([gid] * s)
            y_a.extend([cls] * s)
    # (b) Heterogeneous cluster sizes 1..6 across 36 patients
    g_b, y_b = [], []
    for p in range(36):
        s = (p % 6) + 1
        cls = 1 if p < 12 else 0
        g_b.extend([f"HB_{p:02d}"] * s)
        y_b.extend([cls] * s)
    # (c) Mixed labels within patients
    g_c, y_c = [], []
    for p in range(25):
        s = 2 + (p % 4)
        for j in range(s):
            g_c.append(f"MX_{p:02d}")
            y_c.append(1 if (p + j) % 4 == 0 else 0)

    for tag, (y_list, g_list) in (
        ("distinct_1_to_15", (y_a, g_a)),
        ("hetero_1_to_6", (y_b, g_b)),
        ("mixed_labels", (y_c, g_c)),
    ):
        y_arr = np.asarray(y_list, dtype=int)
        g_arr = np.asarray(g_list, dtype=str)
        X_df = pd.DataFrame(np.zeros((len(y_arr), 2)), columns=["f1", "f2"])
        splits_by_rep: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        for rep, _f, tr_idx, te_idx in DatasetLoader.get_outer_cv_splits(
            X_df,
            y_arr,
            groups=g_arr,
            n_splits=5,
            n_repeats=5,
            random_state=42,
            dataset_id=tag,
        ):
            assert set(g_arr[tr_idx]).isdisjoint(g_arr[te_idx])
            assert len(np.unique(y_arr[tr_idx])) == 2
            assert len(np.unique(y_arr[te_idx])) == 2
            splits_by_rep.setdefault(int(rep), []).append((tr_idx, te_idx))

        part_sets = {
            frozenset(frozenset(te.tolist()) for _, te in splits_by_rep[r])
            for r in range(5)
        }
        assert len(part_sets) == 5, f"{tag} collapsed repeats!"

        # Check build_inner_splits across repeats also varies cleanly and never leaks
        inner_sets = set()
        for r in range(5):
            tr0, _ = splits_by_rep[r][0]
            inner = build_inner_splits(
                y_arr[tr0],
                g_arr[tr0],
                n_splits=3,
                random_state=42,
                dataset_id=tag,
                repeat=r,
                outer_fold=0,
            )
            for itr, iva in inner:
                assert set(g_arr[tr0][itr]).isdisjoint(g_arr[tr0][iva])
                assert len(np.unique(y_arr[tr0][itr])) == 2
                assert len(np.unique(y_arr[tr0][iva])) == 2
            inner_sets.add(frozenset(frozenset(iva.tolist()) for _, iva in inner))
        assert len(inner_sets) >= 2


def test_mi_quantile_discrete_prevents_ros_noise_explosion_and_preserves_invariance():
    rng = np.random.default_rng(314)
    n, p = 120, 80
    y = np.array([1] * 24 + [0] * 96, dtype=int)
    rng.shuffle(y)
    X = rng.normal(size=(n, p))
    X[y == 1, :3] += 1.5
    X[y == 1, 3] = X[y == 1, 3] ** 2 + 1.0  # non-linear shift in variance/mean

    X_p = RadiomicsPreprocessor().fit_transform(X, y)
    X_ros, y_ros, _ = ResamplingEngine("ROS", allow_explicit_ros=True, random_state=42).fit_resample(
        X_p, y
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sel = FeatureSelector("MI", k=8, random_state=42).fit(X_ros, y_ros)
    assert caught == []
    assert sel.mi_strategy_used_ == "quantile_discrete"
    assert sel.duplicate_row_fraction_ is not None and sel.duplicate_row_fraction_ > 0.35
    noise_median = float(np.median(sel.selector_.scores_[5:]))
    assert noise_median < 0.08
    # Signal features should dominate selection
    assert len(set(sel.get_selected_indices()) & {0, 1, 2, 3}) >= 3

    # Permutation invariance on ROS data (zero warnings)
    perm = rng.permutation(p)
    sel_perm = FeatureSelector("MI", k=8, random_state=42).fit(X_ros[:, perm], y_ros)
    assert sorted(perm[sel_perm.get_selected_indices()].tolist()) == sel.get_selected_indices()

    # Explicit knn override remains available
    sel_knn = FeatureSelector("MI", k=8, random_state=42, mi_strategy="knn").fit(X_p, y)
    assert sel_knn.mi_strategy_used_ == "knn"


def test_lasso_convergence_and_effective_k_asymmetry_audit():
    rng = np.random.default_rng(77)
    y = np.array([1] * 25 + [0] * 75, dtype=int)
    rng.shuffle(y)
    X = rng.normal(size=(100, 40))
    X[y == 1, :4] += 1.4
    sel = FeatureSelector("LASSO", k=8, random_state=42).fit(X, y)
    assert sel.lasso_converged_ is True
    assert isinstance(sel.lasso_max_n_iter_, int) and sel.lasso_max_n_iter_ >= 1

    traces = pd.DataFrame(
        [
            {
                "selector": "LASSO",
                "sampler": "SMOTE",
                "k": 16,
                "effective_k_e1": 6,
                "effective_k_e2": 14,
                "lasso_converged_e1": True,
                "lasso_converged_e2": False,
                "bundle_status": "SUCCESS",
            },
            {
                "selector": "LASSO",
                "sampler": "SMOTE",
                "k": 16,
                "effective_k_e1": 8,
                "effective_k_e2": 16,
                "lasso_converged_e1": True,
                "lasso_converged_e2": True,
                "bundle_status": "SUCCESS",
            },
        ]
    )
    audit = audit_effective_k_asymmetry(traces)
    assert audit["status"] == "EVALUATED"
    assert audit["n_folds"] == 2
    assert audit["max_abs_mean_delta_effective_k"] == pytest.approx(8.0)
    assert audit["by_cell"][0]["mean_delta_effective_k"] == pytest.approx(8.0)
    assert audit["by_cell"][0]["lasso_non_convergence_count_e2"] == 1


def test_manifest_eligibility_minority_count_and_imbalance_ratio_gates(tmp_path: Path):
    assert recommended_min_minority_count() == 12
    assert recommended_min_imbalance_ratio() == 1.15

    data = tmp_path / "dummy.csv"
    data.write_text("x\n1\n", encoding="utf-8")
    schema = tmp_path / "features.csv"
    schema.write_text("feature_name\nx\n", encoding="utf-8")
    link = tmp_path / "link.json"
    data_sha = hashlib.sha256(data.read_bytes()).hexdigest()
    sch_sha = hashlib.sha256(schema.read_bytes()).hexdigest()
    link_sha = _write_minimal_linkage(link)

    rows = []
    # D000: IR = 20 / 15 = 1.33 < 1.50 (balanced -> ADASYN structural zero trap)
    # D001: n_min = 10 < 12, IR = 40 / 10 = 4.0
    # D002..D004: compliant (n_min = 15, n_maj = 35 -> IR = 2.33 >= 1.50)
    specs = [(15, 35), (10, 50), (15, 50), (20, 60), (18, 55)]
    for i, (n_pos, n_tot) in enumerate(specs):
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN")
        row.update(
            {
                "dataset_id": f"D{i:03d}",
                "cohort_family": f"CF{i:03d}",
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
                "expected_file_path": data.name,
                "sha256_checksum": data_sha,
                "feature_schema_path": schema.name,
                "feature_schema_sha256": sch_sha,
                "linkage_artifact_path": link.name,
                "linkage_artifact_sha256": link_sha,
            }
        )
        rows.append(row)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerows(rows)

    rep_default = validate_manifest(str(manifest_path), str(tmp_path))
    assert rep_default.min_minority_count_enforced is None
    assert rep_default.min_imbalance_ratio_enforced is None
    assert rep_default.insufficient_imbalance_ratio == []

    rep_ir = validate_manifest(
        str(manifest_path),
        str(tmp_path),
        min_minority_count=12,
        min_imbalance_ratio=1.50,
    )
    assert rep_ir.is_valid is False
    assert rep_ir.insufficient_minority_count == ["D001"]
    assert rep_ir.insufficient_imbalance_ratio == ["D000"]
    assert rep_ir.min_minority_count_enforced == 12
    assert rep_ir.min_imbalance_ratio_enforced == pytest.approx(1.50)

    with pytest.raises(ValueError, match="min_imbalance_ratio"):
        validate_manifest(str(manifest_path), str(tmp_path), min_imbalance_ratio=1.0)

    cfg = load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"))
    assert cfg["eligibility"]["min_minority_count"] == 12
    assert cfg["eligibility"]["min_imbalance_ratio"] == pytest.approx(1.15)
    assert cfg["validation"]["outer_repeats"] == 15
    assert validate_experiment_config(cfg) == []

    for bad_ir in (0.9, 1.0, True, "1.85", float("nan")):
        cfg_bad = json.loads(json.dumps(cfg))
        cfg_bad["eligibility"]["min_imbalance_ratio"] = bad_ir
        issues = validate_experiment_config(cfg_bad)
        assert any("min_imbalance_ratio" in msg for msg in issues)


def test_adasyn_structural_zero_resampling_flag():
    rng = np.random.default_rng(19)
    # 1:1 balanced data -> ADASYN generates 0 synthetic samples -> structural_zero_resampling=True
    X_bal = rng.normal(size=(40, 8))
    y_bal = np.array([1] * 20 + [0] * 20, dtype=int)
    _, y_res_bal, met_bal = ResamplingEngine("ADASYN", k_neighbors_default=5, random_state=42).fit_resample(
        X_bal, y_bal
    )
    assert met_bal["n_synthetic_samples"] == 0
    assert len(y_res_bal) == len(y_bal)
    assert met_bal["structural_zero_resampling"] is True

    # Well-separated imbalanced data -> ADASYN generates synthetic minority samples
    y_imb = np.array([1] * 15 + [0] * 60, dtype=int)
    X_imb = rng.normal(size=(75, 8))
    X_imb[y_imb == 1, :3] += 1.2
    _, _, met_imb = ResamplingEngine("ADASYN", k_neighbors_default=5, random_state=42).fit_resample(
        X_imb, y_imb
    )
    assert met_imb["n_synthetic_samples"] > 0
    assert met_imb["structural_zero_resampling"] is False


def test_run_label_permutation_audit_null_and_signal():
    rng = np.random.default_rng(55)
    y_null = np.array([1] * 15 + [0] * 45, dtype=int)
    rng.shuffle(y_null)
    X_null = pd.DataFrame(rng.normal(size=(60, 20)), columns=[f"f{i}" for i in range(20)])
    rep_null = run_label_permutation_audit(
        X_null,
        y_null,
        routes=("E1", "E2"),
        selector="ANOVA",
        k=5,
        sampler="RUS",
        classifier="LR",
        outer_splits=3,
        inner_splits=2,
        n_permutations=5,
        seed=42,
    )
    assert rep_null["permutation_scope"] == "SAMPLE"
    assert rep_null["leakage_warning"] is False
    assert 0.25 <= rep_null["null_rocauc_mean"] <= 0.70

    # Grouped pure-cluster permutation
    rng_grp = np.random.default_rng(707)
    clusters = [3, 3, 2, 2, 2, 2] + [1] * 30
    g_ids = np.concatenate([[f"G_{i:02d}"] * s for i, s in enumerate(clusters)])
    y_grp = np.concatenate([[1 if i % 4 == 0 else 0] * s for i, s in enumerate(clusters)])
    X_grp = pd.DataFrame(rng_grp.normal(size=(len(y_grp), 15)), columns=[f"f{i}" for i in range(15)])
    rep_grp = run_label_permutation_audit(
        X_grp,
        y_grp,
        groups=g_ids,
        routes=("E1",),
        selector="ANOVA",
        k=4,
        sampler="RUS",
        classifier="LR",
        outer_splits=3,
        inner_splits=2,
        n_permutations=12,
        seed=42,
    )
    assert rep_grp["permutation_scope"] == "PATIENT_GROUP"
    assert rep_grp["leakage_warning"] is False

    # Strong signal detection
    X_sig = X_null.copy()
    X_sig.iloc[y_null == 1, 0] += 2.2
    X_sig.iloc[y_null == 1, 1] -= 2.0
    rep_sig = run_label_permutation_audit(
        X_sig,
        y_null,
        routes=("R0_NONE",),
        selector="ANOVA",
        k=5,
        sampler="NONE",
        classifier="LR",
        outer_splits=3,
        inner_splits=2,
        n_permutations=5,
        seed=42,
    )
    assert rep_sig["observed_auprc"] > rep_sig["null_auprc_mean"]
    assert rep_sig["p_value_auprc"] <= 0.20


def test_calibration_prior_shift_isotonic_warning_and_cost_summary():
    # Exact closed-form odds identity: p=0.5 under pi_train=0.5 -> p_cal == pi_real
    adj = apply_prior_shift_calibration(np.array([0.5, 0.8, 0.2]), pi_train=0.5, pi_real=0.2)
    assert adj[0] == pytest.approx(0.2, abs=1e-6)
    assert adj[1] > adj[0] > adj[2]

    with pytest.raises(ValueError, match="pi_train"):
        apply_prior_shift_calibration(np.array([0.5]), pi_train=1.0, pi_real=0.2)

    # PostScoreCalibrator("PRIOR_SHIFT")
    rng = np.random.default_rng(123)
    n = 150
    y = np.array([1] * 30 + [0] * 120, dtype=int)
    rng.shuffle(y)
    # Simulate inflated probabilities emitted by a classifier trained on 1:1 balanced data
    X = rng.normal(size=(n, 5))
    X[y == 1, :2] += 1.4
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))

    probs_r0 = np.empty(n, dtype=float)
    probs_rus = np.empty(n, dtype=float)
    folds_vec = np.empty(n, dtype=int)
    for f_id, (tr_idx, te_idx) in enumerate(splits):
        folds_vec[te_idx] = f_id
        clf0 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X[tr_idx], y[tr_idx])
        probs_r0[te_idx] = clf0.predict_proba(X[te_idx])[:, 1]
        X_r, y_r, _ = ResamplingEngine("RUS", random_state=42 + f_id).fit_resample(X[tr_idx], y[tr_idx])
        clf_rus = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_r, y_r)
        probs_rus[te_idx] = clf_rus.predict_proba(X[te_idx])[:, 1]

    cal_ps = PostScoreCalibrator(
        "PRIOR_SHIFT", cv_splits=3, input_is_probability=True, source_prevalence=0.5
    ).fit_scores(probs_rus, y, splits)
    assert cal_ps.selected_method_ == "PRIOR_SHIFT"
    p_adj = cal_ps.predict(probs_rus)
    assert abs(float(np.mean(p_adj)) - float(np.mean(y))) < abs(float(np.mean(probs_rus)) - float(np.mean(y)))

    # Small-sample isotonic warning flag (< 100 minority in calibration fit folds) vs >= 100
    s_small = np.where(y == 1, rng.normal(1.2, 1.0, n), rng.normal(0.0, 1.0, n))
    with pytest.raises(IsotonicForbiddenError):
        PostScoreCalibrator("ISOTONIC", cv_splits=3, isotonic_min_fit_positives=30).fit_scores(
            s_small, y, splits
        )
    cal_iso_warn = PostScoreCalibrator("ISOTONIC", cv_splits=3, isotonic_min_fit_positives=10).fit_scores(
        s_small, y, splits
    )
    assert cal_iso_warn.isotonic_small_sample_warning_ is True

    y_large = np.array([1] * 180 + [0] * 360, dtype=int)
    s_large = np.where(y_large == 1, rng.normal(1.2, 1.0, 540), rng.normal(0.0, 1.0, 540))
    splits_large = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(s_large, y_large))
    cal_iso_ok = PostScoreCalibrator("ISOTONIC", cv_splits=3, isotonic_min_fit_positives=30).fit_scores(
        s_large, y_large, splits_large
    )
    assert cal_iso_ok.isotonic_small_sample_warning_ is False

    # Calibration cost summary across routes
    cost = evaluate_calibration_cost_summary(
        y,
        {"R0_NONE": probs_r0, "E1_RUS": probs_rus},
        folds=folds_vec,
        pi_train_by_route={"E1_RUS": 0.5},
        baseline_route="R0_NONE",
    )
    assert cost["baseline_route"] == "R0_NONE"
    rus_summary = cost["routes"]["E1_RUS"]
    assert rus_summary["prior_shift"] is not None
    assert rus_summary["recalibration_gain_bss_platt"] > 0.0
    assert rus_summary["recalibration_gain_bss_prior_shift"] > 0.0
    assert abs(rus_summary["prior_shift"]["citl"]) < abs(rus_summary["raw"]["citl"])
    assert abs(rus_summary["platt"]["citl"]) < abs(rus_summary["raw"]["citl"])

    # Grouped fallback when folds=None and groups are supplied
    pair_groups = np.array([f"PAT_{i // 2:03d}" for i in range(n)], dtype=str)
    cost_grp = evaluate_calibration_cost_summary(
        y,
        {"R0_NONE": probs_r0, "E1_RUS": probs_rus},
        folds=None,
        groups=pair_groups,
        pi_train_by_route={"E1_RUS": 0.5},
        baseline_route="R0_NONE",
    )
    assert cost_grp["routes"]["E1_RUS"]["recalibration_gain_bss_platt"] > 0.0
    assert cost_grp["routes"]["E1_RUS"]["recalibration_gain_bss_prior_shift"] > 0.0


def test_tost_cohort_family_uniqueness_and_random_ap_and_riley_and_dummy():
    # 1. TOST rejects duplicate cohort_family across distinct dataset_ids
    effects = pd.DataFrame(
        [
            {
                "dataset_id": f"D{i:03d}",
                "phase": "confirmatory",
                "cohort_family": "DUP_FAM" if i < 2 else f"FAM_{i:03d}",
                "Delta_AUPRC": 0.001,
                "status": "SUCCESS",
            }
            for i in range(40)
        ]
    )
    with pytest.raises(ConfirmatoryInferenceError, match="cohort_family"):
        run_dataset_level_tost(effects, margin=0.02, alpha=0.05)

    # 2. Exact finite expected AP matches exhaustive brute-force permutations
    for m_pos, n_tot in ((1, 5), (2, 6), (3, 7)):
        # Exhaustive average over all rank subsets of m_pos positives in 1..n_tot
        ranks_list = list(itertools.combinations(range(1, n_tot + 1), m_pos))
        aps = []
        for pos_ranks in ranks_list:
            ap = sum(float(j + 1) / float(r) for j, r in enumerate(pos_ranks)) / float(m_pos)
            aps.append(ap)
        brute_force = float(np.mean(aps))
        assert expected_random_average_precision(m_pos, n_tot) == pytest.approx(
            brute_force, abs=1e-12
        )

    # 3. 3-criterion Riley min sample size inside table diagnostics
    rng = np.random.default_rng(7)
    y_diag = np.array([1] * 25 + [0] * 75, dtype=int)
    X_diag = pd.DataFrame(rng.normal(size=(100, 12)), columns=[f"f{i}" for i in range(12)])
    diag = audit_radiomics_table_diagnostics(X_diag, y_diag, k_values=(8, 16))
    assert "riley_min_n_by_k" in diag
    n_k8 = diag["riley_min_n_by_k"]["8"]
    n_k16 = diag["riley_min_n_by_k"]["16"]
    assert isinstance(n_k8, int) and isinstance(n_k16, int)
    # Criterion 3 lower bound ((1.96/0.05)^2 * 0.25 * 0.75 = 288.12 -> 289) must apply even for k=8
    assert n_k8 >= 289
    assert n_k16 >= n_k8

    # 4. DummyClassifier support
    clf = ClassifierFactory.get_classifier("DUMMY", random_state=42)
    assert isinstance(clf, DummyClassifier)
    clf.fit(X_diag.iloc[:, :3], y_diag)
    probs = clf.predict_proba(X_diag.iloc[:5, :3])[:, 1]
    assert np.allclose(probs, 0.25)


def test_bootstrap_drop_rate_two_sided_pval_and_outer_train_metrics():
    rng = np.random.default_rng(91)
    n = 90
    y = np.array([1] * 20 + [0] * 70, dtype=int)
    rng.shuffle(y)
    folds = np.repeat(np.arange(3), 30)
    raw_a = np.where(y == 1, rng.normal(0.5, 1.0, n), rng.normal(0.0, 1.0, n))
    raw_b = np.where(y == 1, rng.normal(1.2, 1.0, n), rng.normal(0.0, 1.0, n))

    ci_rep = compute_oof_bootstrap_cis(
        y, raw_a, outer_folds=folds, n_bootstrap=100, seed=42
    )
    assert 0.0 <= ci_rep["dropped_fold_draw_rate"] <= 1.0
    assert isinstance(ci_rep["high_drop_rate_warning"], bool)

    pair_rep = compute_paired_oof_bootstrap_delta(
        y, raw_a, raw_b, outer_folds=folds, n_bootstrap=100, seed=42
    )
    assert 0.0 <= pair_rep["dropped_fold_draw_rate"] <= 1.0
    assert isinstance(pair_rep["high_drop_rate_warning"], bool)
    # Two-sided p-value should be bounded cleanly in (0, 1] and use delta_auprc_precal key
    assert 0.0 < pair_rep["deltas"]["delta_auprc_precal"]["p_value"] <= 1.0

    # outer_train_auprc_ & cache_inner_fold_prep bit-exact parity
    X_df = pd.DataFrame(rng.normal(size=(80, 12)), columns=[f"rad_{i}" for i in range(12)])
    y_est = np.array([1] * 20 + [0] * 60, dtype=int)
    rng.shuffle(y_est)
    X_df.iloc[y_est == 1, :3] += 1.2
    s_ids = np.array([f"S_{i:03d}" for i in range(80)])
    inner = build_inner_splits(y_est, None, n_splits=3, random_state=42, dataset_id="parity")

    est_cached = RouteAwareNestedEstimator(
        route="E1",
        selector="ANOVA",
        k=5,
        sampler="RUS",
        classifier="LR",
        random_state=42,
        param_grid={"C": [0.1, 1.0]},
        cache_inner_fold_prep=True,
    ).fit(X_df, y_est, None, inner, s_ids)

    est_nocache = RouteAwareNestedEstimator(
        route="E1",
        selector="ANOVA",
        k=5,
        sampler="RUS",
        classifier="LR",
        random_state=42,
        param_grid={"C": [0.1, 1.0]},
        cache_inner_fold_prep=False,
    ).fit(X_df, y_est, None, inner, s_ids)

    assert math.isfinite(est_cached.outer_train_auprc_) and 0.0 <= est_cached.outer_train_auprc_ <= 1.0
    assert math.isfinite(est_cached.outer_train_roc_auc_) and 0.0 <= est_cached.outer_train_roc_auc_ <= 1.0
    assert est_cached.outer_train_auprc_ == pytest.approx(est_nocache.outer_train_auprc_, abs=1e-12)
    assert est_cached.outer_train_roc_auc_ == pytest.approx(est_nocache.outer_train_roc_auc_, abs=1e-12)
    assert np.allclose(est_cached.predict_scores(X_df), est_nocache.predict_scores(X_df), atol=1e-12)
