"""Unit tests for v5.2 heterogeneity decomposition, fail-closed confirmatory analyzer, and Slurm release packager."""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.analysis import (
    compute_between_dataset_heterogeneity,
    h1_provenance,
)
from radiomics_resampling.configuration import canonical_config_sha256, resolve_audit_key
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation import capture_reproducibility_metadata
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER
from scripts import (
    analyze_confirmatory_results,
    package_slurm_release,
    run_confirmatory_experiment,
)


CONFIG_PATH = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"
CONTRACT_PATH = REPO_ROOT / "configs" / "scientific_contract.yaml"


def test_between_dataset_heterogeneity_decomposition_and_zero_floor():
    # 1. Exact decomposition for N=4 datasets x R=3 repeats
    rows = []
    data = {
        "D1": [-0.02, -0.01, 0.00],  # mean = -0.01
        "D2": [0.00, 0.01, 0.02],    # mean =  0.01
        "D3": [0.02, 0.03, 0.04],    # mean =  0.03
        "D4": [0.04, 0.05, 0.06],    # mean =  0.05
    }
    for ds_id, vals in data.items():
        for r_idx, v in enumerate(vals):
            rows.append({"dataset_id": ds_id, "repeat": r_idx, "Delta_AUPRC": v})
    res = compute_between_dataset_heterogeneity(pd.DataFrame(rows), alpha=0.05)
    json.dumps(res, allow_nan=False)

    assert res["status"] == "EVALUATED"
    assert res["n_datasets"] == 4
    assert res["n_repeats_mean"] == pytest.approx(3.0)
    assert res["is_balanced_repeats"] is True
    assert res["grand_mean"] == pytest.approx(0.02)

    ds_means = np.array([-0.01, 0.01, 0.03, 0.05])
    exp_sb2 = float(np.var(ds_means, ddof=1))
    # Each dataset has repeats centered +-0.01 => ss_within per dataset = 2 * 0.01^2 = 0.0002; df=2 => ms_within = 0.0001
    exp_ms_within = 0.0001
    exp_cv_var = exp_ms_within / 3.0
    exp_tau2 = exp_sb2 - exp_cv_var
    exp_se = math.sqrt(exp_sb2 / 4.0)
    t_crit = float(stats.t.ppf(0.975, df=2))
    exp_half = t_crit * math.sqrt(exp_tau2 + exp_se ** 2)

    assert res["s_between_sq"] == pytest.approx(exp_sb2, abs=1e-12)
    assert res["ms_within_cv"] == pytest.approx(exp_ms_within, abs=1e-12)
    assert res["cv_repeat_noise_var"] == pytest.approx(exp_cv_var, abs=1e-12)
    assert res["tau_squared"] == pytest.approx(exp_tau2, abs=1e-12)
    assert res["tau"] == pytest.approx(math.sqrt(exp_tau2), abs=1e-12)
    assert res["i2_cv_fraction"] == pytest.approx(exp_tau2 / exp_sb2, abs=1e-12)
    assert res["prediction_interval_95"][0] == pytest.approx(0.02 - exp_half, abs=1e-12)
    assert res["prediction_interval_95"][1] == pytest.approx(0.02 + exp_half, abs=1e-12)
    assert res["n_positive"] == 3 and res["n_negative"] == 1

    # 2. Zero-heterogeneity floor when CV repeat noise >= observed s_between^2
    zero_rows = []
    for ds_idx in range(4):
        for r_idx, v in enumerate((-0.05, 0.05, 0.00)):
            zero_rows.append({"dataset_id": f"Z{ds_idx}", "repeat": r_idx, "Delta_AUPRC": v})
    res_zero = compute_between_dataset_heterogeneity(pd.DataFrame(zero_rows))
    json.dumps(res_zero, allow_nan=False)
    assert res_zero["tau_squared"] == pytest.approx(0.0)
    assert res_zero["tau"] == pytest.approx(0.0)
    assert res_zero["i2_cv_fraction"] == pytest.approx(0.0)

    # 3. Single repeat (R=1) falls back cleanly without fake MS_within_CV
    r1_df = pd.DataFrame(
        [
            {"dataset_id": "A", "repeat": 0, "Delta_AUPRC": 0.01},
            {"dataset_id": "B", "repeat": 0, "Delta_AUPRC": 0.03},
            {"dataset_id": "C", "repeat": 0, "Delta_AUPRC": 0.05},
        ]
    )
    res_r1 = compute_between_dataset_heterogeneity(r1_df)
    json.dumps(res_r1, allow_nan=False)
    assert res_r1["ms_within_cv"] is None
    assert res_r1["i2_cv_fraction"] is None
    assert res_r1["tau_squared"] == pytest.approx(res_r1["s_between_sq"])
    assert res_r1["note"] == "SINGLE_REPEAT_OBSERVED_BETWEEN_DATASET_VARIANCE_ONLY"


def test_analyze_authenticated_confirmatory_run_end_to_end_v52(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    orig_boot_cis = run_confirmatory_experiment.compute_oof_bootstrap_cis
    orig_boot_delta = run_confirmatory_experiment.compute_paired_oof_bootstrap_delta
    monkeypatch.setattr(
        run_confirmatory_experiment,
        "compute_oof_bootstrap_cis",
        lambda *a, **kw: orig_boot_cis(*a, **{**kw, "n_bootstrap": 100}),
    )
    monkeypatch.setattr(
        run_confirmatory_experiment,
        "compute_paired_oof_bootstrap_delta",
        lambda *a, **kw: orig_boot_delta(*a, **{**kw, "n_bootstrap": 100}),
    )
    cfg = copy.deepcopy(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")))
    cfg["search_space"]["selectors"] = ["ANOVA"]
    cfg["search_space"]["k_values"] = [4]
    cfg["models"]["LR"]["grid"] = {"C": [1.0]}
    cfg["models"]["RF"]["grid"] = {"n_estimators": [15], "max_depth": [3], "min_samples_leaf": [1]}
    cfg["models"]["SVM"]["grid"] = {"C": [1.0], "gamma": ["scale"]}
    cfg["validation"].update(
        {"outer_splits": 2, "outer_repeats": 2, "inner_splits": 2, "master_seed": 42}
    )

    c_dir = tmp_path / "configs"
    c_dir.mkdir(parents=True, exist_ok=True)
    contract_copy = c_dir / "scientific_contract.yaml"
    contract_copy.write_bytes(CONTRACT_PATH.read_bytes())
    cfg["scientific_contract"]["sha256"] = compute_sha256(str(contract_copy))
    cfg_path = c_dir / "confirmatory_experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "docs" / "manifests" / "schemas"
    data_dir.mkdir(parents=True, exist_ok=True)
    schema_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(5252)
    feats = ["original_shape_VoxelVolume"] + [f"rad_{j:02d}" for j in range(6)]
    specs = [
        # ds_id, n_pos, n_neg, separable_for_adasyn_mnar
        ("DS_SEP_0", 12, 24, True),   # IR = 2.00 (>= 1.85), ADASYN fails MNAR
        ("DS_MOD_1", 12, 20, False),  # IR = 1.67 (< 1.85 mild)
        ("DS_MOD_2", 12, 30, False),  # IR = 2.50 (>= 1.85)
        ("DS_MOD_3", 12, 36, False),  # IR = 3.00 (>= 1.85)
    ]
    manifest_rows = []
    for ds_id, n_pos, n_neg, is_sep in specs:
        y = np.array([0] * n_neg + [1] * n_pos, dtype=int)
        n_tot = len(y)
        if is_sep:
            X_mat = rng.normal(0.0, 0.12, size=(n_tot, len(feats)))
            X_mat[y == 1] += 8.0
            X_mat[:, 0] = np.exp(X_mat[:, 0] * 0.2 + 2.0)
        else:
            X_mat = rng.normal(0.0, 1.0, size=(n_tot, len(feats)))
            X_mat[y == 1, 1:3] += 0.9
            X_mat[:, 0] = rng.lognormal(2.0, 0.4, size=n_tot)
            X_mat[y == 1, 0] *= 1.3
        df_ds = pd.DataFrame(X_mat, columns=feats)
        df_ds.insert(0, "target", y)
        csv_p = data_dir / f"{ds_id}.csv"
        df_ds.to_csv(csv_p, index=False, lineterminator="\n")

        sch_p = schema_dir / f"{ds_id}_features.csv"
        sch_p.write_text("feature_name\n" + "\n".join(feats) + "\n", encoding="utf-8", newline="\n")
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN_V52")
        row.update(
            dataset_id=ds_id,
            cohort_family=f"FAM_{ds_id}",
            n_samples=str(n_tot),
            n_subjects=str(n_tot),
            n_features=str(len(feats)),
            n_positives=str(n_pos),
            p_over_n_ratio=format(len(feats) / n_tot, ".8g"),
            imbalance_ratio=format(n_neg / n_pos, ".8g"),
            patient_id_column="NOT_PRESENT_ROW_INDEPENDENT",
            requires_group_kfold="FALSE",
            phase="confirmatory",
            sha256_checksum=compute_sha256(str(csv_p)),
            status="READY",
            target_column="target",
            expected_file_path=csv_p.name,
            feature_schema_path=f"schemas/{ds_id}_features.csv",
            feature_schema_sha256=compute_sha256(str(sch_p)),
            overlap_status="NOT_APPLICABLE",
            artifact_status="PRESENT_VERIFIED",
        )
        manifest_rows.append(row)

    manifest_path = tmp_path / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    config_sha = canonical_config_sha256(cfg)
    manifest_sha = compute_sha256(str(manifest_path))
    repro = capture_reproducibility_metadata(str(tmp_path))
    frozen_payload = {
        "schema_version": 1,
        "dataset_ids": [s[0] for s in specs],
        "failure_policy": h1_provenance.FAILURE_POLICY,
        "calibration_mode": "CALIBRATION_FREE",
        "configuration_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "source_revision_sha256": h1_provenance.json_sha256(repro),
    }
    frozen_path = tmp_path / "docs" / "manifests" / "frozen_candidates.json"
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8", newline="\n")

    preflight = {
        "project_root": tmp_path,
        "config": cfg,
        "config_sha256": config_sha,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "cache_dir": data_dir,
        "frozen_candidates_path": frozen_path,
        "frozen_candidates_sha256": compute_sha256(str(frozen_path)),
        "frozen_candidates": frozen_payload,
        "source_revision": repro,
        "source_revision_sha256": frozen_payload["source_revision_sha256"],
        "pseudonym_key": resolve_audit_key(cfg),
        "linkage_key": resolve_audit_key(cfg),
        "calibration_mode": "CALIBRATION_FREE",
    }

    artifacts_root = tmp_path / "artifacts"
    tasks = run_confirmatory_experiment.build_task_grid(cfg, frozen_payload)
    assert len(tasks) == 4 * 4 * 1 * 1 * 3  # 48 micro-tasks

    for task in tasks:
        run_confirmatory_experiment.execute_context_task(
            task=task,
            preflight=preflight,
            artifacts_root=artifacts_root,
            run_id="v52_e2e",
        )

    index_path = artifacts_root / "execution_index.json"
    run_confirmatory_experiment.build_execution_index(
        preflight=preflight,
        artifacts_root=artifacts_root,
        project_root=tmp_path,
        output_index_path=index_path,
        validate_provenance=True,
        strict_release=False,
    )

    analysis_out = tmp_path / "analysis_v52"
    payload = analyze_confirmatory_results.analyze_authenticated_confirmatory_run(
        config=cfg,
        manifest_path=manifest_path,
        cache_dir=data_dir,
        frozen_candidates_path=frozen_path,
        execution_index_path=index_path,
        artifacts_root=artifacts_root,
        project_root=tmp_path,
        output_dir=analysis_out,
        bootstrap_draws=1999,
        seed=42,
        strict_release=False,
        sensitivity_ir_threshold=1.85,
    )

    # Strict allow_nan=False verification
    raw_json_text = (analysis_out / "confirmatory_analysis_v60.json").read_text(encoding="utf-8")
    json.loads(
        raw_json_text,
        parse_constant=lambda bad: (_ for _ in ()).throw(AssertionError(f"Non-finite JSON: {bad}")),
    )

    # 1. Core-3 H1 completed 4/4 despite ADASYN failure on DS_SEP_0
    comp = payload["completion_summary"]
    assert comp["core_completed_datasets"] == 4
    assert comp["all_samplers_completed_datasets"] == 3
    assert comp["secondary_completed_dataset_ids"]["ADASYN"] == ["DS_MOD_1", "DS_MOD_2", "DS_MOD_3"]
    assert comp["secondary_failed_dataset_ids"]["ADASYN"] == ["DS_SEP_0"]

    core_h1 = payload["core_h1_inference"]
    assert core_h1["multiplicity_policy"] == "HOLM_THREE_RAW_PVALUES"
    assert "OVERSAMPLING_MINUS_RUS" in core_h1["contrasts"]

    # 2. Heterogeneity decomposition present globally and per sampler
    het_global = payload["heterogeneity"]["core_global"]
    assert het_global["status"] == "EVALUATED"
    assert het_global["n_datasets"] == 4
    assert het_global["ms_within_cv"] is not None
    assert len(het_global["prediction_interval_95"]) == 2
    assert set(payload["heterogeneity"]["by_sampler"]) == {"SMOTE", "ROS", "RUS", "ADASYN"}

    # 3. ADASYN MNAR audit flagged separable dataset
    attr = payload["adasyn_mnar_attrition_audit"]
    assert attr["baseline_auprc_smd"] is not None
    assert attr["baseline_auprc_smd"]["n_completed"] == 3
    assert attr["baseline_auprc_smd"]["n_excluded"] == 1
    assert attr["mnar_risk_flagged"] is True

    # 4. effective_k, Route-0 contrasts, Calibration Breakdown & STRATOS, 5D Trade-off, Runtime
    assert payload["effective_k_parity_audit"]["parity_pass"] is True
    assert "r0_cw_vs_r0_none" in payload["route0_contrasts"]

    cal_audit = payload["secondary_calibration_audit"]
    assert cal_audit["applicable"] is True
    assert cal_audit["included_classifiers"] == ["LR", "RF"]
    assert cal_audit["excluded_classifiers"] == ["SVM"]
    assert cal_audit["exclusion_reason_non_probabilistic"] == "NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
    assert "cal_slope_stratos_median" in cal_audit["core"]["by_classifier_route"]["LR"]["E1"]["prior_shift"]
    assert cal_audit["core"]["by_classifier_route"]["RF"]["R0_CW"]["prior_shift"]["cal_slope_stratos_ridge_rate"] > 0.0

    assert set(payload["tradeoff_matrix_5d"]) == {"SMOTE", "ROS", "RUS", "ADASYN"}
    assert payload["dataset_diagnostics_summary"]["n_volume_evaluated"] == 4
    assert payload["ir_sensitivity_stratum"]["status"] == "EVALUATED"
    assert payload["ir_sensitivity_stratum"]["n_datasets"] == 3
    assert payload["ir_sensitivity_stratum"]["spearman_ir_vs_delta_auprc"] is not None
    assert "ir_stratified_analysis" in payload
    assert payload["ir_stratified_analysis"]["strata"]["v52_parity_ge_1_50"]["n_datasets"] == 4

    # 5. Output files check
    report_md = (analysis_out / "CONFIRMATORY_REPORT_V60.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Core Order Effect",
        "## 2. Between-Dataset Heterogeneity Decomposition",
        "## 4. `ADASYN` MNAR Attrition Audit",
        "## 9. Secondary Probabilistic Calibration Audit",
        "### 9.2 Classifier Calibration Breakdown",
        "## 10. Computational Runtime Audit",
        "## 11. Five-Dimensional Operational Trade-off Matrix by Sampler",
        "## 12. Cohort Diagnostics, Welch Volume Safeguard",
        "### 12.2 Pre-Specified IR Stratified Analysis, Structural-Zero & GBM Overlap Audit",
        "Structural-Zero Resampling Audit (Outer Folds):",
    ):
        assert heading in report_md
    ctx_tsv = pd.read_csv(analysis_out / "context_effects_authenticated.tsv", sep="\t")
    ds_tsv = pd.read_csv(analysis_out / "dataset_effects_summary.tsv", sep="\t")
    assert len(ctx_tsv) == 48
    assert len(ds_tsv) == 4
    assert set(ds_tsv["adasyn_status"]) == {"SUCCESS", "FAILED_MNAR"}


def test_package_slurm_release_tarball_deterministic_lf_and_guards(tmp_path: Path):
    out_tar = tmp_path / "dist" / "release_test.tar.gz"
    manifest_res = package_slurm_release.build_slurm_release_tarball(
        repo_root=REPO_ROOT,
        output_path=out_tar,
        include_cache=False,
        verify_preflight=False,
    )
    assert out_tar.is_file()
    assert manifest_res["protocol_version"] == "6.0"
    assert manifest_res["include_cache"] is False
    assert manifest_res["n_tasks_144_grid"] == 5328
    assert manifest_res["probe_task_indices_smote_elasticnet_k16_rf"] == {
        "PI-CAI": 3634,
        "UCSF-PDGM": 4354,
        "UPENN-GBM": 4498,
        "Fusco2022": 1042,
    }
    sha_line = (tmp_path / "dist" / "release_test.tar.gz.sha256").read_text(encoding="utf-8").strip()
    assert sha_line.startswith(compute_sha256(str(out_tar)))
    rel_json = json.loads((tmp_path / "dist" / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    assert rel_json["archive_sha256"] == compute_sha256(str(out_tar))

    with tarfile.open(out_tar, mode="r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for script_member in (
            "radiomics-resampling/configs/slurm/confirmatory_array.sbatch",
            "radiomics-resampling/scripts/setup_slurm_env.sh",
        ):
            assert script_member in members
            assert (members[script_member].mode & 0o777) == 0o755
            extracted = tf.extractfile(members[script_member]).read()
            assert b"\r" not in extracted
        assert "radiomics-resampling/scripts/analyze_confirmatory_results.py" in members
        assert not any(
            bad in name
            for name in members
            for bad in ("__pycache__", ".venv", ".pytest_cache", "sandbox_runs", "smoke_runs")
        )

    # Reject CRLF inside .sh/.sbatch fail-closed
    bad_repo = tmp_path / "crlf_repo"
    (bad_repo / "configs").mkdir(parents=True, exist_ok=True)
    (bad_repo / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG_PATH, bad_repo / "configs" / "confirmatory_experiment.yaml")
    shutil.copyfile(CONTRACT_PATH, bad_repo / "configs" / "scientific_contract.yaml")
    (bad_repo / "scripts" / "bad.sh").write_bytes(b"#!/usr/bin/env bash\r\necho hi\r\n")
    with pytest.raises(ValueError, match="CRLF"):
        package_slurm_release.build_slurm_release_tarball(
            repo_root=bad_repo,
            output_path=tmp_path / "bad.tar.gz",
            include_cache=False,
            verify_preflight=False,
        )
