"""Unit tests validating v5.2 confirmatory readiness: STRATOS Ridge slope, runner calibration, v5.2 contract/config regimes, Slurm LF sizing, and manifest resealing."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.analysis import h1_provenance
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    confirmatory_configuration_issues,
    load_experiment_config,
    validate_experiment_config,
)
from radiomics_resampling.evaluation import (
    SecondaryCalibrationOOFAggregator,
    compute_stratos_ridge_calibration_slope,
)
from radiomics_resampling.scientific_contract import (
    contract_approval_issues,
    load_scientific_contract,
    validate_scientific_contract,
)
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER
from scripts import freeze_radmlbench_manifest, run_confirmatory_experiment


CONTRACT_PATH = REPO_ROOT / "configs" / "scientific_contract.yaml"
CONFIG_PATH = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"


def _make_legacy_v51_pair(tmp_path: Path) -> tuple[dict, dict, Path]:
    contract = copy.deepcopy(yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8")))
    config = copy.deepcopy(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")))

    contract["contract_version"] = "5.1"
    h = contract["hypothesis_hierarchy"]
    h["sampler_heterogeneity_family"] = {
        "role": "DESCRIPTIVE_PER_SAMPLER_ESTIMATES_AND_CI",
        "confirmatory_decision": "NONE_DESCRIPTIVE_ONLY",
        "sampler_specific_effects": ["SMOTE", "ADASYN", "ROS", "RUS"],
        "planned_contrasts": [],
    }
    h["multiplicity_proposal"].update(
        {
            "policy": "NONE_SINGLE_PRIMARY",
            "elementary_hypotheses": ["GLOBAL_ORDER_EFFECT"],
        }
    )
    h["calibration_family"] = {
        "status": "OMITTED_CALIBRATION_FREE_RANKING_BENCHMARK",
        "metrics": [],
        "diagnostic_metrics": [],
        "separate_from_discrimination": True,
    }
    h["contextual_multidimensional_proposal"].update(
        {
            "primary_families": ["GLOBAL_ORDER_EFFECT"],
            "multiplicity_and_sequential_plan": "NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS",
        }
    )
    contract["decisions"]["multiplicity_correction"]["recommended_option"] = "NONE_SINGLE_PRIMARY"
    contract["decisions"]["multiplicity_correction"]["approved_option"] = "NONE_SINGLE_PRIMARY"
    contract["decisions"]["calibration_contrasts"]["recommended_option"] = "OMIT"
    contract["decisions"]["calibration_contrasts"]["approved_option"] = "OMIT"

    c_dir = tmp_path / "configs"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_path = c_dir / "scientific_contract.yaml"
    c_path.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8", newline="\n")

    config["protocol_version"] = "5.1"
    config["scientific_contract"]["sha256"] = hashlib.sha256(c_path.read_bytes()).hexdigest()
    config["calibration"] = {
        "mode": "CALIBRATION_FREE",
        "enabled": False,
        "endpoint_role": "OMITTED",
    }
    config["inference"]["multiplicity_policy"] = "NONE_SINGLE_PRIMARY"
    config["inference"]["sampler_omnibus_role"] = "NONE_DESCRIPTIVE_SEPARATE_SAMPLERS"
    config["inference"]["contextual_analysis"].update(
        {
            "primary_families": ["GLOBAL_ORDER_EFFECT"],
            "sampler_planned_contrasts": [],
            "multiplicity_and_sequential_plan": "NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS",
        }
    )
    return contract, config, c_path


def test_stratos_ridge_calibration_slope_stabilizes_small_samples_and_avoids_silent_zeros():
    # Near-separable small sample (n_pos=12, n_neg=36) where unpenalized MLE hits bound saturation
    y_small = np.array([0] * 36 + [1] * 12, dtype=int)
    p_sep = np.where(y_small == 1, 0.58, 0.42).astype(float)
    slope_r, diag_r = compute_stratos_ridge_calibration_slope(y_small, p_sep, ridge_lambda=0.10)
    assert np.isfinite(slope_r) and slope_r > 0.0
    assert diag_r["converged"] is True
    assert diag_r["status"] == "VALID_STRATOS_RIDGE_L2"
    assert diag_r["ridge_lambda"] == pytest.approx(0.10)

    # Constant predictor -> NaN + CONSTANT_PREDICTIONS (no silent zero)
    p_const = np.full(len(y_small), 0.25)
    slope_c, diag_c = compute_stratos_ridge_calibration_slope(y_small, p_const, ridge_lambda=0.10)
    assert np.isnan(slope_c)
    assert diag_c["converged"] is False
    assert diag_c["status"] == "CONSTANT_PREDICTIONS"

    # SecondaryCalibrationOOFAggregator carries stratos slope cleanly & serializes with allow_nan=False
    cal_agg = SecondaryCalibrationOOFAggregator(n_repeats=2, n_samples=len(y_small), routes=("R0_NONE", "E1"))
    rng = np.random.default_rng(123)
    p_noisy = np.clip(np.where(y_small == 1, 0.68, 0.18) + rng.normal(0.0, 0.04, size=len(y_small)), 0.02, 0.98)
    for rep in range(2):
        cal_agg.add_fold_probabilities("R0_NONE", rep, np.arange(len(y_small)), y_small, p_const, p_const)
        cal_agg.add_fold_probabilities("E1", rep, np.arange(len(y_small)), y_small, p_noisy, p_noisy)
    summary = cal_agg.compute_summary()
    json.dumps(summary, allow_nan=False)

    e1_raw = summary["routes"]["E1"]["raw"]
    assert e1_raw["cal_slope_stratos"] is not None and np.isfinite(e1_raw["cal_slope_stratos"])
    assert e1_raw["cal_slope_stratos_status"] == "VALID"
    assert e1_raw["cal_slope_stratos_ridge_rate"] == pytest.approx(1.0)
    assert e1_raw["cal_slope_stratos_ridge_median"] == pytest.approx(slope_val := e1_raw["cal_slope_stratos"])
    assert np.isfinite(slope_val)

    r0_raw = summary["routes"]["R0_NONE"]["raw"]
    assert r0_raw["cal_slope_stratos"] is None
    assert r0_raw["cal_slope_stratos_status"] == "ALL_REPEATS_INVALID"


def test_confirmatory_runner_v52_secondary_calibration_lr_and_svm_exclusion(tmp_path: Path):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")))
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    contract_copy = tmp_path / "configs" / "scientific_contract.yaml"
    contract_copy.write_bytes(CONTRACT_PATH.read_bytes())

    cfg["validation"] = {
        "outer_splits": 2,
        "outer_repeats": 2,
        "inner_splits": 2,
        "master_seed": 42,
        "seed_derivation": "HIERARCHICAL_SHA256_CRN_V4",
        "require_grouped_inner_when_grouped_outer": True,
        "invalid_split_policy": "FAIL_DATASET",
    }
    cfg["models"]["LR"]["grid"] = {"C": [1.0]}
    cfg["models"]["RF"]["grid"] = {"n_estimators": [20], "max_depth": [3], "min_samples_leaf": [1]}
    cfg["models"]["SVM"]["grid"] = {"C": [1.0], "gamma": ["scale"]}
    cfg_path = tmp_path / "configs" / "confirmatory_experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    cache_dir = tmp_path / "data"
    man_dir = tmp_path / "docs" / "manifests"
    sch_dir = man_dir / "schemas"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sch_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(707)
    feats = [f"rad_{j:02d}" for j in range(6)]
    ids = ["SYN_A", "SYN_B"]
    manifest_rows = []
    for ds_id in ids:
        y = np.array([0] * 36 + [1] * 12, dtype=int)
        X_mat = rng.normal(0.0, 1.0, size=(len(y), len(feats)))
        X_mat[y == 1, :2] += 1.2
        df_ds = pd.DataFrame(X_mat, columns=feats)
        df_ds.insert(0, "target", y)
        csv_p = cache_dir / f"{ds_id}.csv"
        df_ds.to_csv(csv_p, index=False, lineterminator="\n")
        ds_sha = compute_sha256(str(csv_p))
        sch_p = sch_dir / f"{ds_id}_features.csv"
        sch_p.write_text("feature_name\n" + "\n".join(feats) + "\n", encoding="utf-8", newline="\n")
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN")
        row.update(
            dataset_id=ds_id,
            cohort_family=f"FAM_{ds_id}",
            n_samples=str(len(y)),
            n_subjects=str(len(y)),
            n_features=str(len(feats)),
            n_positives="12",
            p_over_n_ratio=format(len(feats) / len(y), ".6g"),
            imbalance_ratio="3",
            patient_id_column="NOT_PRESENT_ROW_INDEPENDENT",
            requires_group_kfold="FALSE",
            phase="confirmatory",
            sha256_checksum=ds_sha,
            status="READY",
            target_column="target",
            expected_file_path=csv_p.name,
            feature_schema_path=f"schemas/{ds_id}_features.csv",
            feature_schema_sha256=compute_sha256(str(sch_p)),
            overlap_status="NOT_APPLICABLE",
            artifact_status="PRESENT_VERIFIED",
        )
        manifest_rows.append(row)

    manifest_path = man_dir / "dataset_sampling_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    frozen_path = man_dir / "frozen_candidates.json"
    frozen_payload = {
        "schema_version": 1,
        "configuration_sha256": canonical_config_sha256(load_experiment_config(str(cfg_path))),
        "manifest_sha256": compute_sha256(str(manifest_path)),
        "source_revision_sha256": "0" * 64,
        "failure_policy": cfg["failure_policy"],
        "calibration_mode": "CALIBRATION_FREE",
        "dataset_ids": ids,
    }
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8", newline="\n")

    preflight = run_confirmatory_experiment.run_preflight_gates(
        config_path=cfg_path,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        frozen_candidates_path=frozen_path,
        project_root=tmp_path,
        strict_release=False,
    )
    tasks = run_confirmatory_experiment.build_task_grid(preflight["config"], preflight["frozen_candidates"])
    artifacts_root = tmp_path / "artifacts"
    bindings = {
        "configuration_sha256": preflight["config_sha256"],
        "manifest_sha256": preflight["manifest_sha256"],
    }
    manifest_idx = pd.read_csv(manifest_path, dtype=str, keep_default_na=False).set_index("dataset_id")

    for clf, expect_applicable in (("LR", True), ("SVM", False)):
        task = next(
            t
            for t in tasks
            if t["dataset_id"] == "SYN_A"
            and t["context"] == {"sampler": "SMOTE", "selector": "ANOVA", "k": 4, "classifier": clf}
        )
        res = run_confirmatory_experiment.execute_context_task(
            task=task, preflight=preflight, artifacts_root=artifacts_root, run_id="run_v52"
        )
        assert res["terminal_status"] == "SUCCESS"
        summary = json.loads(
            Path(res["summary_path"]).read_text(encoding="utf-8"),
            parse_constant=lambda x: (_ for _ in ()).throw(AssertionError(f"Non-finite JSON: {x}")),
        )
        assert summary["calibration_mode"] == "CALIBRATION_FREE"
        assert summary["primary_endpoint"] == "AUPRC_PRECAL_FOLD_WEIGHTED_OOF"
        assert len(summary["deltas_auprc_per_repeat"]) == 2
        assert set(summary["train_val_auprc_gap_by_route"]) == {"R0_NONE", "R0_CW", "E1", "E2"}
        assert set(summary["mean_pi_train_effective_by_route"]) == {"R0_NONE", "R0_CW", "E1", "E2"}

        sec_cal = summary["secondary_calibration"]
        oof_df = pd.read_csv(res["oof_path"], sep="\t", dtype=str, keep_default_na=False)
        assert {"raw_prob", "prior_shift_prob"}.issubset(oof_df.columns)
        if expect_applicable:
            assert sec_cal["applicable"] is True
            assert sec_cal["method"] == "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING"
            assert "cal_slope_stratos" in sec_cal["routes"]["E1"]["prior_shift"]
            assert sec_cal["routes"]["E1"]["prior_shift"]["cal_slope_stratos"] is not None
            raw_p = pd.to_numeric(oof_df["raw_prob"], errors="raise")
            ps_p = pd.to_numeric(oof_df["prior_shift_prob"], errors="raise")
            assert np.all(np.isfinite(raw_p)) and np.all((raw_p >= 0.0) & (raw_p <= 1.0))
            assert np.all(np.isfinite(ps_p)) and np.all((ps_p >= 0.0) & (ps_p <= 1.0))
        else:
            assert sec_cal["applicable"] is False
            assert sec_cal["reason"] == "NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
            assert sec_cal["routes"] == {} and sec_cal["contrasts"] == {}
            assert (oof_df["raw_prob"] == "").all()
            assert (oof_df["prior_shift_prob"] == "").all()

        entry = {
            "dataset_id": "SYN_A",
            "context": task["context"],
            "attempt_id": "attempt-1",
            "run_id": "run_v52",
            "config_id": task["config_id"],
            "terminal_status": "SUCCESS",
            "terminal": {
                "path": str(Path(res["terminal_path"]).relative_to(artifacts_root).as_posix()),
                "sha256": compute_sha256(res["terminal_path"]),
            },
        }
        effect = h1_provenance.validate_execution(
            entry,
            artifacts_root=artifacts_root,
            config=preflight["config"],
            bindings=bindings,
            expected_source_revision=None,
            dataset=manifest_idx.loc["SYN_A"].to_dict(),
        )
        assert effect is not None and effect["status"] == "SUCCESS"


def test_contract_and_config_v52_and_legacy_v51_regimes_enforced(tmp_path: Path):
    # 1. Production v5.2 passes
    c52 = load_scientific_contract(CONTRACT_PATH)
    cfg52 = load_experiment_config(str(CONFIG_PATH))
    assert contract_approval_issues(c52) == []
    assert confirmatory_configuration_issues(cfg52, str(REPO_ROOT)) == []

    # 2. Consistent legacy v5.1 passes
    c51, cfg51, _ = _make_legacy_v51_pair(tmp_path / "legacy_ok")
    assert contract_approval_issues(c51) == []
    assert confirmatory_configuration_issues(cfg51, str(tmp_path / "legacy_ok")) == []

    # 3. Mismatched regimes fail closed
    bad_holm = copy.deepcopy(c52)
    bad_holm["hypothesis_hierarchy"]["sampler_heterogeneity_family"]["planned_contrasts"] = []
    assert any("HOLM_FOUR_RAW_PVALUES" in i for i in validate_scientific_contract(bad_holm))

    bad_cc = copy.deepcopy(c52)
    bad_cc["decisions"]["calibration_contrasts"]["approved_option"] = "OMIT"
    assert any("calibration_contrasts" in i for i in contract_approval_issues(bad_cc))

    mismatch_root = tmp_path / "mismatch"
    _, cfg_mismatch, _ = _make_legacy_v51_pair(mismatch_root)
    # Mix v5.1 contract (OMIT) with v5.2 endpoint_role
    cfg_mismatch["calibration"] = copy.deepcopy(cfg52["calibration"])
    assert any("endpoint_role=OMITTED" in i for i in confirmatory_configuration_issues(cfg_mismatch, str(mismatch_root)))

    bad_ps = copy.deepcopy(cfg52)
    bad_ps["calibration"].pop("secondary_analytic_prior_shift")
    assert any("secondary_analytic_prior_shift" in i for i in validate_experiment_config(bad_ps))


def test_slurm_confirmatory_array_sbatch_v52_resources_and_lf():
    raw = (REPO_ROOT / "configs" / "slurm" / "confirmatory_array.sbatch").read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert "#SBATCH --mem=16G" in text
    assert "#SBATCH --time=16:00:00" in text
    assert "scripts/run_confirmatory_experiment.py" in text
    assert "for attempt in 1 2 3" in text


def test_freeze_radmlbench_reseal_preserves_metadata_and_updates_hashes(tmp_path: Path):
    src_dir = tmp_path / "src_rad"
    man_dir = tmp_path / "manifests"
    cache_dir = tmp_path / "cache"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(91)
    for name, n_pos, n_neg in (("CohortA", 14, 28), ("CohortB", 16, 32)):
        n_tot = n_pos + n_neg
        df = pd.DataFrame(
            {
                "ID": [f"{name}_{i}" for i in range(n_tot)],
                "Target": [1] * n_pos + [0] * n_neg,
                **{f"f{j}": rng.normal(size=n_tot) for j in range(6)},
            }
        )
        df.to_csv(src_dir / f"{name}.csv.gz", index=False, lineterminator="\n")

    legacy_root = tmp_path / "legacy_repo"
    _, cfg51, _ = _make_legacy_v51_pair(legacy_root)
    cfg51_path = legacy_root / "configs" / "confirmatory_experiment.yaml"
    cfg51_path.write_text(yaml.safe_dump(cfg51, sort_keys=False), encoding="utf-8", newline="\n")

    freeze_radmlbench_manifest.freeze_manifest(
        config_path=cfg51_path,
        project_root=legacy_root,
        manifest_dir=man_dir,
        cache_dir=cache_dir,
        source="local-dir",
        local_radmlbench_dir=src_dir,
    )
    manifest_csv = man_dir / "dataset_sampling_manifest.csv"
    manifest_sha_before = compute_sha256(str(manifest_csv))
    report_before = (man_dir / "MANIFEST_FREEZE_REPORT.md").read_text(encoding="utf-8")
    assert "v5.1" in report_before

    resealed = freeze_radmlbench_manifest.reseal_existing_manifest(
        config_path=CONFIG_PATH,
        project_root=REPO_ROOT,
        manifest_dir=man_dir,
        cache_dir=cache_dir,
    )
    assert compute_sha256(str(manifest_csv)) == manifest_sha_before
    assert resealed["protocol_version"] == "6.0"
    assert resealed["configuration_sha256"] == canonical_config_sha256(load_experiment_config(str(CONFIG_PATH)))
    assert resealed["preflight_ok"] is True

    summary_after = json.loads((man_dir / "radmlbench_freeze_summary.json").read_text(encoding="utf-8"))
    assert summary_after["total_scanned_datasets"] == 2
    assert summary_after["source_version"] == "radMLBench_local_archive"
    assert summary_after["protocol_version"] == "6.0"
    report_after = (man_dir / "MANIFEST_FREEZE_REPORT.md").read_text(encoding="utf-8")
    assert "v6.0" in report_after and "v5.1" not in report_after
