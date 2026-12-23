"""Unit and real-data edge-case tests for protocol v6.0 (37 radMLBench cohorts, IR>=1.15, 5x15x3 CV, GroupKFold, launcher)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.configuration import (
    canonical_config_sha256,
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.loaders.dataset_loader import DatasetLoader, canonicalize_minority_target
from radiomics_resampling.utils import compute_sha256
from scripts import analyze_confirmatory_results, run_confirmatory_experiment


def test_v60_frozen_manifest_ir_strata_grouped_cv_and_15_repeats():
    cfg = load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"))
    assert cfg["protocol_version"] == "6.0"
    assert cfg["validation"]["outer_splits"] == 5
    assert cfg["validation"]["outer_repeats"] == 15
    assert cfg["validation"]["inner_splits"] == 3
    assert cfg["eligibility"]["min_imbalance_ratio"] == pytest.approx(1.15)
    assert confirmatory_configuration_issues(cfg, str(REPO_ROOT)) == []

    summary = json.loads(
        (REPO_ROOT / "docs" / "manifests" / "radmlbench_freeze_summary.json").read_text(encoding="utf-8")
    )
    assert summary["protocol_version"] == "6.0"
    assert summary["total_scanned_datasets"] == 50
    assert summary["eligible_confirmatory_count"] == 37
    assert summary["excluded_primary_count"] == 1
    assert summary["excluded_primary_ids"] == ["Hosny2018B"]
    assert summary["pre_manifest_excluded_count"] == 12
    pre_ids = {item["dataset_id"] for item in summary["pre_manifest_excluded"]}
    assert {"WORC-Lipo", "WORC-Melanoma", "BraTS-2021"}.issubset(pre_ids)
    assert "UPENN-GBM" in set(summary["eligible_confirmatory_ids"])
    assert summary["sensitivity_ir_ge_185_count"] == 18
    assert summary["mild_150_to_185_count"] == 7
    assert summary["near_balanced_lt_150_count"] == 12
    assert summary["parity_v52_ir_ge_150_count"] == 25
    assert summary["gates"]["total_tasks_144_grid"] == 5328

    manifest_df = pd.read_csv(
        REPO_ROOT / "docs" / "manifests" / "dataset_sampling_manifest.csv",
        dtype=str,
        keep_default_na=False,
    ).set_index("dataset_id")
    assert manifest_df.loc["Huang2023", "patient_id_column"] == "Id"
    assert manifest_df.loc["Huang2023", "requires_group_kfold"] == "TRUE"
    assert int(manifest_df.loc["Huang2023", "n_subjects"]) == 207
    assert manifest_df.loc["Wang2024", "patient_id_column"] == "ID:strip_lesion_suffix"
    assert manifest_df.loc["Wang2024", "requires_group_kfold"] == "TRUE"
    assert int(manifest_df.loc["Wang2024", "n_subjects"]) == 65


def test_v60_ir_stratified_structural_zero_and_gbm_overlap_audit():
    rng = np.random.default_rng(6060)
    ds_specs = [
        ("UPENN-GBM", "UPENN-GBM", 1.367, 0.005),
        ("Wang2024", "Wang2024", 1.481, 0.001),
        ("Huang2023", "Huang2023", 1.186, 0.003),
        ("Hosny2018A", "Hosny2018_HarvardRT", 1.187, -0.001),
        ("Fusco2022", "Fusco2022", 1.571, -0.002),
        ("WORC-Desmoid", "WORC-Desmoid", 1.819, -0.008),
        ("PI-CAI", "PI-CAI", 1.919, 0.004),
        ("UCSF-PDGM", "UCSF-PDGM", 8.289, 0.025),
        ("Dai2023", "Dai2023", 2.839, -0.020),
        ("Lu2019", "Lu2019", 2.750, 0.028),
    ]
    core_rows = []
    ada_rows = []
    manifest_rows = []
    for ds_id, fam, ir, base_delta in ds_specs:
        manifest_rows.append(
            {
                "dataset_id": ds_id,
                "cohort_family": fam,
                "imbalance_ratio": str(ir),
                "overlap_status": "NOT_APPLICABLE",
            }
        )
        for smp, shift in (("SMOTE", 0.0), ("ROS", 0.002), ("RUS", -0.004)):
            core_rows.append(
                {
                    "dataset_id": ds_id,
                    "cohort_family": fam,
                    "sampler": smp,
                    "Delta_AUPRC": float(base_delta + shift + rng.normal(0.0, 0.002)),
                    "status": "SUCCESS",
                    "experimental_unit": "dataset",
                }
            )
        ada_rows.append(
            {
                "dataset_id": ds_id,
                "cohort_family": fam,
                "sampler": "ADASYN",
                "Delta_AUPRC": float(base_delta + 0.003 + rng.normal(0.0, 0.002)),
                "status": "SUCCESS",
                "experimental_unit": "dataset",
            }
        )

    res = analyze_confirmatory_results._compute_ir_stratified_and_overlap_audit(
        core_eff=pd.DataFrame(core_rows),
        adasyn_eff=pd.DataFrame(ada_rows),
        core_in_run=["SMOTE", "ROS", "RUS"],
        manifest_df=pd.DataFrame(manifest_rows).set_index("dataset_id"),
        min_imbalance_ratio=1.15,
        sensitivity_ir_threshold=1.85,
        bootstrap_draws=999,
        seed=42,
        cluster_by_cohort_family=False,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
        alpha=0.05,
    )
    json.dumps(res, allow_nan=False)

    strata = res["strata"]
    assert res["min_imbalance_ratio"] == pytest.approx(1.15)
    assert strata["low_imbalance_lt_1_50"]["n_datasets"] == 4
    assert strata["low_imbalance_lt_1_50"]["status"] == "EVALUATED"
    assert strata["mild_1_50_to_1_85"]["n_datasets"] == 2
    assert strata["mild_1_50_to_1_85"]["status"] == "EVALUATED"
    assert strata["moderate_severe_ge_1_85"]["n_datasets"] == 4
    assert strata["moderate_severe_ge_1_85"]["status"] == "EVALUATED"
    assert strata["v52_parity_ge_1_50"]["n_datasets"] == 6
    assert strata["v52_parity_ge_1_50"]["status"] == "EVALUATED"

    assert set(res["spearman_by_sampler"]) == {"CORE_GLOBAL", "SMOTE", "ROS", "RUS", "ADASYN"}
    ov = res["brats_upenn_overlap_sensitivity"]
    assert ov["status"] == "RESOLVED_PRE_MANIFEST_SINGLE_COHORT_ONLY"
    assert ov["present_datasets"] == ["UPENN-GBM"]

    # Structural-zero resampling audit
    sz = analyze_confirmatory_results._audit_structural_zero_resampling(
        pd.DataFrame(
            [
                {"dataset": "Huang2023", "structural_zero_resampling_e1": False, "structural_zero_resampling_e2": False},
                {"dataset": "Wang2024", "structural_zero_resampling_e1": True, "structural_zero_resampling_e2": False},
            ]
        )
    )
    assert sz["status"] == "EVALUATED"
    assert sz["total_folds"] == 2
    assert sz["any_structural_zero_folds"] == 1
    assert sz["datasets_with_structural_zero"][0]["dataset_id"] == "Wang2024"


def test_v60_real_grouped_cv_huang2023_and_wang2024(tmp_path: Path):
    cache_dir = REPO_ROOT / "data" / "radMLBench_cache"
    manifest_path = REPO_ROOT / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    if not (cache_dir / "Huang2023.csv.gz").is_file() or not (cache_dir / "Wang2024.csv.gz").is_file():
        pytest.skip("Real v6.0 cache not present in checkout.")

    loader = DatasetLoader(manifest_path=str(manifest_path), cache_dir=str(cache_dir))

    for ds_id, expected_subjects in (("Huang2023", 207), ("Wang2024", 65)):
        X, y, groups = loader.load_dataset(ds_id)
        assert groups is not None
        assert len(set(groups.tolist())) == expected_subjects
        y_canon, _ = canonicalize_minority_target(y)
        # Verify full 5x15 grouped outer CV splits keep repeated subjects strictly unsplit
        splits = list(
            DatasetLoader.get_outer_cv_splits(
                X, y_canon, groups=groups, n_splits=5, n_repeats=15, random_state=42, dataset_id=ds_id
            )
        )
        assert len(splits) == 75
        for _, _, tr_idx, te_idx in splits:
            assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))

    cfg = copy.deepcopy(load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml")))
    cfg["validation"].update({"outer_splits": 5, "outer_repeats": 2, "inner_splits": 3, "master_seed": 42})
    cfg["models"]["LR"]["grid"] = {"C": [1.0]}

    preflight = {
        "project_root": REPO_ROOT,
        "config": cfg,
        "config_sha256": canonical_config_sha256(cfg),
        "manifest_path": manifest_path,
        "manifest_sha256": compute_sha256(str(manifest_path)),
        "cache_dir": cache_dir,
        "source_revision": {"git_available": False, "git_worktree_status": "TEST"},
        "pseudonym_key": b"k" * 32,
        "linkage_key": b"l" * 32,
    }

    artifacts_root = tmp_path / "grouped_artifacts"
    for ds_id, sampler in (("Huang2023", "SMOTE"), ("Wang2024", "SMOTE"), ("Wang2024", "ADASYN")):
        task = {
            "dataset_id": ds_id,
            "context": {"sampler": sampler, "selector": "ANOVA", "k": 4, "classifier": "LR"},
            "config_id": f"confirmatory_{ds_id}_ANOVA_k4_{sampler}_LR_seed42_cv5x2_inner3",
        }
        res = run_confirmatory_experiment.execute_context_task(
            task=task,
            preflight=preflight,
            artifacts_root=artifacts_root,
            run_id="v60_grouped_test",
        )
        assert res["terminal_status"] == "SUCCESS"
        assert np.isfinite(res["Delta_AUPRC"])
        tr_df = pd.read_csv(res["traces_path"], sep="\t")
        assert {"structural_zero_resampling_e1", "structural_zero_resampling_e2"}.issubset(tr_df.columns)
        assert (~tr_df["structural_zero_resampling_e1"].astype(bool)).all()
        assert (~tr_df["structural_zero_resampling_e2"].astype(bool)).all()


def test_v60_leftraru_launcher_lf_executable_dry_run_and_stale_running(tmp_path: Path):
    launcher = REPO_ROOT / "scripts" / "launch_leftraru_v6.sh"
    raw = launcher.read_bytes()
    assert b"\r" not in raw
    assert os.access(launcher, os.X_OK)
    text = raw.decode("utf-8")
    assert "export OPENBLAS_NUM_THREADS=1" in text

    env = dict(os.environ)
    env["PYTHON_BIN"] = sys.executable

    for mode_args, expected_token in (
        (["--smoke", "--dry-run"], "smoke_test.sbatch"),
        (["--probe", "--dry-run"], "--array=196,3634,4414,4498,4558"),
        (["--full", "--concurrency", "60", "--exclude", "mn011", "--dry-run"], "--array=0-5327%60"),
    ):
        proc = subprocess.run(
            ["bash", str(launcher), *mode_args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert expected_token in proc.stdout
        if "--exclude" in mode_args:
            assert "--exclude=mn011" in proc.stdout

    # Verify --missing warns on stale .RUNNING.json and --clean-stale-running recovers it in dry-run
    fake_art = tmp_path / "fake_run"
    logs_dir = fake_art / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"))
    fc = json.loads((REPO_ROOT / "docs" / "manifests" / "frozen_candidates.json").read_text(encoding="utf-8"))
    tasks = run_confirmatory_experiment.build_task_grid(cfg, fc)
    first_cid = tasks[0]["config_id"]
    stale_marker = logs_dir / f"status_{first_cid}.RUNNING.json"
    stale_marker.write_text('{"run_status": "RUNNING"}\n', encoding="utf-8")

    proc_warn = subprocess.run(
        ["bash", str(launcher), "--missing", "--artifacts-root", str(fake_art), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "WARN: 1 tareas tienen marcador .RUNNING.json" in proc_warn.stderr
    assert "--array=1-5327%80" in proc_warn.stdout
    assert stale_marker.is_file()

    proc_clean_dry = subprocess.run(
        [
            "bash",
            str(launcher),
            "--missing",
            "--clean-stale-running",
            "--artifacts-root",
            str(fake_art),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--array=0-5327%80" in proc_clean_dry.stdout
    assert stale_marker.is_file()  # dry-run must not delete
