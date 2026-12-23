"""Unit tests for the non-confirmatory synthetic smoke runner and Slurm validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from radiomics_resampling.validation.slurm import (
    validate_sacct_completion,
    validate_smoke_artifacts,
)
from scripts.run_smoke_test import run_methodology_verification, run_smoke_pipeline


def test_smoke_runner_produces_slurm_validated_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "99901")
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)

    output_root = tmp_path / "smoke_out"
    result = run_smoke_pipeline(
        config_path=Path("configs/confirmatory_experiment.yaml"),
        output_root=output_root,
        allow_non_slurm=False,
    )
    assert result["config_id"].startswith("smoke_test_smoke_ANOVA_k5_RUS_LR_")

    sacct_record = validate_sacct_completion(
        "99901", "99901|COMPLETED|0:0\n99901.batch|COMPLETED|0:0\n"
    )
    assert sacct_record["state"] == "COMPLETED"
    assert sacct_record["exit_code"] == "0:0"

    report = validate_smoke_artifacts(str(output_root), expected_job_id="99901")
    assert report["route_bundle"] == ["R0_NONE", "R0_CW", "E1", "E2"]
    assert report["oof_row_count"] == 4 * 1 * 48
    assert report["n_samples"] == 48

    summary_payload = json.loads(Path(result["summary_path"]).read_text(encoding="utf-8"))
    assert summary_payload["primary_endpoint"] == "AUPRC_PRECAL_FOLD_WEIGHTED_OOF"
    assert summary_payload["calibration_mode"] == "CALIBRATION_FREE"


def test_smoke_runner_rejects_slurm_array_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "99902")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "99900")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")

    with pytest.raises(RuntimeError, match="job array"):
        run_smoke_pipeline(
            config_path=Path("configs/confirmatory_experiment.yaml"),
            output_root=tmp_path / "smoke_array",
            allow_non_slurm=False,
        )


def test_smoke_methodology_verification_suite_passes():
    report = run_methodology_verification()
    assert set(report) == {
        "C1_fold_weighted_invariance",
        "C2_lasso_path_no_zero_padding",
        "C2b_elasticnet_effective_k_parity_and_permutation_invariance",
        "M1_v4_cache_parity_and_nogueira_stability",
        "M2_all_nan_transform_and_completion_bias",
        "M3_constant_nzv_policies_and_anova_no_warnings",
        "M4_real_statsmodels_mixed_model_and_h1_clustering",
        "M5_v4_tie_break_and_column_schema_guard",
        "M6_route_guards_and_patient_strip",
        "RAD_DIM_06_label_permutation_null",
    }
    assert all(entry["passed"] is True for entry in report.values())
