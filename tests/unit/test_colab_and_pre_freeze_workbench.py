import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import colab_workbench, run_pilot_engineering, run_pre_freeze_simulation


def test_build_repo_tarball_excludes_runtime_state_and_enforces_lf(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pkg" / "__pycache__").mkdir()
    (repo / "src" / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "colab_workbench.py").write_text("# ok\n", encoding="utf-8")
    (repo / "configs" / "slurm").mkdir(parents=True)
    (repo / "configs" / "slurm" / "smoke_test.sbatch").write_bytes(b"#!/usr/bin/env bash\necho ok\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (repo / ".colab_session.json").write_text("{}\n", encoding="utf-8")
    (repo / "sandbox_runs" / "r1").mkdir(parents=True)
    (repo / "sandbox_runs" / "r1" / "out.json").write_text("{}", encoding="utf-8")
    (repo / "engineering_runs" / "r1").mkdir(parents=True)
    (repo / "engineering_runs" / "r1" / "out.json").write_text("{}", encoding="utf-8")
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "x.py").write_text("", encoding="utf-8")

    tar_out = repo / ".colab_bundle.tar.xz"
    count, nbytes, sha = colab_workbench.build_repo_tarball(repo, tar_out)
    assert count == 4
    assert nbytes > 0
    assert len(sha) == 64

    with tarfile.open(tar_out, "r:xz") as tf:
        names = set(tf.getnames())
    assert "configs/slurm/smoke_test.sbatch" in names
    assert "scripts/colab_workbench.py" in names
    assert all(bad not in name for name in names for bad in (".colab_session", "sandbox_runs", "engineering_runs", ".venv", "__pycache__"))

    # CRLF in sbatch must fail closed
    (repo / "configs" / "slurm" / "bad.sbatch").write_bytes(b"#!/usr/bin/env bash\r\necho bad\r\n")
    with pytest.raises(ValueError, match="CRLF"):
        colab_workbench.build_repo_tarball(repo, tar_out)


def test_build_colab_cmd_always_scopes_config_and_session(tmp_path):
    cfg = tmp_path / ".colab_session.json"
    cmd_status = colab_workbench.build_colab_cmd(cfg, "status")
    assert cmd_status == ["colab", "--config", str(cfg), "status"]

    cmd_exec = colab_workbench.build_colab_cmd(
        cfg, "exec", "--timeout", "300", "-f", "script.py", session="radiomics_dev"
    )
    assert cmd_exec == [
        "colab", "--config", str(cfg), "exec", "-s", "radiomics_dev", "--timeout", "300", "-f", "script.py"
    ]


def test_pre_freeze_simulation_end_to_end_and_xgb_r0cw_guard(tmp_path):
    out_dir = tmp_path / "sim_out"
    rc = run_pre_freeze_simulation.main(
        [
            "--config", "configs/confirmatory_experiment.yaml",
            "--contract", "configs/scientific_contract.yaml",
            "--output-dir", str(out_dir),
            "--n-mc", "3",
            "--bootstrap-draws", "999",
            "--classifiers", "LR", "XGB",
            "--variance-policies", "DROP_INNER_TRAIN_ONLY",
            "--seed", "42",
        ]
    )
    assert rc == 0
    report_path = out_dir / "simulation_report.json"
    worksheet_path = out_dir / "DECISION_WORKSHEET.md"
    assert report_path.is_file()
    assert worksheet_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["execution_scope"] == "NON_CONFIRMATORY_PRE_FREEZE_SIMULATION"
    assert report["calibration_mode"] == "CALIBRATION_FREE"
    assert "multiplicity" in report and "mixed_model" in report and "preprocessing_guards" in report
    assert (
        report["mixed_model"]["regimes"]["strong_random_var"]["VARIANCE_COMPONENT_vt_1e-06"]["converged"]
        > 0
    )

    prep_rows = report["preprocessing_guards"]
    xgb_rows = [r for r in prep_rows if r["classifier"] == "XGB"]
    assert xgb_rows
    assert all("R0_CW" in r["blocked_routes"] for r in xgb_rows)

    lr_rows = [r for r in prep_rows if r["classifier"] == "LR"]
    assert lr_rows
    assert all(r["all_four_routes_succeeded"] is True for r in lr_rows)
    assert all(r["calibration_mode"] == "CALIBRATION_FREE" for r in lr_rows)

    worksheet_text = worksheet_path.read_text(encoding="utf-8")
    assert "NON_CONFIRMATORY_PRE_FREEZE_SIMULATION" in worksheet_text
    assert "multiplicity_correction" in worksheet_text


def test_pilot_engineering_allows_any_eligible_dataset_and_runs_isolated_csv(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="vacío"):
        run_pilot_engineering.main(
            [
                "--dataset", "",
                "--output-dir", str(tmp_path / "empty_ds"),
            ]
        )

    rng = np.random.default_rng(7)
    n = 44
    y = np.array([0] * 28 + [1] * 16)
    data = {
        "ID": [f"SUB_{i:03d}" for i in range(n)],
        "Target": y,
        "const_feat": np.ones(n),
    }
    for j in range(12):
        col = rng.normal(size=n)
        if j < 3:
            col = col + 1.1 * y
        data[f"rad_f{j}"] = col
    csv_path = tmp_path / "fusco_like.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    out_dir = tmp_path / "pilot_out"
    rc = run_pilot_engineering.main(
        [
            "--dataset", "Zhang2023",
            "--input-csv", str(csv_path),
            "--output-dir", str(out_dir),
            "--selectors", "ANOVA",
            "--k-values", "6",
            "--samplers", "RUS",
            "--classifiers", "LR",
            "--outer-splits", "2",
            "--outer-repeats", "1",
            "--inner-splits", "2",
            "--compact-grid",
        ]
    )
    assert rc == 0
    report_path = out_dir / "engineering_report.json"
    timings_path = out_dir / "context_timings.tsv"
    md_path = out_dir / "ENGINEERING_SUMMARY.md"
    assert report_path.is_file() and timings_path.is_file() and md_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["study_phase"] == "pilot_engineering"
    assert report["execution_scope"] == "NON_CONFIRMATORY_REAL_DATA_ENGINEERING_ONLY"
    assert report["calibration_mode"] == "CALIBRATION_FREE"
    assert report["dataset_id"] == "Zhang2023"
    assert report["table_audit"]["n_constant_cols"] == 1
    assert report["n_contexts_attempted"] == 1
    assert report["n_contexts_succeeded"] == 1
    assert report["table_audit"]["id_semantics_warning"] is not None

    monkeypatch.setattr(
        run_pilot_engineering,
        "load_scientific_contract",
        lambda *_a, **_kw: {
            "pilot_policy": {"pilot_split_active": True, "all_eligible_datasets_reusable": False},
            "historical_pilots": {"dataset_ids": ["Fusco2022"]},
        },
    )
    with pytest.raises(ValueError, match="historical_pilots"):
        run_pilot_engineering.main(
            [
                "--dataset", "Zhang2023",
                "--output-dir", str(tmp_path / "restricted_ds"),
            ]
        )
