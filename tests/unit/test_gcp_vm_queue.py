"""Unit tests for the GCP multi-core parallel task queue orchestrator and probe/forecast logic."""

from __future__ import annotations

import copy
import csv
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

from radiomics_resampling.configuration import canonical_config_sha256, load_experiment_config
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation import capture_reproducibility_metadata
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER
from scripts import run_confirmatory_experiment, run_gcp_vm_queue

CONFIG_PATH = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"
CONTRACT_PATH = REPO_ROOT / "configs" / "scientific_contract.yaml"
MANIFEST_PATH = REPO_ROOT / "docs" / "manifests" / "dataset_sampling_manifest.csv"
FROZEN_PATH = REPO_ROOT / "docs" / "manifests" / "frozen_candidates.json"


def test_lpt_priority_places_heavy_rf_elasticnet_large_cohort_first():
    dims = run_gcp_vm_queue.load_dataset_dimensions(MANIFEST_PATH)
    assert dims["PI-CAI"] == (969, 3045)
    assert dims["UCSF-PDGM"] == (418, 7105)
    assert dims["Fusco2022"] == (54, 192)

    heavy_picai = {
        "task_index": 2482,
        "dataset_id": "PI-CAI",
        "context": {"sampler": "SMOTE", "selector": "ELASTICNET", "k": 16, "classifier": "RF"},
    }
    heavy_ucsf = {
        "task_index": 3058,
        "dataset_id": "UCSF-PDGM",
        "context": {"sampler": "SMOTE", "selector": "ELASTICNET", "k": 16, "classifier": "RF"},
    }
    light_fusco = {
        "task_index": 864,
        "dataset_id": "Fusco2022",
        "context": {"sampler": "RUS", "selector": "ANOVA", "k": 2, "classifier": "LR"},
    }
    light_picai = {
        "task_index": 2448,
        "dataset_id": "PI-CAI",
        "context": {"sampler": "RUS", "selector": "ANOVA", "k": 2, "classifier": "LR"},
    }

    ordered = sorted(
        [light_fusco, light_picai, heavy_picai, heavy_ucsf],
        key=lambda t: run_gcp_vm_queue.compute_lpt_priority(t, dims),
    )
    assert [t["config_id"] if "config_id" in t else t["task_index"] for t in ordered] == [
        3058,
        2482,
        2448,
        864,
    ]


def test_probe_wave_selection_and_finite_forecast():
    config = load_experiment_config(str(CONFIG_PATH))
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    tasks = run_confirmatory_experiment.build_task_grid(config, frozen)
    dims = run_gcp_vm_queue.load_dataset_dimensions(MANIFEST_PATH)

    heavy = run_gcp_vm_queue.select_probe_task_indices(tasks, dims, mode="heavy")
    assert heavy["heavy"] == [3634, 4354, 1042]
    assert heavy["selected"] == [3634, 4354, 1042]
    assert heavy["stratified"] == []

    wave = run_gcp_vm_queue.select_probe_task_indices(tasks, dims, mode="wave", wave_size=30)
    assert wave["heavy"] == [3634, 4354, 1042]
    assert len(wave["stratified"]) == 27
    assert len(wave["selected"]) == 30
    assert len(set(wave["selected"])) == 30

    records_heavy = [
        {"task_index": 3634, "terminal_status": "SUCCESS", "elapsed_s": 120.0},
        {"task_index": 4354, "terminal_status": "SUCCESS", "elapsed_s": 180.0},
        {"task_index": 1042, "terminal_status": "SUCCESS", "elapsed_s": 15.0},
    ]
    forecast_heavy = run_gcp_vm_queue.estimate_full_run_forecast(
        records_heavy,
        total_tasks=3600,
        workers=30,
        heavy_indices=heavy["heavy"],
        stratified_indices=heavy["stratified"],
    )
    json.dumps(forecast_heavy, allow_nan=False)
    assert forecast_heavy["n_measured"] == 3
    assert forecast_heavy["heavy_max_s"] == pytest.approx(180.0)
    assert forecast_heavy["forecast_basis"] == "HEAVY_PROBE_CONSERVATIVE_UPPER_BOUND"

    records_wave = list(records_heavy) + [
        {"task_index": idx, "terminal_status": "SUCCESS", "elapsed_s": 10.0 + i * 2.0}
        for i, idx in enumerate(wave["stratified"])
    ]
    forecast_wave = run_gcp_vm_queue.estimate_full_run_forecast(
        records_wave,
        total_tasks=3600,
        workers=30,
        hourly_rate_usd=1.5539,
        heavy_indices=wave["heavy"],
        stratified_indices=wave["stratified"],
    )
    json.dumps(forecast_wave, allow_nan=False)
    assert forecast_wave["n_measured"] == 30
    assert forecast_wave["forecast_basis"] == "STRATIFIED_PROBE_MEAN"
    assert forecast_wave["basis_mean_s"] == pytest.approx(36.0)
    expected_cpu_h = (36.0 * 3600) / 3600.0
    expected_wall_h = expected_cpu_h / 30.0
    assert forecast_wave["projected_cpu_hours"] == pytest.approx(expected_cpu_h)
    assert forecast_wave["projected_wall_hours_at_workers"] == pytest.approx(expected_wall_h)
    assert forecast_wave["projected_cost_usd_standard"] == pytest.approx(
        expected_wall_h * 1.5539, abs=1e-4
    )


def test_inspect_and_prepare_queue_resume_and_stale_running_guard(tmp_path: Path):
    art_root = tmp_path / "confirmatory_runs" / "resume_test"
    logs_dir = art_root / "logs"
    raw_dir = art_root / "raw"
    summary_dir = art_root / "summary"
    for folder in (logs_dir, raw_dir, summary_dir):
        folder.mkdir(parents=True, exist_ok=True)

    tasks = [
        {"task_index": i, "dataset_id": "DS", "config_id": f"cid_{i}"} for i in range(4)
    ]

    # cid_0: completed SUCCESS (must never be touched)
    (logs_dir / "status_cid_0.SUCCESS.json").write_text('{"run_status": "SUCCESS"}\n', encoding="utf-8")
    (raw_dir / "traces_cid_0.tsv").write_text("ok\n", encoding="utf-8")
    (summary_dir / "summary_cid_0.json").write_text('{"run_status": "SUCCESS"}\n', encoding="utf-8")

    # cid_1: completed FAILED (must never be touched)
    (logs_dir / "status_cid_1.FAILED.json").write_text('{"run_status": "FAILED"}\n', encoding="utf-8")
    (raw_dir / "traces_cid_1.partial.tsv").write_text("partial_keep\n", encoding="utf-8")

    # cid_2: stale RUNNING with partial artifacts (should block without flag, and be cleaned with flag)
    (logs_dir / "status_cid_2.RUNNING.json").write_text('{"run_status": "RUNNING"}\n', encoding="utf-8")
    (raw_dir / "traces_cid_2.partial.tsv").write_text("stale_partial\n", encoding="utf-8")
    (raw_dir / "oof_predictions_cid_2.partial.tsv").write_text("stale_oof\n", encoding="utf-8")
    (summary_dir / "summary_cid_2.json").write_text('{"stale": true}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="clean-stale-running"):
        run_gcp_vm_queue.inspect_and_prepare_queue(tasks, art_root, clean_stale_running=False)

    res = run_gcp_vm_queue.inspect_and_prepare_queue(tasks, art_root, clean_stale_running=True)
    assert res["skipped_success"] == 1
    assert res["skipped_failed"] == 1
    assert res["cleaned_stale_running"] == 1
    assert [t["config_id"] for t in res["pending_tasks"]] == ["cid_2", "cid_3"]

    assert (logs_dir / "status_cid_0.SUCCESS.json").is_file()
    assert (raw_dir / "traces_cid_0.tsv").is_file()
    assert (summary_dir / "summary_cid_0.json").is_file()
    assert (logs_dir / "status_cid_1.FAILED.json").is_file()
    assert (raw_dir / "traces_cid_1.partial.tsv").is_file()

    assert not (logs_dir / "status_cid_2.RUNNING.json").exists()
    assert not (raw_dir / "traces_cid_2.partial.tsv").exists()
    assert not (raw_dir / "oof_predictions_cid_2.partial.tsv").exists()
    assert not (summary_dir / "summary_cid_2.json").exists()


def test_queue_log_dir_confine_guard(tmp_path: Path):
    proj_root = tmp_path / "repo"
    art_root = proj_root / "confirmatory_runs" / "h1_test"
    proj_root.mkdir(parents=True, exist_ok=True)
    art_root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="queue_log_dir"):
        run_gcp_vm_queue._validate_queue_paths(
            project_root=proj_root,
            artifacts_root=art_root,
            queue_log_dir=art_root,
        )

    with pytest.raises(ValueError, match="queue_log_dir"):
        run_gcp_vm_queue._validate_queue_paths(
            project_root=proj_root,
            artifacts_root=art_root,
            queue_log_dir=art_root / "nested_logs",
        )

    with pytest.raises(ValueError, match="queue_log_dir"):
        run_gcp_vm_queue.main(
            [
                "--project-root",
                str(proj_root),
                "--artifacts-root",
                "confirmatory_runs/h1_test",
                "--queue-log-dir",
                "confirmatory_runs/h1_test/queue_logs",
            ]
        )


def test_mini_parallel_queue_end_to_end(tmp_path: Path):
    # Create an isolated temporary project root containing real scripts/ and src/ pointers or copies
    proj_root = tmp_path / "mini_repo"
    (proj_root / "configs").mkdir(parents=True, exist_ok=True)
    (proj_root / "docs" / "manifests" / "schemas").mkdir(parents=True, exist_ok=True)
    (proj_root / "data" / "radMLBench_cache").mkdir(parents=True, exist_ok=True)
    (proj_root / "scripts").mkdir(parents=True, exist_ok=True)

    # Copy confirmatory runner script so subprocess --project-root resolves scripts/ & src/
    (proj_root / "scripts" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    (proj_root / "scripts" / "run_confirmatory_experiment.py").write_bytes(
        (REPO_ROOT / "scripts" / "run_confirmatory_experiment.py").read_bytes()
    )
    # Minimal src linkage: write a tiny .pth or symlink? Better: copy src tree quickly or set PYTHONPATH;
    # run_confirmatory_experiment adds parents[1]/"src" to sys.path, so copying src/radiomics_resampling guarantees full isolation.
    import shutil

    shutil.copytree(REPO_ROOT / "src", proj_root / "src")

    contract_copy = proj_root / "configs" / "scientific_contract.yaml"
    contract_copy.write_bytes(CONTRACT_PATH.read_bytes())

    cfg = copy.deepcopy(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")))
    cfg["scientific_contract"]["sha256"] = compute_sha256(str(contract_copy))
    cfg["models"]["LR"]["grid"] = {"C": [1.0]}
    cfg["models"]["RF"]["grid"] = {"n_estimators": [10], "max_depth": [3], "min_samples_leaf": [1]}
    cfg["models"]["SVM"]["grid"] = {"C": [1.0], "gamma": ["scale"]}
    cfg["validation"].update(
        {"outer_splits": 2, "outer_repeats": 1, "inner_splits": 2, "master_seed": 42}
    )
    cfg_path = proj_root / "configs" / "confirmatory_experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rng = np.random.default_rng(77)
    feats = ["original_shape_VoxelVolume"] + [f"rad_{j:02d}" for j in range(6)]
    manifest_rows = []
    for ds_idx, (ds_id, n_pos, n_neg) in enumerate((("DS_MINI_A", 12, 24), ("DS_MINI_B", 12, 26))):
        y = np.array([0] * n_neg + [1] * n_pos, dtype=int)
        X_mat = rng.normal(0.0, 1.0, size=(len(y), len(feats)))
        X_mat[y == 1, 1:3] += 0.9 + 0.1 * ds_idx
        X_mat[:, 0] = rng.lognormal(2.0, 0.35, size=len(y))
        df_ds = pd.DataFrame(X_mat, columns=feats)
        df_ds.insert(0, "target", y)
        csv_p = proj_root / "data" / "radMLBench_cache" / f"{ds_id}.csv"
        df_ds.to_csv(csv_p, index=False, lineterminator="\n")

        sch_p = proj_root / "docs" / "manifests" / "schemas" / f"{ds_id}_features.csv"
        sch_p.write_text("feature_name\n" + "\n".join(feats) + "\n", encoding="utf-8", newline="\n")

        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN_MINI")
        row.update(
            dataset_id=ds_id,
            cohort_family=f"FAM_{ds_id}",
            n_samples=str(len(y)),
            n_subjects=str(len(y)),
            n_features=str(len(feats)),
            n_positives=str(n_pos),
            p_over_n_ratio=format(len(feats) / len(y), ".8g"),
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

    manifest_path = proj_root / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    repro = capture_reproducibility_metadata(str(proj_root))
    from radiomics_resampling.analysis.h1_provenance import FAILURE_POLICY, json_sha256

    frozen_payload = {
        "schema_version": 1,
        "dataset_ids": ["DS_MINI_A", "DS_MINI_B"],
        "failure_policy": FAILURE_POLICY,
        "calibration_mode": "CALIBRATION_FREE",
        "configuration_sha256": canonical_config_sha256(cfg),
        "manifest_sha256": compute_sha256(str(manifest_path)),
        "source_revision_sha256": json_sha256(repro),
    }
    frozen_path = proj_root / "docs" / "manifests" / "frozen_candidates.json"
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8", newline="\n")

    rc = run_gcp_vm_queue.main(
        [
            "--project-root",
            str(proj_root),
            "--artifacts-root",
            "confirmatory_runs/mini_q",
            "--queue-log-dir",
            "confirmatory_runs/mini_q_logs",
            "--run-id",
            "mini_q",
            "--attempt-id",
            "mini_attempt",
            "--workers",
            "2",
            "--task-indices",
            "0,1,2,3",
            "--python-bin",
            sys.executable,
        ]
    )
    assert rc == 0

    art_root = proj_root / "confirmatory_runs" / "mini_q"
    qlog_dir = proj_root / "confirmatory_runs" / "mini_q_logs"
    assert not (art_root / "mini_q_logs").exists()

    success_markers = sorted((art_root / "logs").glob("status_*.SUCCESS.json"))
    assert len(success_markers) == 4
    progress_lines = (qlog_dir / "queue_progress.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(progress_lines) == 4
    summary_raw = (qlog_dir / "queue_summary.json").read_text(encoding="utf-8")
    summary_data = json.loads(
        summary_raw,
        parse_constant=lambda bad: (_ for _ in ()).throw(AssertionError(f"Non-finite JSON: {bad}")),
    )
    assert summary_data["executed_tasks"] == 4
    assert summary_data["executed_success"] == 4
    assert summary_data["executed_crashed"] == 0

    preflight = run_confirmatory_experiment.run_preflight_gates(
        config_path=cfg_path,
        manifest_path=manifest_path,
        cache_dir=proj_root / "data" / "radMLBench_cache",
        frozen_candidates_path=frozen_path,
        project_root=proj_root,
        strict_release=False,
    )
    idx_res = run_confirmatory_experiment.build_execution_index(
        preflight=preflight,
        artifacts_root=art_root,
        project_root=proj_root,
        output_index_path=art_root / "execution_index.json",
        validate_provenance=False,
        strict_release=False,
    )
    assert idx_res["n_tasks"] == 288
    assert idx_res["n_success"] == 4
    assert idx_res["n_pending"] == 284

    # Re-running the same subset skips all 4 completed tasks cleanly without overwrite errors
    rc_resume = run_gcp_vm_queue.main(
        [
            "--project-root",
            str(proj_root),
            "--artifacts-root",
            "confirmatory_runs/mini_q",
            "--queue-log-dir",
            "confirmatory_runs/mini_q_logs",
            "--run-id",
            "mini_q",
            "--attempt-id",
            "mini_attempt",
            "--workers",
            "2",
            "--task-indices",
            "0,1,2,3",
            "--python-bin",
            sys.executable,
        ]
    )
    assert rc_resume == 0
    resumed_summary = json.loads((qlog_dir / "queue_summary.json").read_text(encoding="utf-8"))
    assert resumed_summary["skipped_success"] == 4
    assert resumed_summary["executed_tasks"] == 0
