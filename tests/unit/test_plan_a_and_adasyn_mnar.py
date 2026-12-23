"""Tests for Plan A (ADASYN Hamilton allocation, MNAR isolation, v5.0 contract & benchmark)."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from imblearn.over_sampling import ADASYN as ImblearnADASYN

from radiomics_resampling.analysis import (
    H1_CORE_SAMPLERS,
    aggregate_decoupled_benchmark_effects,
    h1_provenance,
    run_conditional_adasyn_analysis,
    run_h1_dataset_level_inference,
)
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    confirmatory_configuration_issues,
    load_experiment_config,
    resolve_audit_key,
)
from radiomics_resampling.preprocessing import FeatureSelector, RadiomicsPreprocessor
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.samplers.instrumented_samplers import _hamilton_allocate
from radiomics_resampling.scientific_contract import (
    contract_approval_issues,
    load_scientific_contract,
    validate_scientific_contract,
)
from radiomics_resampling.utils import GeometricResamplingError, compute_sha256
from radiomics_resampling.validation import capture_reproducibility_metadata
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER
from scripts import run_benchmark, run_confirmatory_experiment


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = REPO_ROOT / "configs" / "scientific_contract.yaml"
CONFIG_PATH = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"


def _make_collinear_radiomics_table(
    rng: np.random.Generator,
    *,
    n_neg: int,
    n_pos: int,
    n_blocks: int,
    block_size: int,
    signal_shift: float,
    within_std: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    n_samples = n_neg + n_pos
    y = np.array([0] * n_neg + [1] * n_pos, dtype=int)
    rng.shuffle(y)
    cols: dict[str, np.ndarray] = {}
    for b in range(n_blocks):
        latent = rng.normal(0.0, 1.0, size=n_samples)
        for m in range(block_size):
            vals = 0.85 * latent + rng.normal(0.0, 0.52, size=n_samples)
            if within_std != 1.0:
                vals = vals * within_std
            if b < 2:
                vals[y == 1] += signal_shift
            cols[f"rad_b{b}_f{m}"] = vals
    return pd.DataFrame(cols), y


def test_hamilton_allocation_exact_quota_and_eliminates_imblearn_mode2_bug():
    # Exact unit tests for Hamilton largest-remainder allocator
    assert np.array_equal(_hamilton_allocate(np.array([1.0, 2.0, 3.0]), 0), np.array([0, 0, 0]))
    alloc = _hamilton_allocate(np.array([0.0, 0.2, 0.2, 0.2, 0.2]), 2)
    assert int(alloc.sum()) == 2
    assert alloc[0] == 0
    assert set(np.unique(alloc[1:])).issubset({0, 1})

    alloc_tie = _hamilton_allocate(np.array([1.0, 1.0, 1.0, 1.0]), 3)
    assert int(alloc_tie.sum()) == 3
    assert np.array_equal(alloc_tie, _hamilton_allocate(np.array([1.0, 1.0, 1.0, 1.0]), 3))

    # Reproduce imblearn's Mode-2 np.rint bug (both ValueError crash and silent count drift)
    # across IR in (1.15, 1.30, 1.45) while Hamilton hits exact G every time.
    mode2_crashes = 0
    mode2_or_drift_failures = 0
    for idx, (ir, n_min) in enumerate(((1.15, 20), (1.30, 20), (1.45, 20), (1.45, 44))):
        n_maj = int(round(n_min * ir))
        G = n_maj - n_min
        rng = np.random.default_rng(700 + int(round(ir * 100)))
        X_maj = rng.normal(0.0, 1.0, size=(n_maj, 120))
        X_min = rng.normal(0.0, 1.0, size=(n_min, 120))
        X_min[:, :4] += 0.25
        X = np.vstack([X_maj, X_min])
        y = np.array([0] * n_maj + [1] * n_min, dtype=int)

        imb = ImblearnADASYN(n_neighbors=5, random_state=42)
        try:
            _, y_imb = imb.fit_resample(X, y)
            n_gen_imb = int(len(y_imb) - len(y))
            assert n_gen_imb != G, f"Expected count drift at ir={ir}, n_min={n_min}, G={G}"
            mode2_or_drift_failures += 1
        except ValueError as exc:
            assert "No samples will be generated" in str(exc)
            mode2_crashes += 1
            mode2_or_drift_failures += 1

        engine = ResamplingEngine("ADASYN", k_neighbors_default=5, random_state=42)
        X_res, y_res, metrics = engine.fit_resample(X, y)
        assert metrics["status"] == "SUCCESS"
        assert metrics["allocation_method"] == "HAMILTON_LARGEST_REMAINDER"
        assert metrics["n_synthetic_samples"] == G
        assert metrics["n_synthetic_requested"] == G
        assert metrics["n_boundary_minority"] >= 1
        assert metrics["adasyn_failure_reason"] is None
        assert len(X_res) == len(y_res) == len(y) + G
        assert int(np.sum(y_res == 1)) == int(np.sum(y_res == 0)) == n_maj

    assert mode2_crashes >= 2
    assert mode2_or_drift_failures == 4


def test_adasyn_strict_fail_closed_on_separable_fold_no_silent_fallback():
    rng = np.random.default_rng(1234)
    X_maj = rng.normal(0.0, 0.25, size=(36, 8))
    X_min = rng.normal(12.0, 0.25, size=(12, 8))
    X = np.vstack([X_maj, X_min])
    y = np.array([0] * 36 + [1] * 12, dtype=int)

    engine = ResamplingEngine("ADASYN", k_neighbors_default=5, random_state=42)
    with pytest.raises(GeometricResamplingError) as exc_info:
        engine.fit_resample(X, y)

    diag = getattr(exc_info.value, "diagnostics", {})
    assert diag["adasyn_failure_reason"] == "ZERO_MAJORITY_NEIGHBORS_SEPARABLE"
    assert diag["n_boundary_minority"] == 0
    assert diag["mean_majority_neighbor_ratio"] == pytest.approx(0.0)
    assert engine.last_hpc_metrics["status"] == "FAILED_GEOMETRIC_UNSUITABLE"
    assert engine.last_hpc_metrics["adasyn_failure_reason"] == "ZERO_MAJORITY_NEIGHBORS_SEPARABLE"

    # Balanced fold (G == 0) preserves structural_zero_resampling=True
    X_bal = rng.normal(0.0, 1.0, size=(20, 6))
    y_bal = np.array([0] * 10 + [1] * 10, dtype=int)
    X_out, y_out, bal_metrics = ResamplingEngine("ADASYN", random_state=42).fit_resample(X_bal, y_bal)
    assert len(X_out) == 20
    assert bal_metrics["n_synthetic_samples"] == 0
    assert bal_metrics["structural_zero_resampling"] is True
    assert np.array_equal(y_out, y_bal)


def test_decoupled_aggregation_recovers_adasyn_failed_datasets_into_core3_and_flexible_n():
    rng = np.random.default_rng(2026)
    rows = []
    for ds_idx in range(12):
        ds_id = f"D{ds_idx:02d}"
        adasyn_failed = ds_idx >= 8
        for sampler in ("SMOTE", "ROS", "RUS", "ADASYN"):
            for selector in ("ANOVA", "ELASTICNET"):
                for k_val in (2, 8):
                    if sampler == "ADASYN" and adasyn_failed and selector == "ANOVA" and k_val == 2:
                        rows.append(
                            {
                                "dataset_id": ds_id,
                                "cohort_family": f"FAM_{ds_idx:02d}",
                                "sampler": sampler,
                                "selector": selector,
                                "k": k_val,
                                "classifier": "LR",
                                "Delta_AUPRC": np.nan,
                                "status": "FAILED",
                                "experimental_unit": "dataset",
                            }
                        )
                    else:
                        rows.append(
                            {
                                "dataset_id": ds_id,
                                "cohort_family": f"FAM_{ds_idx:02d}",
                                "sampler": sampler,
                                "selector": selector,
                                "k": k_val,
                                "classifier": "LR",
                                "Delta_AUPRC": float(rng.normal(0.01, 0.02)),
                                "status": "SUCCESS",
                                "experimental_unit": "dataset",
                            }
                        )
    df = pd.DataFrame(rows)
    decoupled = aggregate_decoupled_benchmark_effects(
        df,
        core_samplers=H1_CORE_SAMPLERS,
        secondary_samplers=("ADASYN",),
        selectors=("ANOVA", "ELASTICNET"),
        k_values=(2, 8),
        classifiers=("LR",),
    )
    assert len(decoupled["core_completed_dataset_ids"]) == 12
    assert len(decoupled["secondary_completed_dataset_ids"]["ADASYN"]) == 8
    assert decoupled["secondary_failed_dataset_ids"]["ADASYN"] == ["D08", "D09", "D10", "D11"]
    assert len(decoupled["all_samplers_completed_dataset_ids"]) == 8

    core_inf = run_h1_dataset_level_inference(
        decoupled["core_sampler_effects"],
        samplers=H1_CORE_SAMPLERS,
        design_size=None,
        bootstrap_draws=999,
        seed=42,
    )
    assert core_inf["n_datasets"] == 12
    assert np.isfinite(core_inf["global"]["estimate"])
    for s_name in H1_CORE_SAMPLERS:
        assert np.isfinite(core_inf["per_sampler"][s_name]["estimate"])
        assert len(core_inf["per_sampler"][s_name]["bootstrap_ci"]) == 2

    cond_adasyn = run_conditional_adasyn_analysis(
        decoupled["secondary_sampler_effects"]["ADASYN"],
        total_eligible_datasets=12,
        bootstrap_draws=999,
        seed=42,
    )
    assert cond_adasyn["status"] == "EVALUATED"
    assert cond_adasyn["role"] == "CONDITIONAL_APPLICABLE_SUBSET_ONLY"
    assert cond_adasyn["n_completed_adasyn"] == 8
    assert cond_adasyn["n_total_eligible"] == 12

    insufficient_1 = run_conditional_adasyn_analysis(
        decoupled["secondary_sampler_effects"]["ADASYN"].iloc[:1],
        total_eligible_datasets=12,
        bootstrap_draws=999,
    )
    assert insufficient_1["status"] == "INSUFFICIENT_APPLICABLE_DATASETS"
    insufficient_0 = run_conditional_adasyn_analysis(
        decoupled["secondary_sampler_effects"]["ADASYN"].iloc[:0],
        total_eligible_datasets=12,
        bootstrap_draws=999,
    )
    assert insufficient_0["status"] == "INSUFFICIENT_APPLICABLE_DATASETS"


def test_load_decoupled_h1_provenance_recovers_core3_when_adasyn_fails(tmp_path):
    loaded_cfg = copy.deepcopy(load_experiment_config(str(CONFIG_PATH)))
    loaded_cfg["search_space"]["selectors"] = ["ANOVA"]
    loaded_cfg["search_space"]["k_values"] = [4]
    loaded_cfg["models"]["LR"]["grid"] = {"C": [1.0]}
    loaded_cfg["models"]["RF"]["inclusion"] = "EXCLUDED"
    loaded_cfg["models"]["SVM"]["inclusion"] = "EXCLUDED"
    loaded_cfg["validation"].update(
        {"outer_splits": 2, "outer_repeats": 1, "inner_splits": 2, "master_seed": 42}
    )

    contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    contract_out = tmp_path / "configs" / "scientific_contract.yaml"
    contract_out.parent.mkdir(parents=True, exist_ok=True)
    contract_out.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8", newline="\n")
    loaded_cfg["scientific_contract"]["sha256"] = compute_sha256(str(contract_out))
    cfg_path = tmp_path / "configs" / "confirmatory_experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(loaded_cfg, sort_keys=False), encoding="utf-8", newline="\n")

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "docs" / "manifests" / "feature_schemas"
    data_dir.mkdir(parents=True, exist_ok=True)
    schema_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(909)
    feature_names = [f"rad_{j:02d}" for j in range(10)]
    manifest_rows = []
    for ds_idx, ds_id in enumerate(("DS_000", "DS_001")):
        n_patients = 24
        y = np.repeat(np.array([0] * 18 + [1] * 6, dtype=int), 2)
        pids = np.repeat([f"{ds_id}_P{p:02d}" for p in range(n_patients)], 2)
        if ds_idx == 0:
            X_mat = rng.normal(0.0, 0.15, size=(len(y), len(feature_names)))
            X_mat[y == 1] += 8.0
        else:
            X_mat = rng.normal(0.0, 1.0, size=(len(y), len(feature_names)))
            X_mat[y == 1, :3] += 0.7
        df_ds = pd.DataFrame(X_mat, columns=feature_names)
        df_ds.insert(0, "patient_id", pids)
        df_ds.insert(1, "target", y)
        csv_path = data_dir / f"{ds_id}.csv"
        df_ds.to_csv(csv_path, index=False, lineterminator="\n")
        ds_sha = compute_sha256(str(csv_path))

        sch_path = schema_dir / f"{ds_id}.features.csv"
        sch_path.write_text("feature_name\n" + "\n".join(feature_names) + "\n", encoding="utf-8")
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN_DECOUPLED_PROV")
        row.update(
            dataset_id=ds_id,
            cohort_family=f"FAM_{ds_idx:02d}",
            feature_extraction_family="SYN_RAD",
            n_samples=str(len(y)),
            n_subjects=str(n_patients),
            n_features=str(len(feature_names)),
            n_positives=str(int(np.sum(y == 1))),
            p_over_n_ratio=format(len(feature_names) / len(y), ".12g"),
            imbalance_ratio="3",
            patient_id_column="patient_id",
            requires_group_kfold="TRUE",
            phase="confirmatory",
            sha256_checksum=ds_sha,
            status="READY",
            target_column="target",
            expected_file_path=f"{ds_id}.csv",
            feature_schema_path=f"feature_schemas/{ds_id}.features.csv",
            feature_schema_sha256=compute_sha256(str(sch_path)),
            overlap_status="NOT_APPLICABLE",
            linkage_artifact_path="NOT_APPLICABLE",
            linkage_artifact_sha256="NOT_APPLICABLE",
            linkage_algorithm_version="NOT_APPLICABLE",
            linkage_approval_status="NOT_APPLICABLE",
            linkage_approver_role="NOT_APPLICABLE",
            artifact_status="PRESENT_VERIFIED",
        )
        manifest_rows.append(row)

    manifest_path = tmp_path / "docs" / "manifests" / "dataset_sampling_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerows(manifest_rows)

    config_sha = canonical_config_sha256(loaded_cfg)
    manifest_sha = compute_sha256(str(manifest_path))
    repro = capture_reproducibility_metadata(str(tmp_path))
    frozen_payload = {
        "schema_version": 1,
        "dataset_ids": ["DS_000", "DS_001"],
        "failure_policy": h1_provenance.FAILURE_POLICY,
        "calibration_mode": "CALIBRATION_FREE",
        "configuration_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "source_revision_sha256": h1_provenance.json_sha256(repro),
    }
    frozen_path = tmp_path / "governance" / "frozen_candidates.json"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")

    preflight = {
        "project_root": tmp_path,
        "config": loaded_cfg,
        "config_sha256": config_sha,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "cache_dir": data_dir,
        "frozen_candidates_path": frozen_path,
        "frozen_candidates_sha256": compute_sha256(str(frozen_path)),
        "frozen_candidates": frozen_payload,
        "source_revision": repro,
        "source_revision_sha256": frozen_payload["source_revision_sha256"],
        "pseudonym_key": resolve_audit_key(loaded_cfg),
        "linkage_key": resolve_audit_key(loaded_cfg),
        "calibration_mode": "CALIBRATION_FREE",
    }

    artifacts_root = tmp_path / "artifacts"
    tasks = run_confirmatory_experiment.build_task_grid(loaded_cfg, frozen_payload)
    assert len(tasks) == 8
    for task in tasks:
        run_confirmatory_experiment.execute_context_task(
            task=task,
            preflight=preflight,
            artifacts_root=artifacts_root,
            run_id="decoupled_real_run",
        )

    index_path = artifacts_root / "execution_index.json"
    idx_summary = run_confirmatory_experiment.build_execution_index(
        preflight=preflight,
        artifacts_root=artifacts_root,
        project_root=tmp_path,
        output_index_path=index_path,
        validate_provenance=True,
        strict_release=False,
    )
    assert idx_summary["selected_dataset_ids"] == ["DS_000", "DS_001"]

    prov = h1_provenance.load_decoupled_h1_provenance(
        frozen_path,
        index_path,
        config=loaded_cfg,
        manifest_path=manifest_path,
        cache_dir=data_dir,
        project_root=tmp_path,
        expected_source_revision=None,
        require_strict_governance=False,
    )
    assert prov.core_selected_dataset_ids == ("DS_000", "DS_001")
    assert prov.core_failed_dataset_ids == ()
    assert prov.secondary_completed_dataset_ids["ADASYN"] == ("DS_001",)
    assert prov.secondary_failed_dataset_ids["ADASYN"] == ("DS_000",)
    assert len(prov.failure_records) >= 1


def test_v5_pragmatic_contract_and_config_zero_deadlocks():
    contract = load_scientific_contract(CONTRACT_PATH)
    config = load_experiment_config(str(CONFIG_PATH))
    assert contract["contract_version"] == "6.0"
    assert config["protocol_version"] == "6.0"
    assert validate_scientific_contract(contract) == []
    assert contract_approval_issues(contract) == []
    assert confirmatory_configuration_issues(config, str(REPO_ROOT)) == []
    assert config["scientific_contract"]["sha256"] == hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()

    strict_issues = confirmatory_configuration_issues(config, str(REPO_ROOT), strict_release=True)
    assert any("governance" in i for i in strict_issues)
    assert any("privacy.key_id" in i for i in strict_issues)
    assert any("reproducibility.dependency_lock" in i for i in strict_issues)


def test_run_benchmark_end_to_end_pragmatic_with_adasyn_mnar_isolation(tmp_path):
    csv_dir = tmp_path / "csv_datasets"
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "benchmark_out"

    rng = np.random.default_rng(5150)
    specs = [
        ("DS_mod_0", 0.40, 1.0),
        ("DS_mod_1", 0.50, 1.0),
        ("DS_sep_0", 8.0, 0.15),
        ("DS_sep_1", 8.5, 0.15),
    ]
    for name, shift, wstd in specs:
        X_df, y = _make_collinear_radiomics_table(
            rng,
            n_neg=45,
            n_pos=15,
            n_blocks=5,
            block_size=4,
            signal_shift=shift,
            within_std=wstd,
        )
        df_out = X_df.copy()
        df_out.insert(0, "target", y)
        df_out.insert(1, "cohort_family", f"FAM_{name}")
        df_out.to_csv(csv_dir / f"{name}.csv", index=False, lineterminator="\n")

    rc = run_benchmark.main(
        [
            "--config",
            str(CONFIG_PATH),
            "--project-root",
            str(REPO_ROOT),
            "--datasets-dir",
            str(csv_dir),
            "--output-dir",
            str(out_dir),
            "--selectors",
            "ANOVA",
            "ELASTICNET",
            "--k-values",
            "2",
            "8",
            "--samplers",
            "SMOTE",
            "ROS",
            "RUS",
            "ADASYN",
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
            "--workers",
            "1",
            "--min-minority-count",
            "6",
            "--min-imbalance-ratio",
            "1.5",
        ]
    )
    assert rc == 0
    assert (out_dir / "benchmark_analysis.json").is_file()
    assert (out_dir / "BENCHMARK_REPORT.md").is_file()
    assert (out_dir / "context_effects.tsv").is_file()
    assert (out_dir / "all_traces.tsv").is_file()

    analysis = json.loads((out_dir / "benchmark_analysis.json").read_text(encoding="utf-8"))
    comp = analysis["completion_summary"]
    assert comp["n_eligible_datasets"] == 4
    assert comp["core_completed_datasets"] == 4
    assert comp["secondary_failed_counts"]["ADASYN"] == 2
    assert comp["total_warnings"] == 0
    assert analysis["core_h1_inference"]["n_datasets"] == 4
    assert analysis["adasyn_mnar_attrition_audit"]["mnar_risk_flagged"] is True
    assert analysis["effective_k_parity_audit"]["parity_pass"] is True

    effects_df = pd.read_csv(out_dir / "context_effects.tsv", sep="\t")
    adasyn_fails = effects_df.loc[(effects_df["sampler"] == "ADASYN") & (effects_df["status"] != "SUCCESS")]
    assert len(adasyn_fails) >= 2
    assert "ZERO_MAJORITY_NEIGHBORS_SEPARABLE" in set(adasyn_fails["adasyn_failure_reason"].dropna().astype(str))


def test_elasticnet_alpha_continuation_preserves_effective_k_parity_on_separable_cohort():
    rng = np.random.default_rng(42_016)
    n_total, n_pos = 136, 34
    y = np.array([0] * (n_total - n_pos) + [1] * n_pos, dtype=int)
    rng.shuffle(y)
    cols = {}
    for b in range(10):
        latent = rng.normal(0.0, 1.0, size=n_total)
        for m in range(10):
            val = 0.85 * latent + rng.normal(0.0, 0.52, size=n_total)
            if b == 0 and m < 8:
                val = val + y * 4.0
            cols[f"rad_b{b:02d}_f{m}"] = val
    X_df = pd.DataFrame(cols)
    Xp = RadiomicsPreprocessor().fit_transform(X_df, y)
    X_rus, y_rus, _ = ResamplingEngine("RUS", random_state=42).fit_resample(Xp, y)

    for tag, X_u, y_u in (("E1", Xp, y), ("E2_RUS", X_rus, y_rus)):
        sel = FeatureSelector("ELASTICNET", k=32, random_state=42, l1_ratio=0.5).fit(X_u, y_u)
        selected = sel.get_selected_indices()
        assert sel.effective_k_ == 32, f"{tag} truncated to {sel.effective_k_}"
        assert len(selected) == 32
        assert sel.penalized_converged_ is True
        assert sel.penalized_max_kkt_residual_ is not None and sel.penalized_max_kkt_residual_ <= 1e-6
        coefs = np.abs(sel.selector_.coef_.ravel())
        assert all(coefs[j] > 1e-12 for j in selected)
        assert sel.fallback_used_ is True
        assert sel.fallback_l1_ratio_ is not None and 0.0 < sel.fallback_l1_ratio_ < 0.5

        perm = np.random.default_rng(777).permutation(X_u.shape[1])
        sel_p = FeatureSelector("ELASTICNET", k=32, random_state=42, l1_ratio=0.5).fit(
            X_u[:, perm], y_u
        )
        assert sorted(perm[sel_p.get_selected_indices()].tolist()) == selected

