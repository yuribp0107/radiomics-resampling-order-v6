"""Confirmatory H1 experiment orchestrator, preflight gates, and index consolidator."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from radiomics_resampling.analysis.confirmatory import H1_SAMPLERS
from radiomics_resampling.analysis.h1_provenance import (
    FAILURE_POLICY,
    json_sha256,
    load_decoupled_h1_provenance,
    load_h1_provenance,
    source_revision_sha256,
)
from radiomics_resampling.calibration import apply_prior_shift_calibration
from radiomics_resampling.configuration import (
    ConfigurationFreezeError,
    canonical_config_sha256,
    get_model_grid,
    load_experiment_config,
    require_confirmatory_configuration,
    require_distinct_runtime_keys,
    resolve_audit_key,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    SecondaryCalibrationOOFAggregator,
    audit_radiomics_table_diagnostics,
    compute_oof_bootstrap_cis,
    compute_paired_oof_bootstrap_delta,
    evaluate_volume_baseline_and_confounding,
)
from radiomics_resampling.loaders import DatasetLoader, canonicalize_minority_target
from radiomics_resampling.preprocessing import (
    compute_fold_selection_stability,
    compute_jaccard_similarity,
)
from radiomics_resampling.privacy import (
    assert_secret_absent_from_files,
    assert_secret_not_serialized,
    key_metadata,
)
from radiomics_resampling.scientific_contract import (
    H1_COMPLETE_DATASET_COUNT,
    H1_MIN_COMPLETE_DATASETS,
    PairingSignature,
    RouteSpecification,
    assert_e1_e2_order_only,
    assert_exact_pairing,
    assert_order_sampler_eligible,
    assert_r0_weighting_only,
)
from radiomics_resampling.training import (
    RouteAwareNestedEstimator,
    STAGE_INNER_SPLIT,
    build_inner_splits,
    derive_hierarchical_seed,
)
from radiomics_resampling.utils import GeometricResamplingError, compute_sha256
from radiomics_resampling.validation import (
    capture_reproducibility_metadata,
    capture_source_revision,
    require_active_environment,
)
from radiomics_resampling.validation.environment import runtime_environment_metadata
from radiomics_resampling.validation.manifest import require_valid_manifest

ROUTES = ("R0_NONE", "R0_CW", "E1", "E2")
SAMPLER_POOLED_FAMILY = {
    "SMOTE": "SYNTHETIC_GEOMETRIC",
    "ADASYN": "SYNTHETIC_GEOMETRIC",
    "ROS": "RANDOM_OVERSAMPLING",
    "RUS": "UNDERSAMPLING",
}


class ConfirmatoryRunnerError(RuntimeError):
    """Raised when confirmatory preflight gates or atomic emission invariants fail."""


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _atomic_write_tsv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_text(path, frame.to_csv(sep="\t", index=False, lineterminator="\n"))


def _read_json(path: Path, label: str) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfirmatoryRunnerError(f"{label} ilegible: {path}") from exc
    if not isinstance(payload, dict):
        raise ConfirmatoryRunnerError(f"{label} debe ser un objeto JSON: {path}")
    return payload


def _confirmatory_config_id(
    dataset_id: str,
    selector: str,
    k: int,
    sampler: str,
    classifier: str,
    design: Mapping[str, int],
) -> str:
    return (
        f"confirmatory_{dataset_id}_{selector}_k{k}_{sampler}_{classifier}_"
        f"seed{design['master_seed']}_cv{design['outer_splits']}x{design['outer_repeats']}_"
        f"inner{design['inner_splits']}"
    )


def run_preflight_gates(
    *,
    config_path: Path,
    manifest_path: Path,
    cache_dir: Path,
    frozen_candidates_path: Path,
    project_root: Path,
    strict_release: bool = False,
) -> Dict[str, Any]:
    """Enforce scientific, manifest, and freeze gates (pragmatic by default, full release lock with strict_release=True)."""
    root = Path(project_root).resolve()
    config = load_experiment_config(str(config_path))
    require_confirmatory_configuration(config, str(root), strict_release=strict_release)
    repro = config.get("reproducibility", {})
    strict_env = strict_release or bool(repro.get("require_active_environment_match", False))
    env_report = (
        require_active_environment(config, str(root))
        if strict_env
        else runtime_environment_metadata(config, str(root))
    )
    min_minority_cfg = config.get("eligibility", {}).get("min_minority_count")
    min_ir_cfg = config.get("eligibility", {}).get("min_imbalance_ratio")
    min_ds = int(config.get("inference", {}).get("min_complete_datasets", H1_MIN_COMPLETE_DATASETS))
    manifest_report = require_valid_manifest(
        str(manifest_path),
        str(cache_dir),
        mode="confirmatory",
        min_minority_count=min_minority_cfg,
        min_imbalance_ratio=min_ir_cfg,
        min_datasets=min_ds,
    )
    governance = config["governance"]
    pragmatic_gov = (
        not strict_release
        and governance.get("mode") == "CODE_PINNED_GITHUB_REPRODUCIBILITY"
        and str(governance.get("approval_record_path", "")).strip() == "NOT_REQUIRED_PRAGMATIC_MODE"
    )
    strict_git = (
        strict_release
        or not pragmatic_gov
        or bool(repro.get("require_clean_git_revision", False))
        or bool(repro.get("require_release_tag", False))
    )
    if strict_git:
        source_revision = capture_source_revision(
            str(root),
            require_clean=bool(strict_release or not pragmatic_gov or repro.get("require_clean_git_revision", True)),
            require_tag=bool(strict_release or not pragmatic_gov or repro.get("require_release_tag", True)),
            required_tracked_paths=repro.get("required_tracked_paths", []),
        )
        revision_sha = source_revision_sha256(source_revision)
    else:
        source_revision = capture_reproducibility_metadata(str(root))
        revision_sha = (
            source_revision_sha256(source_revision)
            if source_revision.get("git_available")
            and source_revision.get("git_worktree_status") == "CLEAN"
            and bool(source_revision.get("git_tags_at_head"))
            else json_sha256(source_revision)
        )
    pseudonym_key, linkage_key = require_distinct_runtime_keys(
        config, strict_release=strict_release
    )

    frozen_path = Path(frozen_candidates_path).resolve()
    frozen = _read_json(frozen_path, "frozen_candidates")
    config_sha = canonical_config_sha256(config)
    manifest_sha = compute_sha256(str(manifest_path))

    if frozen.get("schema_version") != 1:
        raise ConfirmatoryRunnerError("frozen_candidates.schema_version debe ser 1.")
    for field, expected in (
        ("configuration_sha256", config_sha),
        ("manifest_sha256", manifest_sha),
    ):
        if frozen.get(field) != expected:
            raise ConfirmatoryRunnerError(f"frozen_candidates.{field} no coincide con los artefactos activos.")
    if strict_git and frozen.get("source_revision_sha256") != revision_sha:
        raise ConfirmatoryRunnerError("frozen_candidates.source_revision_sha256 no coincide con los artefactos activos.")
    if frozen.get("failure_policy") != FAILURE_POLICY or config.get("failure_policy") != FAILURE_POLICY:
        raise ConfirmatoryRunnerError("frozen_candidates.failure_policy contradice el protocolo.")

    dataset_ids = frozen.get("dataset_ids")
    if (
        not isinstance(dataset_ids, list)
        or not all(isinstance(ds, str) and ds.strip() == ds and ds for ds in dataset_ids)
        or len(dataset_ids) != len(set(dataset_ids))
        or len(dataset_ids) < min_ds
    ):
        raise ConfirmatoryRunnerError(f"frozen_candidates.dataset_ids inválido o incompleto (<{min_ds}).")
    if set(dataset_ids) != set(manifest_report.eligible_confirmatory_ids):
        raise ConfirmatoryRunnerError(
            "frozen_candidates.dataset_ids no coincide con el marco confirmatorio elegible."
        )

    calibration_mode = str(config.get("calibration", {}).get("mode", ""))
    if (
        calibration_mode != "CALIBRATION_FREE"
        or config["calibration"].get("enabled") is not False
        or frozen.get("calibration_mode") != "CALIBRATION_FREE"
    ):
        raise ConfirmatoryRunnerError("calibration_mode=CALIBRATION_FREE ausente o no aprobado.")

    if not pragmatic_gov:
        approval_rel = Path(str(governance["approval_record_path"]))
        approval_path = (root / approval_rel).resolve()
        if (
            approval_rel.is_absolute()
            or ".." in approval_rel.parts
            or root not in approval_path.parents
            or not approval_path.is_file()
        ):
            raise ConfirmatoryRunnerError("approval_record_path no está confinado o no existe.")
        if approval_path == frozen_path:
            raise ConfirmatoryRunnerError("El freeze no puede auto-aprobarse.")
        if compute_sha256(str(approval_path)) != str(governance["approval_record_sha256"]).lower():
            raise ConfirmatoryRunnerError("approval_record_sha256 no coincide.")
        approval = _read_json(approval_path, "approval_record").get("h1_freeze", {})
        if not isinstance(approval, Mapping) or approval.get("status") != "APPROVED":
            raise ConfirmatoryRunnerError("h1_freeze no está APPROVED en approval_record.")
        if (
            approval.get("schema_version") != 1
            or approval.get("approver_roles") != governance.get("approver_roles")
            or approval.get("approved_at_utc") != governance.get("approved_at_utc")
        ):
            raise ConfirmatoryRunnerError("Los metadatos de aprobación h1_freeze no coinciden con governance.")
        if approval.get("calibration_mode") != "CALIBRATION_FREE":
            raise ConfirmatoryRunnerError("calibration_mode=CALIBRATION_FREE no coincide en approval_record.")
        selection = {
            "schema_version": 1,
            "dataset_ids": dataset_ids,
            "failure_policy": frozen["failure_policy"],
            "calibration_mode": calibration_mode,
        }
        if approval.get("selection_sha256") != json_sha256(selection):
            raise ConfirmatoryRunnerError("frozen_candidates viola selection_sha256 aprobado.")

    return {
        "project_root": root,
        "config": config,
        "config_sha256": config_sha,
        "manifest_path": Path(manifest_path).resolve(),
        "manifest_sha256": manifest_sha,
        "cache_dir": Path(cache_dir).resolve(),
        "frozen_candidates_path": frozen_path,
        "frozen_candidates_sha256": compute_sha256(str(frozen_path)),
        "frozen_candidates": frozen,
        "source_revision": source_revision,
        "source_revision_sha256": revision_sha,
        "environment_report": env_report,
        "manifest_report": manifest_report,
        "pseudonym_key": pseudonym_key,
        "linkage_key": linkage_key,
        "calibration_mode": calibration_mode,
    }


def build_task_grid(
    config: Mapping[str, Any],
    frozen_candidates: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Build the deterministic H1 task grid in frozen dataset order."""
    design = {
        key: int(config["validation"][key])
        for key in ("outer_splits", "outer_repeats", "inner_splits", "master_seed")
    }
    search = config["search_space"]
    selectors = tuple(str(s).upper() for s in search["selectors"])
    k_values = tuple(int(k) for k in search["k_values"])
    included_classifiers = tuple(
        name
        for name, spec in config["models"].items()
        if isinstance(spec, Mapping) and spec.get("inclusion") == "INCLUDED"
    )
    tasks: List[Dict[str, Any]] = []
    for task_index, (dataset_id, sampler, selector, k_val, classifier) in enumerate(
        itertools.product(
            frozen_candidates["dataset_ids"],
            H1_SAMPLERS,
            selectors,
            k_values,
            included_classifiers,
        )
    ):
        assert_order_sampler_eligible(sampler, SAMPLER_POOLED_FAMILY[sampler])
        context = {
            "sampler": sampler,
            "selector": selector,
            "k": int(k_val),
            "classifier": classifier,
        }
        config_id = _confirmatory_config_id(
            dataset_id, selector, int(k_val), sampler, classifier, design
        )
        tasks.append(
            {
                "task_index": task_index,
                "dataset_id": dataset_id,
                "context": context,
                "config_id": config_id,
            }
        )
    return tasks


def _outer_split_hash(
    outer_splits_list: Sequence[tuple[int, int, np.ndarray, np.ndarray]]
) -> str:
    payload = [
        {
            "repeat": int(r),
            "fold": int(f),
            "train": tr.tolist(),
            "test": te.tolist(),
        }
        for r, f, tr, te in outer_splits_list
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _normalize_run_id(run_id: Optional[str], config_sha256: str) -> str:
    candidate = run_id.strip() if isinstance(run_id, str) and run_id.strip() else f"conf_{config_sha256[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate):
        raise ConfirmatoryRunnerError(f"run_id inválido: {candidate!r}")
    return candidate


def execute_context_task(
    *,
    task: Mapping[str, Any],
    preflight: Mapping[str, Any],
    artifacts_root: Path,
    run_id: Optional[str] = None,
    attempt_id: str = "attempt-1",
    slurm_job_id: Optional[str] = None,
    slurm_array_job_id: Optional[str] = None,
    slurm_array_task_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one atomic four-route confirmatory task with fail-closed artifact emission."""
    config = preflight["config"]
    config_sha = preflight["config_sha256"]
    manifest_sha = preflight["manifest_sha256"]
    dep_lock_sha = str(config.get("reproducibility", {}).get("dependency_lock_sha256") or "NO_LOCK")
    source_rev = preflight["source_revision"]
    pseudonym_key = preflight["pseudonym_key"]
    key_id = str(config["privacy"]["key_id"])
    privacy_meta = key_metadata(key_id, pseudonym_key)

    dataset_id = str(task["dataset_id"])
    context = dict(task["context"])
    selector = str(context["selector"]).upper()
    k_val = int(context["k"])
    sampler = str(context["sampler"]).upper()
    classifier = str(context["classifier"]).upper()
    assert_order_sampler_eligible(sampler, SAMPLER_POOLED_FAMILY[sampler])

    design = {
        key: int(config["validation"][key])
        for key in ("outer_splits", "outer_repeats", "inner_splits", "master_seed")
    }
    config_id = str(task["config_id"])
    expected_cid = _confirmatory_config_id(
        dataset_id, selector, k_val, sampler, classifier, design
    )
    if config_id != expected_cid:
        raise ConfirmatoryRunnerError(f"config_id inconsistente: {config_id} != {expected_cid}")

    resolved_run_id = _normalize_run_id(run_id, config_sha)
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        raise ConfirmatoryRunnerError("attempt_id no puede estar vacío.")

    root = Path(artifacts_root).resolve()
    logs_dir = root / "logs"
    summary_dir = root / "summary"
    raw_dir = root / "raw"
    for directory in (logs_dir, summary_dir, raw_dir):
        directory.mkdir(parents=True, exist_ok=True)

    running_path = logs_dir / f"status_{config_id}.RUNNING.json"
    success_path = logs_dir / f"status_{config_id}.SUCCESS.json"
    failed_path = logs_dir / f"status_{config_id}.FAILED.json"
    if success_path.exists() or failed_path.exists() or running_path.exists():
        raise FileExistsError(
            f"Overwrite prohibido: ya existe marcador de estado para {config_id} en {logs_dir}."
        )

    loader = DatasetLoader(
        manifest_path=str(preflight["manifest_path"]),
        cache_dir=str(preflight["cache_dir"]),
    )
    meta = loader.get_dataset_metadata(dataset_id)
    dataset_sha = str(meta["sha256_checksum"]).lower()
    cohort_family = str(meta["cohort_family"]).strip()

    base_identity = {
        "configuration_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "config_id": config_id,
        "run_id": resolved_run_id,
        "attempt_id": attempt_id,
        "dataset_id": dataset_id,
        "study_phase": "confirmatory",
        "dataset_sha256": dataset_sha,
        "dependency_lock_sha256": dep_lock_sha,
        "execution_scope": "CONFIRMATORY",
        "configuration_status": "APPROVED",
    }
    _atomic_write_json(
        running_path,
        {
            **base_identity,
            "run_status": "RUNNING",
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": slurm_array_job_id,
            "slurm_array_task_id": slurm_array_task_id,
        },
    )

    failure_stage = "OUTER_SPLIT"
    trace_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []
    oof_columns = [
        "run_id",
        "configuration_sha256",
        "manifest_sha256",
        "dataset_sha256",
        "dependency_lock_sha256",
        "dataset_id",
        "sampler_bundle",
        "route",
        "repeat",
        "outer_fold",
        "sample_id",
        "group_surrogate",
        "y_true",
        "raw_prediction",
        "raw_prob",
        "prior_shift_prob",
    ]
    partial_traces_path = raw_dir / f"traces_{config_id}.partial.tsv"
    partial_oof_path = raw_dir / f"oof_predictions_{config_id}.partial.tsv"

    try:
        X, y, groups = loader.load_dataset(dataset_id)
        y, target_polarity = canonicalize_minority_target(y)
        sample_ids, group_surrogates = DatasetLoader.make_audit_surrogates(
            dataset_id, dataset_sha, len(y), groups, pseudonym_key
        )
        outer_splits_list = list(
            DatasetLoader.get_outer_cv_splits(
                X,
                y,
                groups=groups,
                n_splits=design["outer_splits"],
                n_repeats=design["outer_repeats"],
                random_state=design["master_seed"],
                dataset_id=dataset_id,
            )
        )
        outer_hash = _outer_split_hash(outer_splits_list)

        failure_stage = "FOUR_ROUTE_OUTER_FOLDS"
        param_grid = get_model_grid(config, classifier)
        k_neighbors_default = int(config["search_space"].get("k_neighbors_default", 5))
        elasticnet_l1_ratio = float(config["search_space"].get("elasticnet_l1_ratio", 0.5))
        mi_n_bins = int(config["search_space"].get("mi_n_bins", 5))
        mi_miller_madow = bool(config["search_space"].get("mi_miller_madow", True))
        const_policy = str(config["preprocessing"]["constant_feature_policy"])
        nzv_policy = str(config["preprocessing"]["near_zero_variance_policy"])

        aggregator = ConcatenatedOOFAggregator(
            n_repeats=design["outer_repeats"],
            n_samples=len(y),
            routes=ROUTES,
        )
        cal_aggregator: Optional[SecondaryCalibrationOOFAggregator] = None
        calibration_applicable: Optional[bool] = None

        failed_fold_error: Optional[Exception] = None
        failed_fold_count = 0
        selected_folds_by_route: Dict[str, List[List[int]]] = {r: [] for r in ROUTES}
        pipeline_ms_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        resample_ms_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        pi_train_effective_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        outer_train_auprc_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        outer_train_roc_auc_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_auprcs_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_roc_aucs_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_nogueira_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_jaccard_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        predict_ms_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_prep_total_ms_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        inner_search_total_ms_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
        per_fold_best_params: List[Dict[str, Any]] = []
        jaccards_e1_e2: List[float] = []
        repeat_fold_assign: Dict[int, tuple[int, ...]] = {}
        for r_idx in range(design["outer_repeats"]):
            fold_vec = [0] * len(y)
            for rr, ff, _, te in outer_splits_list:
                if rr == r_idx:
                    for idx_val in te:
                        fold_vec[int(idx_val)] = int(ff)
            repeat_fold_assign[r_idx] = tuple(fold_vec)

        for repeat, fold, train_idx, test_idx in outer_splits_list:
            fold_seed = derive_hierarchical_seed(
                design["master_seed"],
                dataset_id=dataset_id,
                repeat=int(repeat),
                outer_fold=int(fold),
                stage=STAGE_INNER_SPLIT,
            )
            base_trace = {
                "run_id": resolved_run_id,
                "configuration_sha256": config_sha,
                "manifest_sha256": manifest_sha,
                "dataset_sha256": dataset_sha,
                "dependency_lock_sha256": dep_lock_sha,
                **context,
                "dataset": dataset_id,
                "study_phase": "confirmatory",
                "cohort_family": cohort_family,
                "repeat": int(repeat),
                "fold": int(fold),
                "fold_seed": int(fold_seed),
                "requested_k": k_val,
            }
            if failed_fold_error is not None:
                trace_rows.append(
                    {
                        **base_trace,
                        "bundle_status": "SKIPPED_AFTER_FAILURE",
                        **{f"status_{r.lower()}": "SKIPPED_AFTER_FAILURE" for r in ROUTES},
                        "jaccard_e1_e2": "",
                        **{f"selected_{r.lower()}": "[]" for r in ROUTES},
                        **{f"effective_k_{r.lower()}": "" for r in ROUTES},
                        **{f"n_nonzero_candidates_{r.lower()}": "" for r in ROUTES},
                        **{f"penalized_converged_{r.lower()}": "" for r in ROUTES},
                        **{f"l1_ratio_used_{r.lower()}": "" for r in ROUTES},
                        **{f"mi_n_bins_used_{r.lower()}": "" for r in ROUTES},
                        "adasyn_failure_reason": "",
                        "n_boundary_minority_e1": "",
                        "n_boundary_minority_e2": "",
                        "mean_majority_neighbor_ratio_e1": "",
                        "mean_majority_neighbor_ratio_e2": "",
                        "structural_zero_resampling_e1": "",
                        "structural_zero_resampling_e2": "",
                        **{f"pipeline_duration_ms_{r.lower()}": "" for r in ROUTES},
                        "resample_duration_ms_e1": "",
                        "resample_duration_ms_e2": "",
                        "error_summary": "Skipped after prior fold failure",
                    }
                )
                continue

            route_statuses = {r: "NOT_STARTED" for r in ROUTES}
            fitted_by_route: Dict[str, RouteAwareNestedEstimator] = {}
            fold_duration_ms: Dict[str, float] = {}
            fold_resample_ms: Dict[str, float] = {}
            fold_oof_rows: List[Dict[str, Any]] = []
            fold_exc: Optional[Exception] = None

            try:
                inner_splits = build_inner_splits(
                    y[train_idx],
                    groups[train_idx] if groups is not None else None,
                    n_splits=design["inner_splits"],
                    random_state=design["master_seed"],
                    dataset_id=dataset_id,
                    repeat=int(repeat),
                    outer_fold=int(fold),
                )
                route_specs: Dict[str, RouteSpecification] = {}
                for route in ROUTES:
                    route_sampler = "NONE" if route.startswith("R0_") else sampler
                    t_route_ns = time.perf_counter_ns()
                    estimator = RouteAwareNestedEstimator(
                        route=route,
                        selector=selector,
                        k=k_val,
                        sampler=route_sampler,
                        classifier=classifier,
                        random_state=design["master_seed"],
                        param_grid=param_grid,
                        allow_explicit_ros=(sampler == "ROS"),
                        constant_feature_policy=const_policy,
                        near_zero_variance_policy=nzv_policy,
                        k_neighbors_default=k_neighbors_default,
                        dataset_id=dataset_id,
                        repeat_idx=int(repeat),
                        outer_fold_idx=int(fold),
                        track_memory=False,
                        cache_inner_fold_prep=True,
                        elasticnet_l1_ratio=elasticnet_l1_ratio,
                        mi_n_bins=mi_n_bins,
                        mi_miller_madow=mi_miller_madow,
                    ).fit(
                        X.iloc[train_idx],
                        y[train_idx],
                        groups[train_idx] if groups is not None else None,
                        inner_splits,
                        sample_ids[train_idx],
                    )
                    if estimator.fitted_route_ is None or estimator.inner_split_hash_ is None:
                        raise ConfirmatoryRunnerError(
                            f"Ruta {route} no produjo estado ajustado completo."
                        )
                    if estimator.fitted_route_.preprocessor.fit_sample_ids_ is None:
                        raise ConfirmatoryRunnerError(
                            f"Ruta {route} no registró fit_sample_ids_ en el preprocesador."
                        )
                    route_sample_ids = [""] * len(y)
                    fitted_train_ids = estimator.fitted_route_.preprocessor.fit_sample_ids_.tolist()
                    if len(fitted_train_ids) != len(train_idx):
                        raise ConfirmatoryRunnerError(
                            f"Ruta {route}: longitud de fit_sample_ids_ inconsistente."
                        )
                    for pos_idx, ds_idx in enumerate(train_idx):
                        route_sample_ids[int(ds_idx)] = str(fitted_train_ids[pos_idx])
                    for ds_idx in test_idx:
                        route_sample_ids[int(ds_idx)] = str(sample_ids[int(ds_idx)])
                    route_tuning_budget_hash = json_sha256(
                        {
                            "param_grid": estimator.param_grid,
                            "inner_splits": int(estimator.n_inner_splits_),
                            "k_neighbors_default": int(estimator.k_neighbors_default),
                            "elasticnet_l1_ratio": float(estimator.elasticnet_l1_ratio),
                            "mi_n_bins": int(estimator.mi_n_bins),
                            "mi_miller_madow": bool(estimator.mi_miller_madow),
                        }
                    )
                    route_pairing = PairingSignature(
                        outer_split_hash=outer_hash,
                        inner_split_hash=str(estimator.inner_split_hash_),
                        sample_ids=tuple(route_sample_ids),
                        labels=tuple(int(v) for v in y),
                        outer_folds=repeat_fold_assign[int(repeat)],
                        selector=str(estimator.selector_name),
                        k=int(estimator.sampler_metrics_["requested_k"]),
                        classifier=str(estimator.classifier_name),
                        oof_policy="FOLD_WEIGHTED_DISCRIMINATION_WITHIN_REPEAT",
                        seed=int(estimator.random_state),
                        tuning_budget_hash=route_tuning_budget_hash,
                    )
                    raw_scores = estimator.predict_scores(X.iloc[test_idx])
                    fold_duration_ms[route] = round(
                        (time.perf_counter_ns() - t_route_ns) / 1e6, 4
                    )
                    fold_resample_ms[route] = round(
                        float(estimator.sampler_metrics_.get("duration_ms", 0.0)), 4
                    )
                    aggregator.add_fold_prediction(
                        route=route,
                        repeat_idx=repeat,
                        test_indices=test_idx,
                        y_true_fold=y[test_idx],
                        raw_scores_fold=raw_scores,
                        sample_ids_fold=sample_ids[test_idx],
                        outer_fold=fold,
                    )
                    probs_raw = estimator.predict_proba_positive(X.iloc[test_idx])
                    if calibration_applicable is None:
                        calibration_applicable = probs_raw is not None
                        if calibration_applicable:
                            cal_aggregator = SecondaryCalibrationOOFAggregator(
                                n_repeats=design["outer_repeats"],
                                n_samples=len(y),
                                routes=ROUTES,
                            )
                    probs_ps: Optional[np.ndarray] = None
                    if probs_raw is not None:
                        assert cal_aggregator is not None
                        pi_real_fold = float(np.mean(y[train_idx] == 1))
                        pi_train_fold = float(estimator.sampler_metrics_["pi_train_effective"])
                        probs_ps = (
                            probs_raw.copy()
                            if route == "R0_NONE"
                            else apply_prior_shift_calibration(
                                probs_raw, pi_train=pi_train_fold, pi_real=pi_real_fold
                            )
                        )
                        cal_aggregator.add_fold_probabilities(
                            route=route,
                            repeat_idx=repeat,
                            test_indices=test_idx,
                            y_true_fold=y[test_idx],
                            raw_probs_fold=probs_raw,
                            prior_shift_probs_fold=probs_ps,
                        )
                    for pos, orig_idx in enumerate(test_idx):
                        fold_oof_rows.append(
                            {
                                "run_id": resolved_run_id,
                                "configuration_sha256": config_sha,
                                "manifest_sha256": manifest_sha,
                                "dataset_sha256": dataset_sha,
                                "dependency_lock_sha256": dep_lock_sha,
                                "dataset_id": dataset_id,
                                "sampler_bundle": sampler,
                                "route": route,
                                "repeat": int(repeat),
                                "outer_fold": int(fold),
                                "sample_id": str(sample_ids[orig_idx]),
                                "group_surrogate": str(group_surrogates[orig_idx]),
                                "y_true": int(y[orig_idx]),
                                "raw_prediction": float(raw_scores[pos]),
                                "raw_prob": float(probs_raw[pos]) if probs_raw is not None else "",
                                "prior_shift_prob": float(probs_ps[pos]) if probs_ps is not None else "",
                            }
                        )
                    fitted_by_route[route] = estimator
                    route_statuses[route] = "SUCCESS"
                    route_specs[route] = RouteSpecification(
                        route=str(estimator.route),
                        operations=tuple(estimator.sampler_metrics_["operation_order"]),
                        sampler=str(estimator.sampler_name),
                        class_weighting=bool(
                            getattr(estimator.fitted_route_.classifier, "class_weight", None)
                            is not None
                        ),
                        pairing=route_pairing,
                    )
                assert_r0_weighting_only(route_specs["R0_NONE"], route_specs["R0_CW"])
                assert_e1_e2_order_only(route_specs["E1"], route_specs["E2"])
                assert_exact_pairing(route_specs["R0_NONE"].pairing, route_specs["E1"].pairing)
            except Exception as exc:
                fold_exc = exc
                failed_fold_error = exc
                failed_fold_count += 1
                failing_route = next(
                    (r for r in ROUTES if route_statuses[r] != "SUCCESS"), ROUTES[-1]
                )
                route_statuses[failing_route] = (
                    "FAILED_GEOMETRIC_UNSUITABLE"
                    if isinstance(exc, GeometricResamplingError)
                    else "FAILED_OTHER"
                )
                bundle_status = (
                    "FAILED_GEOMETRIC_UNSUITABLE"
                    if isinstance(exc, GeometricResamplingError)
                    else "FAILED_OTHER"
                )
                trace_rows.append(
                    {
                        **base_trace,
                        "bundle_status": bundle_status,
                        **{f"status_{r.lower()}": route_statuses[r] for r in ROUTES},
                        "jaccard_e1_e2": "",
                        **{
                            f"selected_{r.lower()}": json.dumps(
                                fitted_by_route[r].selected_indices_ if r in fitted_by_route else []
                            )
                            for r in ROUTES
                        },
                        **{
                            f"effective_k_{r.lower()}": (
                                fitted_by_route[r].sampler_metrics_.get("effective_k_", "")
                                if r in fitted_by_route
                                else ""
                            )
                            for r in ROUTES
                        },
                        **{
                            f"n_nonzero_candidates_{r.lower()}": (
                                fitted_by_route[r].sampler_metrics_.get("n_nonzero_candidates_", "")
                                if r in fitted_by_route
                                else ""
                            )
                            for r in ROUTES
                        },
                        **{
                            f"penalized_converged_{r.lower()}": (
                                ""
                                if fitted_by_route[r].sampler_metrics_.get("penalized_converged_")
                                is None
                                else fitted_by_route[r].sampler_metrics_.get("penalized_converged_")
                            )
                            if r in fitted_by_route
                            else ""
                            for r in ROUTES
                        },
                        **{
                            f"l1_ratio_used_{r.lower()}": (
                                ""
                                if fitted_by_route[r].sampler_metrics_.get("l1_ratio_used_")
                                is None
                                else fitted_by_route[r].sampler_metrics_.get("l1_ratio_used_")
                            )
                            if r in fitted_by_route
                            else ""
                            for r in ROUTES
                        },
                        **{
                            f"mi_n_bins_used_{r.lower()}": (
                                ""
                                if fitted_by_route[r].sampler_metrics_.get("mi_n_bins_used_")
                                is None
                                else fitted_by_route[r].sampler_metrics_.get("mi_n_bins_used_")
                            )
                            if r in fitted_by_route
                            else ""
                            for r in ROUTES
                        },
                        **{
                            f"pipeline_duration_ms_{r.lower()}": fold_duration_ms.get(r, "")
                            for r in ROUTES
                        },
                        "adasyn_failure_reason": str(
                            getattr(exc, "diagnostics", {}).get("adasyn_failure_reason") or ""
                        ),
                        "n_boundary_minority_e1": (
                            fitted_by_route["E1"].sampler_metrics_.get("n_boundary_minority", "")
                            if "E1" in fitted_by_route
                            else (
                                getattr(exc, "diagnostics", {}).get("n_boundary_minority", "")
                                if failing_route == "E1"
                                else ""
                            )
                        ),
                        "n_boundary_minority_e2": (
                            fitted_by_route["E2"].sampler_metrics_.get("n_boundary_minority", "")
                            if "E2" in fitted_by_route
                            else (
                                getattr(exc, "diagnostics", {}).get("n_boundary_minority", "")
                                if failing_route == "E2"
                                else ""
                            )
                        ),
                        "mean_majority_neighbor_ratio_e1": (
                            fitted_by_route["E1"].sampler_metrics_.get("mean_majority_neighbor_ratio", "")
                            if "E1" in fitted_by_route
                            else (
                                getattr(exc, "diagnostics", {}).get("mean_majority_neighbor_ratio", "")
                                if failing_route == "E1"
                                else ""
                            )
                        ),
                        "mean_majority_neighbor_ratio_e2": (
                            fitted_by_route["E2"].sampler_metrics_.get("mean_majority_neighbor_ratio", "")
                            if "E2" in fitted_by_route
                            else (
                                getattr(exc, "diagnostics", {}).get("mean_majority_neighbor_ratio", "")
                                if failing_route == "E2"
                                else ""
                            )
                        ),
                        "structural_zero_resampling_e1": (
                            fitted_by_route["E1"].sampler_metrics_.get("structural_zero_resampling", "")
                            if "E1" in fitted_by_route
                            else ""
                        ),
                        "structural_zero_resampling_e2": (
                            fitted_by_route["E2"].sampler_metrics_.get("structural_zero_resampling", "")
                            if "E2" in fitted_by_route
                            else ""
                        ),
                        "resample_duration_ms_e1": fold_resample_ms.get("E1", ""),
                        "resample_duration_ms_e2": fold_resample_ms.get("E2", ""),
                        "error_summary": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            oof_rows.extend(fold_oof_rows)
            jaccard_e1_e2 = compute_jaccard_similarity(
                fitted_by_route["E1"].selected_indices_,
                fitted_by_route["E2"].selected_indices_,
            )
            jaccards_e1_e2.append(float(jaccard_e1_e2))
            fold_best_params_entry: Dict[str, Any] = {
                "repeat": int(repeat),
                "fold": int(fold),
            }
            for r in ROUTES:
                selected_folds_by_route[r].append(list(fitted_by_route[r].selected_indices_))
                pipeline_ms_by_route[r].append(float(fold_duration_ms[r]))
                resample_ms_by_route[r].append(float(fold_resample_ms[r]))
                pi_eff_r = fitted_by_route[r].sampler_metrics_.get("pi_train_effective")
                out_auprc_r = getattr(fitted_by_route[r], "outer_train_auprc_", None)
                out_roc_r = getattr(fitted_by_route[r], "outer_train_roc_auc_", None)
                if pi_eff_r is not None and np.isfinite(float(pi_eff_r)):
                    pi_train_effective_by_route[r].append(float(pi_eff_r))
                if out_auprc_r is not None and np.isfinite(float(out_auprc_r)):
                    outer_train_auprc_by_route[r].append(float(out_auprc_r))
                if out_roc_r is not None and np.isfinite(float(out_roc_r)):
                    outer_train_roc_auc_by_route[r].append(float(out_roc_r))
                best_inner = getattr(fitted_by_route[r], "best_inner_auprc_", None)
                best_inner_roc = getattr(fitted_by_route[r], "best_inner_roc_auc_", None)
                inner_nog = getattr(fitted_by_route[r], "inner_stability_nogueira_", None)
                inner_jac = getattr(fitted_by_route[r], "inner_stability_jaccard_", None)
                timing_r = dict(getattr(fitted_by_route[r], "timing_", {}) or {})
                pred_ms_r = getattr(fitted_by_route[r], "last_predict_ms_", None)
                if best_inner is not None and np.isfinite(float(best_inner)):
                    inner_auprcs_by_route[r].append(float(best_inner))
                if best_inner_roc is not None and np.isfinite(float(best_inner_roc)):
                    inner_roc_aucs_by_route[r].append(float(best_inner_roc))
                if inner_nog is not None and np.isfinite(float(inner_nog)):
                    inner_nogueira_by_route[r].append(float(inner_nog))
                if inner_jac is not None and np.isfinite(float(inner_jac)):
                    inner_jaccard_by_route[r].append(float(inner_jac))
                if pred_ms_r is not None and np.isfinite(float(pred_ms_r)):
                    predict_ms_by_route[r].append(float(pred_ms_r))
                if "inner_prep_total_ms" in timing_r and np.isfinite(
                    float(timing_r["inner_prep_total_ms"])
                ):
                    inner_prep_total_ms_by_route[r].append(float(timing_r["inner_prep_total_ms"]))
                search_ms_val = timing_r.get(
                    "inner_classifier_search_ms",
                    timing_r.get("inner_classifier_search_total_ms"),
                )
                if search_ms_val is not None and np.isfinite(float(search_ms_val)):
                    inner_search_total_ms_by_route[r].append(float(search_ms_val))
                fold_best_params_entry[r] = {
                    "best_params": dict(getattr(fitted_by_route[r], "best_params_", {}) or {}),
                    "best_inner_auprc": (
                        float(best_inner)
                        if best_inner is not None and np.isfinite(float(best_inner))
                        else None
                    ),
                    "best_inner_roc_auc": (
                        float(best_inner_roc)
                        if best_inner_roc is not None and np.isfinite(float(best_inner_roc))
                        else None
                    ),
                    "inner_stability_nogueira": (
                        float(inner_nog)
                        if inner_nog is not None and np.isfinite(float(inner_nog))
                        else None
                    ),
                    "inner_stability_jaccard": (
                        float(inner_jac)
                        if inner_jac is not None and np.isfinite(float(inner_jac))
                        else None
                    ),
                    "timing": timing_r,
                    "predict_ms": (
                        float(pred_ms_r)
                        if pred_ms_r is not None and np.isfinite(float(pred_ms_r))
                        else None
                    ),
                }
            per_fold_best_params.append(fold_best_params_entry)
            trace_rows.append(
                {
                    **base_trace,
                    "bundle_status": "SUCCESS",
                    **{f"status_{r.lower()}": "SUCCESS" for r in ROUTES},
                    "jaccard_e1_e2": float(jaccard_e1_e2),
                    **{
                        f"selected_{r.lower()}": json.dumps(fitted_by_route[r].selected_indices_)
                        for r in ROUTES
                    },
                    **{
                        f"effective_k_{r.lower()}": int(
                            fitted_by_route[r].sampler_metrics_["effective_k_"]
                        )
                        for r in ROUTES
                    },
                    **{
                        f"n_nonzero_candidates_{r.lower()}": int(
                            fitted_by_route[r].sampler_metrics_["n_nonzero_candidates_"]
                        )
                        for r in ROUTES
                    },
                    **{
                        f"penalized_converged_{r.lower()}": (
                            ""
                            if fitted_by_route[r].sampler_metrics_.get("penalized_converged_")
                            is None
                            else fitted_by_route[r].sampler_metrics_.get("penalized_converged_")
                        )
                        for r in ROUTES
                    },
                    **{
                        f"l1_ratio_used_{r.lower()}": (
                            ""
                            if fitted_by_route[r].sampler_metrics_.get("l1_ratio_used_") is None
                            else fitted_by_route[r].sampler_metrics_.get("l1_ratio_used_")
                        )
                        for r in ROUTES
                    },
                    **{
                        f"mi_n_bins_used_{r.lower()}": (
                            ""
                            if fitted_by_route[r].sampler_metrics_.get("mi_n_bins_used_") is None
                            else fitted_by_route[r].sampler_metrics_.get("mi_n_bins_used_")
                        )
                        for r in ROUTES
                    },
                    **{
                        f"pipeline_duration_ms_{r.lower()}": float(fold_duration_ms[r])
                        for r in ROUTES
                    },
                    "adasyn_failure_reason": "",
                    "n_boundary_minority_e1": (
                        ""
                        if fitted_by_route["E1"].sampler_metrics_.get("n_boundary_minority") is None
                        else fitted_by_route["E1"].sampler_metrics_.get("n_boundary_minority")
                    ),
                    "n_boundary_minority_e2": (
                        ""
                        if fitted_by_route["E2"].sampler_metrics_.get("n_boundary_minority") is None
                        else fitted_by_route["E2"].sampler_metrics_.get("n_boundary_minority")
                    ),
                    "mean_majority_neighbor_ratio_e1": (
                        ""
                        if fitted_by_route["E1"].sampler_metrics_.get("mean_majority_neighbor_ratio") is None
                        else fitted_by_route["E1"].sampler_metrics_.get("mean_majority_neighbor_ratio")
                    ),
                    "mean_majority_neighbor_ratio_e2": (
                        ""
                        if fitted_by_route["E2"].sampler_metrics_.get("mean_majority_neighbor_ratio") is None
                        else fitted_by_route["E2"].sampler_metrics_.get("mean_majority_neighbor_ratio")
                    ),
                    "structural_zero_resampling_e1": bool(
                        fitted_by_route["E1"].sampler_metrics_.get("structural_zero_resampling", False)
                    ),
                    "structural_zero_resampling_e2": bool(
                        fitted_by_route["E2"].sampler_metrics_.get("structural_zero_resampling", False)
                    ),
                    "resample_duration_ms_e1": float(fold_resample_ms["E1"]),
                    "resample_duration_ms_e2": float(fold_resample_ms["E2"]),
                    "error_summary": "",
                }
            )

        if failed_fold_error is not None:
            _atomic_write_tsv(partial_traces_path, pd.DataFrame(trace_rows))
            _atomic_write_tsv(partial_oof_path, pd.DataFrame(oof_rows, columns=oof_columns))
            assert_secret_absent_from_files([partial_traces_path, partial_oof_path], pseudonym_key)
            failed_payload = {
                **base_identity,
                "run_status": "FAILED",
                "failure_stage": "FOUR_ROUTE_OUTER_FOLDS",
                "failed_fold_count": int(failed_fold_count),
                "failure_type": type(failed_fold_error).__name__,
                "error": str(failed_fold_error),
                "partial_traces_path": str(partial_traces_path),
                "partial_traces_sha256": compute_sha256(str(partial_traces_path)),
                "partial_oof_path": str(partial_oof_path),
                "partial_oof_sha256": compute_sha256(str(partial_oof_path)),
                "source_revision": source_rev,
                "slurm_job_id": slurm_job_id,
                "slurm_array_job_id": slurm_array_job_id,
                "slurm_array_task_id": slurm_array_task_id,
            }
            assert_secret_not_serialized(failed_payload, pseudonym_key)
            running_path.unlink(missing_ok=True)
            _atomic_write_json(failed_path, failed_payload)
            assert_secret_absent_from_files([failed_path], pseudonym_key)
            return {
                "config_id": config_id,
                "dataset_id": dataset_id,
                "terminal_status": "FAILED",
                "failure_stage": "FOUR_ROUTE_OUTER_FOLDS",
                "terminal_path": str(failed_path),
                "partial_traces_path": str(partial_traces_path),
                "partial_oof_path": str(partial_oof_path),
                "error": str(failed_fold_error),
            }

        failure_stage = "OOF_AGGREGATION"
        paired_metrics = aggregator.compute_paired_deltas()
        boot_alpha = float(config.get("inference", {}).get("alpha", 0.05) or 0.05)
        boot_routes: Dict[str, Any] = {}
        repeat0_vectors: Dict[
            str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for route in ROUTES:
            indices_r, y_r, raw_r, _, folds_r = aggregator._concatenate_repeat(route, 0)
            repeat0_vectors[route] = (indices_r, y_r, raw_r, folds_r)
            boot_routes[route] = compute_oof_bootstrap_cis(
                y_r,
                raw_r,
                outer_folds=folds_r,
                groups=group_surrogates[indices_r],
                n_bootstrap=1000,
                alpha=boot_alpha,
                seed=design["master_seed"],
            )
        idx_e1, y_e1, raw_e1, folds_e1 = repeat0_vectors["E1"]
        _, _, raw_e2, _ = repeat0_vectors["E2"]
        oof_repeat0_bootstrap_ci = {
            "scope": "CONDITIONAL_REPEAT_0_DESCRIPTIVE_ONLY",
            "estimand_note": (
                "Within-fold OOF bootstrap on repeat 0 captures conditional sampling "
                "variability of the fitted repeat-0 predictions; per Bates et al. "
                "(2024, JASA), it is descriptive only and not a population Err_XY "
                "or confirmatory H1 interval."
            ),
            **boot_routes,
            "E2_minus_E1": compute_paired_oof_bootstrap_delta(
                y_e1,
                raw_e1,
                raw_e2,
                outer_folds=folds_e1,
                groups=group_surrogates[idx_e1],
                n_bootstrap=1000,
                alpha=boot_alpha,
                seed=design["master_seed"],
            ),
        }
        dataset_diagnostics = audit_radiomics_table_diagnostics(
            X,
            y,
            groups=groups,
            k_values=tuple(int(v) for v in config["search_space"]["k_values"]),
            outer_splits=design["outer_splits"],
            inner_splits=design["inner_splits"],
        )
        e1_e2_selected = sorted(
            {
                int(idx)
                for fold_sel in selected_folds_by_route["E1"] + selected_folds_by_route["E2"]
                for idx in fold_sel
            }
        )
        volume_baseline_safeguard = evaluate_volume_baseline_and_confounding(
            X,
            y,
            outer_splits_list,
            selected_indices=e1_e2_selected,
        )
        mean_best_inner_auprc_by_route = {
            r: (float(np.mean(vals)) if vals else None)
            for r, vals in inner_auprcs_by_route.items()
        }
        mean_best_inner_roc_auc_by_route = {
            r: (float(np.mean(vals)) if vals else None)
            for r, vals in inner_roc_aucs_by_route.items()
        }
        mean_pi_train_effective_by_route = {
            r: (float(np.mean(vals)) if vals else None)
            for r, vals in pi_train_effective_by_route.items()
        }
        mean_outer_train_auprc_by_route = {
            r: (float(np.mean(vals)) if vals else None)
            for r, vals in outer_train_auprc_by_route.items()
        }
        mean_outer_train_roc_auc_by_route = {
            r: (float(np.mean(vals)) if vals else None)
            for r, vals in outer_train_roc_auc_by_route.items()
        }
        route_metrics_map = paired_metrics["route_metrics"]
        train_val_auprc_gap_by_route = {
            r: (
                float(
                    mean_outer_train_auprc_by_route[r]
                    - float(route_metrics_map[r]["auprc_precal"])
                )
                if mean_outer_train_auprc_by_route[r] is not None
                and np.isfinite(float(route_metrics_map[r]["auprc_precal"]))
                else None
            )
            for r in ROUTES
        }
        if calibration_applicable and cal_aggregator is not None:
            secondary_calibration: Dict[str, Any] = {
                **cal_aggregator.compute_summary(),
                "method": "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING",
                "classifier": classifier,
            }
        else:
            secondary_calibration = {
                "applicable": False,
                "reason": "NOT_APPLICABLE_NON_PROBABILISTIC_SVC",
                "method": "EXCLUDED_NON_PROBABILISTIC_DECISION_FUNCTION",
                "classifier": classifier,
                "n_repeats": int(design["outer_repeats"]),
                "n_samples": int(len(y)),
                "routes": {},
                "contrasts": {},
            }
        stability_by_route = {
            route: compute_fold_selection_stability(
                selected_folds_by_route[route], n_features=int(X.shape[1])
            )
            for route in ROUTES
        }
        feature_selection_stability = {
            "cross_route_e1_e2": {
                "mean_jaccard": float(np.mean(jaccards_e1_e2)),
                "std_jaccard": (
                    float(np.std(jaccards_e1_e2, ddof=1)) if len(jaccards_e1_e2) > 1 else 0.0
                ),
                "median_jaccard": float(np.median(jaccards_e1_e2)),
            },
            "by_route": stability_by_route,
            "inner_nogueira_mean_by_route": {
                r: (float(np.mean(vals)) if vals else None)
                for r, vals in inner_nogueira_by_route.items()
            },
            "inner_jaccard_mean_by_route": {
                r: (float(np.mean(vals)) if vals else None)
                for r, vals in inner_jaccard_by_route.items()
            },
            "delta_nogueira_e2_minus_e1": float(
                stability_by_route["E2"]["nogueira_stability"]
                - stability_by_route["E1"]["nogueira_stability"]
            ),
            "delta_pairwise_jaccard_e2_minus_e1": float(
                stability_by_route["E2"]["mean_pairwise_jaccard"]
                - stability_by_route["E1"]["mean_pairwise_jaccard"]
            ),
        }
        runtime_by_route = {
            route: {
                "total_ms": round(float(np.sum(pipeline_ms_by_route[route])), 4),
                "mean_fold_ms": round(float(np.mean(pipeline_ms_by_route[route])), 4),
                "std_fold_ms": (
                    round(float(np.std(pipeline_ms_by_route[route], ddof=1)), 4)
                    if len(pipeline_ms_by_route[route]) > 1
                    else 0.0
                ),
                "median_fold_ms": round(float(np.median(pipeline_ms_by_route[route])), 4),
                "mean_outer_resample_ms": round(float(np.mean(resample_ms_by_route[route])), 4),
                "mean_predict_ms": (
                    round(float(np.mean(predict_ms_by_route[route])), 4)
                    if predict_ms_by_route[route]
                    else None
                ),
                "mean_inner_prep_total_ms": (
                    round(float(np.mean(inner_prep_total_ms_by_route[route])), 4)
                    if inner_prep_total_ms_by_route[route]
                    else None
                ),
                "mean_inner_classifier_search_total_ms": (
                    round(float(np.mean(inner_search_total_ms_by_route[route])), 4)
                    if inner_search_total_ms_by_route[route]
                    else None
                ),
            }
            for route in ROUTES
        }
        e1_total_ms = float(np.sum(pipeline_ms_by_route["E1"]))
        e2_total_ms = float(np.sum(pipeline_ms_by_route["E2"]))
        pipeline_runtime = {
            "by_route": runtime_by_route,
            "delta_total_ms_e2_minus_e1": round(e2_total_ms - e1_total_ms, 4),
            "delta_mean_fold_ms_e2_minus_e1": round(
                float(np.mean(pipeline_ms_by_route["E2"]) - np.mean(pipeline_ms_by_route["E1"])), 4
            ),
            "ratio_total_ms_e2_over_e1": (
                round(e2_total_ms / e1_total_ms, 6) if e1_total_ms > 0.0 else None
            ),
        }

        oof_path = raw_dir / f"oof_predictions_{config_id}.tsv"
        traces_path = raw_dir / f"traces_{config_id}.tsv"
        summary_path = summary_dir / f"summary_{config_id}.json"

        _atomic_write_tsv(oof_path, pd.DataFrame(oof_rows, columns=oof_columns))
        _atomic_write_tsv(traces_path, pd.DataFrame(trace_rows))

        summary_payload = {
            **base_identity,
            **context,
            "run_status": "SUCCESS",
            "cohort_family": cohort_family,
            "design": design,
            "route_bundle": list(ROUTES),
            "primary_endpoint": "AUPRC_PRECAL_FOLD_WEIGHTED_OOF",
            "calibration_mode": "CALIBRATION_FREE",
            "raw_prediction_source": "FITTED_OUTER_ROUTE",
            "failed_folds_count": 0,
            "source_revision": source_rev,
            "n_samples": int(len(y)),
            "target_polarity": target_polarity,
            "oof_expected_row_count": int(len(ROUTES) * design["outer_repeats"] * len(y)),
            "privacy_key_metadata": privacy_meta,
            "oof_predictions_path": str(oof_path),
            "traces_path": str(traces_path),
            "feature_selection_stability": feature_selection_stability,
            "pipeline_runtime": pipeline_runtime,
            "oof_repeat0_bootstrap_ci": oof_repeat0_bootstrap_ci,
            "dataset_diagnostics": dataset_diagnostics,
            "volume_baseline_safeguard": volume_baseline_safeguard,
            "mean_best_inner_auprc_by_route": mean_best_inner_auprc_by_route,
            "mean_best_inner_roc_auc_by_route": mean_best_inner_roc_auc_by_route,
            "mean_pi_train_effective_by_route": mean_pi_train_effective_by_route,
            "mean_outer_train_auprc_by_route": mean_outer_train_auprc_by_route,
            "mean_outer_train_roc_auc_by_route": mean_outer_train_roc_auc_by_route,
            "train_val_auprc_gap_by_route": train_val_auprc_gap_by_route,
            "secondary_calibration": secondary_calibration,
            "per_fold_best_params": per_fold_best_params,
            **paired_metrics,
        }
        assert_secret_not_serialized(summary_payload, pseudonym_key)
        _atomic_write_json(summary_path, summary_payload)

        success_payload = {
            **base_identity,
            "run_status": "SUCCESS",
            "source_revision": source_rev,
            "oof_row_count": int(len(oof_rows)),
            "summary_path": str(summary_path),
            "summary_sha256": compute_sha256(str(summary_path)),
            "traces_path": str(traces_path),
            "traces_sha256": compute_sha256(str(traces_path)),
            "oof_path": str(oof_path),
            "oof_sha256": compute_sha256(str(oof_path)),
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": slurm_array_job_id,
            "slurm_array_task_id": slurm_array_task_id,
        }
        assert_secret_not_serialized(success_payload, pseudonym_key)
        running_path.unlink(missing_ok=True)
        _atomic_write_json(success_path, success_payload)
        assert_secret_absent_from_files(
            [summary_path, traces_path, oof_path, success_path], pseudonym_key
        )
        return {
            "config_id": config_id,
            "dataset_id": dataset_id,
            "terminal_status": "SUCCESS",
            "terminal_path": str(success_path),
            "summary_path": str(summary_path),
            "traces_path": str(traces_path),
            "oof_path": str(oof_path),
            "Delta_AUPRC": float(paired_metrics["Delta_AUPRC"]),
        }
    except Exception as exc:
        failed_payload: Dict[str, Any] = {
            **base_identity,
            "run_status": "FAILED",
            "failure_stage": failure_stage,
            "failure_type": type(exc).__name__,
            "error": str(exc),
            "source_revision": source_rev,
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": slurm_array_job_id,
            "slurm_array_task_id": slurm_array_task_id,
        }
        if failure_stage == "OOF_AGGREGATION":
            _atomic_write_tsv(partial_traces_path, pd.DataFrame(trace_rows))
            _atomic_write_tsv(partial_oof_path, pd.DataFrame(oof_rows, columns=oof_columns))
            assert_secret_absent_from_files([partial_traces_path, partial_oof_path], pseudonym_key)
            failed_payload.update(
                {
                    "partial_traces_path": str(partial_traces_path),
                    "partial_traces_sha256": compute_sha256(str(partial_traces_path)),
                    "partial_oof_path": str(partial_oof_path),
                    "partial_oof_sha256": compute_sha256(str(partial_oof_path)),
                }
            )
        assert_secret_not_serialized(failed_payload, pseudonym_key)
        running_path.unlink(missing_ok=True)
        _atomic_write_json(failed_path, failed_payload)
        assert_secret_absent_from_files([failed_path], pseudonym_key)
        return {
            "config_id": config_id,
            "dataset_id": dataset_id,
            "terminal_status": "FAILED",
            "failure_stage": failure_stage,
            "terminal_path": str(failed_path),
            "error": str(exc),
        }


def build_execution_index(
    *,
    preflight: Mapping[str, Any],
    artifacts_root: Path,
    project_root: Path,
    output_index_path: Path,
    validate_provenance: bool = False,
    strict_release: bool = False,
) -> Dict[str, Any]:
    """Consolidate terminal markers into an authenticated H1 execution_index.json."""
    proj_root = Path(project_root).resolve()
    art_root = Path(artifacts_root).resolve()
    if proj_root not in art_root.parents:
        raise ConfirmatoryRunnerError("artifacts_root debe estar contenido dentro de project_root.")
    rel_artifacts_root = art_root.relative_to(proj_root).as_posix()

    tasks = build_task_grid(preflight["config"], preflight["frozen_candidates"])
    expected_by_cid = {task["config_id"]: task for task in tasks}

    markers_by_cid: Dict[str, tuple[Path, Dict[str, Any]]] = {}
    for marker_path in sorted(art_root.rglob("status_*.json")):
        payload = _read_json(marker_path, "status marker")
        status = payload.get("run_status")
        if status == "RUNNING":
            raise ConfirmatoryRunnerError(f"Marcador RUNNING bloquea consolidación: {marker_path}")
        if status not in {"SUCCESS", "FAILED"}:
            continue
        cid = payload.get("config_id")
        if not isinstance(cid, str) or not cid:
            raise ConfirmatoryRunnerError(f"Marcador sin config_id: {marker_path}")
        if cid not in expected_by_cid:
            if payload.get("dataset_id") in set(preflight["frozen_candidates"]["dataset_ids"]):
                raise ConfirmatoryRunnerError(
                    f"Marcador terminal ajeno a la grilla aprobada: {marker_path}"
                )
            continue
        if cid in markers_by_cid:
            raise ConfirmatoryRunnerError(f"Marcadores terminales duplicados para {cid}")
        markers_by_cid[cid] = (marker_path.resolve(), payload)

    executions: List[Dict[str, Any]] = []
    pending_run_id = f"pending_{preflight['config_sha256'][:12]}"
    for task in tasks:
        cid = task["config_id"]
        if cid not in markers_by_cid:
            executions.append(
                {
                    "dataset_id": task["dataset_id"],
                    "context": dict(task["context"]),
                    "attempt_id": "pending",
                    "run_id": pending_run_id,
                    "config_id": cid,
                    "terminal_status": "PENDING",
                }
            )
            continue
        marker_path, payload = markers_by_cid[cid]
        status = payload["run_status"]
        entry: Dict[str, Any] = {
            "dataset_id": task["dataset_id"],
            "context": dict(task["context"]),
            "attempt_id": str(payload.get("attempt_id") or "attempt-1"),
            "run_id": str(payload["run_id"]),
            "config_id": cid,
            "terminal_status": status,
            "terminal": {
                "path": marker_path.relative_to(art_root).as_posix(),
                "sha256": compute_sha256(str(marker_path)),
            },
        }
        if status == "FAILED" and payload.get("failure_stage") != "OUTER_SPLIT":
            traces_p = Path(str(payload.get("partial_traces_path", ""))).resolve()
            oof_p = Path(str(payload.get("partial_oof_path", ""))).resolve()
            if not traces_p.is_file() or not oof_p.is_file():
                raise ConfirmatoryRunnerError(
                    f"Marcador FAILED {cid} carece de artefactos parciales."
                )
            entry["partial_artifacts"] = {
                "traces": {
                    "path": traces_p.relative_to(art_root).as_posix(),
                    "sha256": compute_sha256(str(traces_p)),
                },
                "oof": {
                    "path": oof_p.relative_to(art_root).as_posix(),
                    "sha256": compute_sha256(str(oof_p)),
                },
            }
        executions.append(entry)

    index_payload = {
        "schema_version": 1,
        "configuration_sha256": preflight["config_sha256"],
        "manifest_sha256": preflight["manifest_sha256"],
        "source_revision_sha256": preflight["source_revision_sha256"],
        "frozen_candidates_sha256": preflight["frozen_candidates_sha256"],
        "artifacts_root": rel_artifacts_root,
        "executions": executions,
    }
    index_path = Path(output_index_path).resolve()
    _atomic_write_json(index_path, index_payload)

    summary: Dict[str, Any] = {
        "index_path": str(index_path),
        "n_tasks": len(executions),
        "n_success": sum(1 for item in executions if item["terminal_status"] == "SUCCESS"),
        "n_failed": sum(1 for item in executions if item["terminal_status"] == "FAILED"),
        "n_pending": sum(1 for item in executions if item["terminal_status"] == "PENDING"),
    }
    if validate_provenance:
        decouple = bool(
            preflight["config"].get("inference", {}).get("decouple_sampler_failures", False)
        ) and not strict_release
        if decouple:
            prov = load_decoupled_h1_provenance(
                preflight["frozen_candidates_path"],
                index_path,
                config=preflight["config"],
                manifest_path=preflight["manifest_path"],
                cache_dir=preflight["cache_dir"],
                project_root=proj_root,
                expected_source_revision=None,
                require_strict_governance=strict_release,
            )
            summary["selected_dataset_ids"] = list(prov.core_selected_dataset_ids)
            summary["failed_dataset_ids"] = list(prov.core_failed_dataset_ids)
            summary["secondary_completed_dataset_ids"] = {
                k: list(v) for k, v in prov.secondary_completed_dataset_ids.items()
            }
            summary["n_context_effects"] = int(len(prov.core_context_effects))
        else:
            prov = load_h1_provenance(
                preflight["frozen_candidates_path"],
                index_path,
                config=preflight["config"],
                manifest_path=preflight["manifest_path"],
                cache_dir=preflight["cache_dir"],
                project_root=proj_root,
                expected_source_revision=preflight["source_revision"],
            )
            summary["selected_dataset_ids"] = list(prov.selected_dataset_ids)
            summary["failed_dataset_ids"] = list(prov.failed_dataset_ids)
            summary["n_context_effects"] = int(len(prov.context_effects))
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or consolidate H1 confirmatory tasks under fail-closed provenance gates."
    )
    parser.add_argument(
        "--mode",
        choices=["run-task", "build-index", "dry-run-tasks"],
        required=True,
    )
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--manifest", default="docs/manifests/dataset_sampling_manifest.csv")
    parser.add_argument("--cache-dir", default="data/radMLBench_cache")
    parser.add_argument("--frozen-candidates", required=True)
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--task-index", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--attempt-id", default="attempt-1")
    parser.add_argument("--index-path", default=None)
    parser.add_argument("--validate-provenance", action="store_true")
    parser.add_argument("--strict-release", action="store_true")
    args = parser.parse_args(argv)

    project_root = Path(args.project_root).resolve()
    preflight = run_preflight_gates(
        config_path=Path(args.config),
        manifest_path=Path(args.manifest),
        cache_dir=Path(args.cache_dir),
        frozen_candidates_path=Path(args.frozen_candidates),
        project_root=project_root,
        strict_release=bool(args.strict_release),
    )

    if args.mode == "dry-run-tasks":
        tasks = build_task_grid(preflight["config"], preflight["frozen_candidates"])
        print(
            json.dumps(
                {
                    "n_tasks": len(tasks),
                    "first_config_id": tasks[0]["config_id"] if tasks else None,
                    "last_config_id": tasks[-1]["config_id"] if tasks else None,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.mode == "run-task":
        raw_index = args.task_index
        if raw_index is None:
            env_task = os.environ.get("SLURM_ARRAY_TASK_ID")
            if env_task is None or not env_task.strip():
                raise ConfirmatoryRunnerError(
                    "--task-index o SLURM_ARRAY_TASK_ID es obligatorio en --mode run-task."
                )
            raw_index = int(env_task)
        tasks = build_task_grid(preflight["config"], preflight["frozen_candidates"])
        if raw_index < 0 or raw_index >= len(tasks):
            raise IndexError(f"task_index {raw_index} fuera de rango [0, {len(tasks) - 1}].")
        result = execute_context_task(
            task=tasks[raw_index],
            preflight=preflight,
            artifacts_root=Path(args.artifacts_root),
            run_id=args.run_id,
            attempt_id=args.attempt_id,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
            slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    index_path = (
        Path(args.index_path)
        if args.index_path
        else Path(args.artifacts_root).resolve() / "execution_index.json"
    )
    result = build_execution_index(
        preflight=preflight,
        artifacts_root=Path(args.artifacts_root),
        project_root=project_root,
        output_index_path=index_path,
        validate_provenance=args.validate_provenance,
        strict_release=bool(args.strict_release),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
