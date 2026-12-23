"""Canonical scientific configuration, schema validation, and freeze guards."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping

import yaml

from .scientific_contract import (
    H1_COMPLETE_DATASET_COUNT,
    H1_CONTEXTS_PER_SAMPLER,
    H1_CORE_SAMPLERS,
    H1_ELASTICNET_L1_RATIO,
    H1_INCLUDED_SELECTORS,
    H1_MI_MILLER_MADOW,
    H1_MI_N_BINS,
    H1_MIN_COMPLETE_DATASETS,
    H1_PROPOSED_CONTEXT_COUNT,
    H1_SECONDARY_SAMPLERS,
    contract_approval_issues,
    load_scientific_contract,
)


class ConfigurationSchemaError(ValueError):
    """Raised when the experiment configuration does not satisfy its schema."""


class ConfigurationFreezeError(RuntimeError):
    """Raised when unresolved evidence is used for confirmatory execution."""


PENDING_TOKENS = {"", "PENDING", "UNRESOLVED", "UNKNOWN"}
MODEL_INCLUSION_STATES = {"INCLUDED", "EXCLUDED", "PENDING"}
APPROVABLE_POLICIES = {
    "preprocessing.constant_feature_policy": {"DROP_INNER_TRAIN_ONLY", "FAIL_DATASET"},
    "preprocessing.near_zero_variance_policy": {
        "KEEP", "DROP_INNER_TRAIN_ONLY", "FAIL_DATASET"
    },
    "preprocessing.feature_schema_policy": {"REQUIRE_EXACT_ORDERED_SCHEMA"},
    "preprocessing.harmonization_policy": {"NONE_PRESPECIFIED", "INNER_TRAIN_ONLY"},
    "inference.multiplicity_policy": {
        "NONE_SINGLE_PRIMARY", "HOLM_FAMILYWISE", "BENJAMINI_HOCHBERG",
        "HOLM_FOUR_RAW_PVALUES",
    },
    "inference.design_size_decision_rule": {
        "FIXED_N_40_COMPLETE_DATASETS",
        "ALL_ELIGIBLE_DATASETS_FLEXIBLE_N",
    },
    "eligibility.pilot_rerun_eligibility_policy": {
        "REQUIRE_EXACT_HARMONIZED_RERUN",
        "EXCLUDE_PILOTS_FROM_SENSITIVITY",
        "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS",
    },
    "eligibility.dataset_exclusion_policy": {
        "PRESPECIFIED_ONLY_FAIL_UNPLANNED", "ALLOW_APPROVED_PRE_FREEZE_EXCLUSIONS"
    },
    "eligibility.overlap_policy": {
        "EXCLUDE_MATCHES", "DEDUPLICATE_SUBJECTS", "NON_OVERLAPPING_PARTITIONS",
        "HIERARCHICAL_COHORT_FAMILY",
    },
    "eligibility.dataset_family_definition": {
        "SHARED_SOURCE_OR_SUBJECT_POOL",
        "GOVERNANCE_CURATED_FAMILY",
        "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP",
    },
    "eligibility.related_dataset_rule": {
        "EXCLUDE_MATCHES", "DEDUPLICATE_SUBJECTS", "NON_OVERLAPPING_PARTITIONS",
        "HIERARCHICAL_COHORT_FAMILY",
    },
}
_SMOKE_KEY_LABEL = b"radiomics-codex2-public-synthetic-test-key-v1"


def _is_pending(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().upper() in PENDING_TOKENS)


def _mapping(config: Mapping[str, Any], name: str, issues: List[str]) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        issues.append(f"{name} debe ser un objeto")
        return {}
    return value


def _string_set(value: Any, label: str, issues: List[str]) -> set[str] | None:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        issues.append(f"{label} debe ser una lista de cadenas no vacías")
        return None
    return set(value)


def _validate_approvable_policy(
    section: Mapping[str, Any], section_name: str, field: str, issues: List[str]
) -> None:
    value = section.get(field)
    if _is_pending(value):
        return
    allowed = APPROVABLE_POLICIES[f"{section_name}.{field}"]
    if value not in allowed:
        issues.append(
            f"{section_name}.{field} no es una opción aprobable: {value!r}; "
            f"permitidas={sorted(allowed)}"
        )


def validate_experiment_config(config: Mapping[str, Any]) -> List[str]:
    """Return structural/schema errors while allowing explicit unresolved decisions."""
    issues: List[str] = []
    if config.get("schema_version") != 2:
        issues.append("schema_version debe ser 2")
    if not isinstance(config.get("protocol_version"), str) or not config["protocol_version"].strip():
        issues.append("protocol_version debe ser texto no vacío")
    scientific_contract = _mapping(config, "scientific_contract", issues)
    if scientific_contract.get("path") != "configs/scientific_contract.yaml":
        issues.append("scientific_contract.path debe ser configs/scientific_contract.yaml")
    if scientific_contract.get("approval_status") not in {"PENDING", "APPROVED"}:
        issues.append("scientific_contract.approval_status debe ser PENDING o APPROVED")
    contract_hash = scientific_contract.get("sha256")
    if not _is_pending(contract_hash) and not _valid_sha256(contract_hash):
        issues.append("scientific_contract.sha256 debe ser PENDING o SHA-256 válido")
    governance = _mapping(config, "governance", issues)
    status = governance.get("scientific_decision_status")
    if status not in {"PENDING", "APPROVED"}:
        issues.append("governance.scientific_decision_status debe ser PENDING o APPROVED")
    roles = governance.get("approver_roles")
    if not isinstance(roles, list) or any(not isinstance(role, str) or not role.strip() for role in roles):
        issues.append("governance.approver_roles debe ser una lista de roles no vacíos")

    routes = _mapping(config, "routes", issues)
    if set(routes) != {"R0_NONE", "R0_CW", "E1", "E2"}:
        issues.append("routes debe contener exactamente R0_NONE, R0_CW, E1 y E2")
    if routes.get("R0_NONE") != [
        "preprocess",
        "select",
        "fit_unweighted_classifier",
    ]:
        issues.append("routes.R0_NONE no preserva el baseline sin intervención")
    if routes.get("R0_CW") != [
        "preprocess",
        "select",
        "fit_class_weighted_classifier",
    ]:
        issues.append("routes.R0_CW no preserva el baseline con class weighting")
    if routes.get("E1") != ["preprocess", "select", "resample", "fit_classifier"]:
        issues.append("routes.E1 no preserva el orden prespecificado")
    if routes.get("E2") != ["preprocess", "resample", "select", "fit_classifier"]:
        issues.append("routes.E2 no preserva el orden prespecificado")

    validation = _mapping(config, "validation", issues)
    for field, minimum in (
        ("outer_splits", 2),
        ("outer_repeats", 1),
        ("inner_splits", 2),
        ("master_seed", 0),
    ):
        value = validation.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            issues.append(f"validation.{field} no es un entero válido")
    if validation.get("seed_derivation") != "HIERARCHICAL_SHA256_CRN_V4":
        issues.append("validation.seed_derivation debe ser HIERARCHICAL_SHA256_CRN_V4")
    if validation.get("require_grouped_inner_when_grouped_outer") is not True:
        issues.append("validation.require_grouped_inner_when_grouped_outer debe ser true")
    if validation.get("invalid_split_policy") != "FAIL_DATASET":
        issues.append("validation.invalid_split_policy debe ser FAIL_DATASET")

    models = _mapping(config, "models", issues)
    if not models:
        issues.append("models no puede estar vacío")
    for model_name, definition in models.items():
        if not isinstance(model_name, str) or not model_name:
            issues.append("models contiene un nombre inválido")
            continue
        if not isinstance(definition, Mapping):
            issues.append(f"models.{model_name} debe ser un objeto")
            continue
        if definition.get("inclusion") not in MODEL_INCLUSION_STATES:
            issues.append(f"models.{model_name}.inclusion no es un enum válido")
        grid = definition.get("grid")
        if not isinstance(grid, Mapping) or not grid or any(
            not isinstance(values, list) or not values for values in grid.values()
        ):
            issues.append(f"models.{model_name}.grid no contiene un grid válido")

    search = _mapping(config, "search_space", issues)
    for field in ("selectors", "k_values", "samplers"):
        values = search.get(field)
        if not isinstance(values, list) or not values or len(set(map(str, values))) != len(values):
            issues.append(f"search_space.{field} debe ser una lista no vacía y única")
    sampler_set = _string_set(search.get("samplers"), "search_space.samplers", issues)
    if sampler_set != {"RUS", "ROS", "SMOTE", "ADASYN"}:
        issues.append("search_space.samplers sólo admite remuestreadores reales")
    if "k_neighbors_default" in search:
        k_neigh = search.get("k_neighbors_default")
        if isinstance(k_neigh, bool) or not isinstance(k_neigh, int) or k_neigh < 1:
            issues.append("search_space.k_neighbors_default debe ser un entero positivo")
    if search.get("baseline_routes") != ["R0_NONE", "R0_CW"]:
        issues.append("search_space.baseline_routes debe separar R0_NONE y R0_CW")
    if search.get("ros_execution_policy") != "EXPLICIT_ONLY":
        issues.append("search_space.ros_execution_policy debe ser EXPLICIT_ONLY")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in search.get("k_values", [])):
        issues.append("search_space.k_values sólo admite enteros positivos")
    if "elasticnet_l1_ratio" in search:
        l1_ratio = search.get("elasticnet_l1_ratio")
        if (
            isinstance(l1_ratio, bool)
            or not isinstance(l1_ratio, (int, float))
            or not math.isfinite(float(l1_ratio))
            or not (0.0 < float(l1_ratio) < 1.0)
        ):
            issues.append("search_space.elasticnet_l1_ratio debe ser un número finito en (0, 1)")
    if "mi_n_bins" in search:
        mi_bins = search.get("mi_n_bins")
        if isinstance(mi_bins, bool) or not isinstance(mi_bins, int) or mi_bins < 2:
            issues.append("search_space.mi_n_bins debe ser un entero >= 2")
    if "mi_miller_madow" in search and not isinstance(search.get("mi_miller_madow"), bool):
        issues.append("search_space.mi_miller_madow debe ser booleano")

    calibration = _mapping(config, "calibration", issues)
    if calibration.get("mode") != "CALIBRATION_FREE":
        issues.append("calibration.mode debe ser CALIBRATION_FREE")
    if calibration.get("enabled") is not False:
        issues.append("calibration.enabled debe ser false")
    endpoint_role = calibration.get("endpoint_role")
    if endpoint_role not in {"OMITTED", "SECONDARY_ANALYTIC_PRIOR_SHIFT"}:
        issues.append(
            "calibration.endpoint_role debe ser OMITTED o SECONDARY_ANALYTIC_PRIOR_SHIFT"
        )
    elif endpoint_role == "SECONDARY_ANALYTIC_PRIOR_SHIFT":
        ps_cfg = _mapping(
            calibration, "secondary_analytic_prior_shift", issues
        )
        if ps_cfg:
            if ps_cfg.get("enabled") is not True:
                issues.append(
                    "calibration.secondary_analytic_prior_shift.enabled debe ser true"
                )
            if ps_cfg.get("method") != "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING":
                issues.append(
                    "calibration.secondary_analytic_prior_shift.method debe ser FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING"
                )
            if (
                _string_set(
                    ps_cfg.get("included_classifiers"),
                    "calibration.secondary_analytic_prior_shift.included_classifiers",
                    issues,
                )
                != {"LR", "RF"}
            ):
                issues.append(
                    "calibration.secondary_analytic_prior_shift.included_classifiers debe ser [LR, RF]"
                )
            if (
                _string_set(
                    ps_cfg.get("excluded_classifiers"),
                    "calibration.secondary_analytic_prior_shift.excluded_classifiers",
                    issues,
                )
                != {"SVM"}
            ):
                issues.append(
                    "calibration.secondary_analytic_prior_shift.excluded_classifiers debe ser [SVM]"
                )
            if ps_cfg.get("exclusion_reason") != "NOT_APPLICABLE_NON_PROBABILISTIC_SVC":
                issues.append(
                    "calibration.secondary_analytic_prior_shift.exclusion_reason debe ser NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
                )
            if "stratos_ridge_lambda" in ps_cfg:
                lam_val = ps_cfg.get("stratos_ridge_lambda")
                if (
                    isinstance(lam_val, bool)
                    or not isinstance(lam_val, (int, float))
                    or not math.isfinite(float(lam_val))
                    or float(lam_val) <= 0.0
                ):
                    issues.append(
                        "calibration.secondary_analytic_prior_shift.stratos_ridge_lambda debe ser positivo"
                    )
            if "stratos_small_sample_n_pos_threshold" in ps_cfg:
                nth = ps_cfg.get("stratos_small_sample_n_pos_threshold")
                if isinstance(nth, bool) or not isinstance(nth, int) or nth < 1:
                    issues.append(
                        "calibration.secondary_analytic_prior_shift.stratos_small_sample_n_pos_threshold debe ser entero >= 1"
                    )
    if "methods" in calibration or "primary_method" in calibration:
        issues.append("calibration no puede declarar methods/primary_method en modo CALIBRATION_FREE")

    preprocessing = _mapping(config, "preprocessing", issues)
    if preprocessing.get("imputation") != "median":
        issues.append("preprocessing.imputation debe ser median")
    if preprocessing.get("scaling") != "standard_zscore":
        issues.append("preprocessing.scaling debe ser standard_zscore")
    for field in ("all_missing_feature_policy", "infinite_value_policy"):
        if preprocessing.get(field) != "FAIL_DATASET":
            issues.append(f"preprocessing.{field} debe ser FAIL_DATASET")
    for field in (
        "constant_feature_policy", "near_zero_variance_policy",
        "feature_schema_policy", "harmonization_policy",
    ):
        _validate_approvable_policy(preprocessing, "preprocessing", field, issues)

    inference = _mapping(config, "inference", issues)
    margin = inference.get("equivalence_margin")
    if margin is not None and (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or float(margin) <= 0
    ):
        issues.append("inference.equivalence_margin no es válido")
    alpha = inference.get("alpha")
    if alpha is not None and (
        isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < float(alpha) < 0.5
    ):
        issues.append("inference.alpha debe ser null o cumplir 0 < alpha < 0.5")
    if inference.get("experimental_unit") != "dataset":
        issues.append("inference.experimental_unit debe ser dataset")
    if inference.get("dataset_effect_aggregation") != "equal_mean_144_context_deltas_then_dataset":
        issues.append("inference.dataset_effect_aggregation no coincide con el protocolo")
    if inference.get("primary_effect_filter") != "ALL_144_EQUAL_WEIGHTED_CONTEXTS":
        issues.append("inference.primary_effect_filter debe incluir los 144 contextos")
    if inference.get("failed_dataset_policy") != "FAIL_DATASET_ADVANCE_FROZEN_LIST":
        issues.append(
            "inference.failed_dataset_policy debe avanzar sólo dentro de la lista congelada"
        )
    if "sampler_omnibus_role" in inference and inference.get("sampler_omnibus_role") not in {
        "NONE_DESCRIPTIVE_SEPARATE_SAMPLERS",
        "SECONDARY_COHERENCE_MAXT",
    }:
        issues.append(
            "inference.sampler_omnibus_role debe ser NONE_DESCRIPTIVE_SEPARATE_SAMPLERS o SECONDARY_COHERENCE_MAXT"
        )
    rel_status = inference.get("practical_relevance_status")
    rel_threshold = inference.get("practical_relevance_threshold")
    if rel_status not in {"PENDING_EXTERNAL_ANCHOR", "NOT_ASSESSABLE_APPROVED", "APPROVED"}:
        issues.append("inference.practical_relevance_status tiene un estado inválido")
    elif rel_status in {"PENDING_EXTERNAL_ANCHOR", "NOT_ASSESSABLE_APPROVED"}:
        if rel_threshold is not None:
            issues.append("inference.practical_relevance_threshold debe permanecer null sin ancla")
    elif (
        isinstance(rel_threshold, bool)
        or not isinstance(rel_threshold, (int, float))
        or not 0.0 < float(rel_threshold) < 1.0
    ):
        issues.append("inference.practical_relevance_threshold debe pertenecer a (0, 1) cuando APPROVED")
    bias = _mapping(inference, "completion_bias_policy", issues)
    if (
        bias.get("metric") != "ABSOLUTE_BIAS_OVER_EMPIRICAL_STANDARD_ERROR"
        or bias.get("regular_maximum") != 0.10
        or bias.get("adverse_maximum") != 0.20
        or bias.get("violation_action") != "BLOCK_AND_REDESIGN_BEFORE_FREEZE"
        or bias.get("imputation") != "FORBIDDEN"
    ):
        issues.append("inference.completion_bias_policy contradice la regla preespecificada")
    allowed_sizes = inference.get("allowed_design_sizes")
    if allowed_sizes is not None and (
        not isinstance(allowed_sizes, list)
        or not allowed_sizes
        or any(isinstance(v, bool) or not isinstance(v, int) or v < H1_MIN_COMPLETE_DATASETS for v in allowed_sizes)
    ):
        issues.append(
            f"inference.allowed_design_sizes debe ser null o lista de enteros >= {H1_MIN_COMPLETE_DATASETS}"
        )
    if "min_complete_datasets" in inference:
        min_ds = inference.get("min_complete_datasets")
        if isinstance(min_ds, bool) or not isinstance(min_ds, int) or min_ds < H1_MIN_COMPLETE_DATASETS:
            issues.append(f"inference.min_complete_datasets debe ser un entero >= {H1_MIN_COMPLETE_DATASETS}")
    for field in ("multiplicity_policy", "design_size_decision_rule"):
        _validate_approvable_policy(inference, "inference", field, issues)
    if "mixed_model" in inference and inference.get("mixed_model") is not None:
        if not isinstance(inference.get("mixed_model"), Mapping):
            issues.append("inference.mixed_model debe ser un objeto")
    contextual = _mapping(inference, "contextual_analysis", issues)
    if contextual.get("status") not in {"PROPOSED_PENDING_SIMULATION_AND_APPROVAL", "APPROVED"}:
        issues.append("inference.contextual_analysis.status no es un estado válido")
    if contextual.get("context_dimensions") != ["sampler", "selector", "k", "classifier"]:
        issues.append("inference.contextual_analysis no define los cuatro factores")
    if contextual.get("primary_estimand") != "GLOBAL_EQUAL_DATASET_AND_CONTEXT_MEAN_DELTA":
        issues.append("inference.contextual_analysis no fija el estimando global")
    if contextual.get("effect_definition") != "AUPRC_E2_MINUS_AUPRC_E1_PER_DATASET_AND_CONTEXT":
        issues.append("inference.contextual_analysis cambia el estimando pareado")
    plan = contextual.get("multiplicity_and_sequential_plan")
    primary_fams = _string_set(
        contextual.get("primary_families"),
        "inference.contextual_analysis.primary_families",
        issues,
    )
    if plan == "NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS":
        if primary_fams != {"GLOBAL_ORDER_EFFECT"}:
            issues.append(
                "inference.contextual_analysis no conserva GLOBAL_ORDER_EFFECT como familia primaria"
            )
        if "sampler_planned_contrasts" in contextual and (
            not isinstance(contextual.get("sampler_planned_contrasts"), list)
            or len(contextual.get("sampler_planned_contrasts", [])) != 0
        ):
            issues.append(
                "inference.contextual_analysis.sampler_planned_contrasts debe estar vacío bajo NONE_SINGLE_PRIMARY"
            )
    elif plan == "HOLM_FOUR_RAW_PVALUES_INDEPENDENT_BRANCHES":
        if primary_fams != {"GLOBAL_ORDER_EFFECT", "SAMPLER_HETEROGENEITY"}:
            issues.append("inference.contextual_analysis no conserva las familias propuestas")
        if (
            _string_set(
                contextual.get("sampler_planned_contrasts"),
                "inference.contextual_analysis.sampler_planned_contrasts",
                issues,
            )
            != {"OVERSAMPLING_MINUS_RUS", "SYNTHETIC_MINUS_ROS", "SMOTE_MINUS_ADASYN"}
        ):
            issues.append("inference.contextual_analysis no conserva los contrastes por sampler")
    else:
        issues.append("inference.contextual_analysis.multiplicity_and_sequential_plan inválido")
    if (
        _string_set(
            contextual.get("included_samplers"),
            "inference.contextual_analysis.included_samplers",
            issues,
        )
        != {"SMOTE", "ADASYN", "ROS", "RUS"}
    ):
        issues.append("inference.contextual_analysis no conserva los cuatro samplers")
    if contextual.get("contexts_per_sampler") != H1_CONTEXTS_PER_SAMPLER:
        issues.append("inference.contextual_analysis debe definir 36 contextos por sampler")
    if (
        _string_set(
            contextual.get("secondary_modifiers"),
            "inference.contextual_analysis.secondary_modifiers",
            issues,
        )
        != {"selector", "k", "classifier"}
    ):
        issues.append("inference.contextual_analysis no separa modificadores secundarios")
    if contextual.get("gsd_status") not in {
        "SECONDARY_EXPLORATORY_PENDING_SIMULATION",
        "EXPLORATORY_APPROVED",
        "APPROVED",
        "OMIT",
    }:
        issues.append("inference.contextual_analysis no limita GSD a análisis complementario o estado resuelto")
    expected_contexts = (
        len(search.get("samplers", []))
        * len(search.get("selectors", []))
        * len(search.get("k_values", []))
        * len([name for name, spec in models.items() if spec.get("inclusion") == "INCLUDED"])
    )
    if contextual.get("proposed_context_count") != expected_contexts:
        issues.append("inference.contextual_analysis.proposed_context_count no coincide con la grilla")

    failure = _mapping(config, "failure_policy", issues)
    if (
        failure.get("failed_fold") != "FAIL_DATASET"
        or failure.get("partial_oof") != "FAIL_DATASET"
        or failure.get("incomplete_dataset") != "ADVANCE_TO_NEXT_FROZEN_CANDIDATE"
        or failure.get("exhausted_frozen_list")
        != "DESCRIPTIVE_ONLY_NO_CONFIRMATORY_CONCLUSION"
        or failure.get("post_freeze_replacement") != "FORBID"
        or failure.get("post_freeze_candidate_addition") != "FORBID"
    ):
        issues.append("failure_policy no preserva la lista congelada ni el bloqueo por agotamiento")

    eligibility = _mapping(config, "eligibility", issues)
    if eligibility.get("allowed_primary_phases") != ["confirmatory"]:
        issues.append("eligibility.allowed_primary_phases debe ser [confirmatory]")
    if eligibility.get("allowed_sensitivity_phases") != ["confirmatory", "pilot_rerun"]:
        issues.append("eligibility.allowed_sensitivity_phases no es válida")
    if eligibility.get("unresolved_overlap_policy") != "BLOCK":
        issues.append("eligibility.unresolved_overlap_policy debe ser BLOCK")
    for field in (
        "pilot_rerun_eligibility_policy", "dataset_exclusion_policy", "overlap_policy",
        "dataset_family_definition", "related_dataset_rule",
    ):
        _validate_approvable_policy(eligibility, "eligibility", field, issues)
    if "min_minority_count" in eligibility and eligibility.get("min_minority_count") is not None:
        min_min = eligibility.get("min_minority_count")
        if isinstance(min_min, bool) or not isinstance(min_min, int) or min_min < 1:
            issues.append("eligibility.min_minority_count debe ser un entero positivo")
    if "min_imbalance_ratio" in eligibility and eligibility.get("min_imbalance_ratio") is not None:
        min_ir = eligibility.get("min_imbalance_ratio")
        if (
            isinstance(min_ir, bool)
            or not isinstance(min_ir, (int, float))
            or not math.isfinite(float(min_ir))
            or float(min_ir) <= 1.0
        ):
            issues.append("eligibility.min_imbalance_ratio debe ser un número finito > 1.0")
    overlap = eligibility.get("overlap_policy")
    related = eligibility.get("related_dataset_rule")
    if not _is_pending(overlap) and not _is_pending(related) and overlap != related:
        issues.append("eligibility.overlap_policy y related_dataset_rule deben coincidir")

    reproducibility = _mapping(config, "reproducibility", issues)
    for flag in ("require_active_environment_match", "require_clean_git_revision", "require_release_tag"):
        if not isinstance(reproducibility.get(flag), bool):
            issues.append(f"reproducibility.{flag} debe ser booleano")
    tracked = reproducibility.get("required_tracked_paths")
    if not isinstance(tracked, list) or not tracked or any(not isinstance(v, str) or not v for v in tracked):
        issues.append("reproducibility.required_tracked_paths debe ser una lista no vacía")
    if reproducibility.get("overwrite_policy") != "FORBID":
        issues.append("reproducibility.overwrite_policy debe ser FORBID")

    privacy = _mapping(config, "privacy", issues)
    privacy_mode = str(privacy.get("mode", "PRIVATE_HMAC_SHA256")).strip().upper()
    if privacy_mode not in {"PUBLIC_BENCHMARK_DETERMINISTIC_IDS", "PRIVATE_HMAC_SHA256"}:
        issues.append(
            "privacy.mode debe ser PUBLIC_BENCHMARK_DETERMINISTIC_IDS o PRIVATE_HMAC_SHA256"
        )
    if privacy_mode == "PUBLIC_BENCHMARK_DETERMINISTIC_IDS":
        if privacy.get("surrogate_policy") not in {"DETERMINISTIC_PUBLIC_SHA256", "HMAC_SHA256"}:
            issues.append(
                "privacy.surrogate_policy debe ser DETERMINISTIC_PUBLIC_SHA256 o HMAC_SHA256"
            )
    else:
        if privacy.get("surrogate_policy") != "HMAC_SHA256":
            issues.append("privacy.surrogate_policy debe ser HMAC_SHA256")
        for field in ("key_environment_variable", "linkage_key_environment_variable"):
            value = privacy.get(field)
            if not isinstance(value, str) or not value.endswith("_B64"):
                issues.append(f"privacy.{field} debe declarar una variable base64")
        if privacy.get("production_key_must_differ_from_test_key") is not True:
            issues.append("privacy.production_key_must_differ_from_test_key debe ser true")
    if privacy.get("raw_identifier_export") != "FORBID":
        issues.append("privacy.raw_identifier_export debe ser FORBID")

    smoke = _mapping(config, "smoke_test_profile", issues)
    if smoke.get("scientific_scope") != "NON_CONFIRMATORY_SYNTHETIC_CONTROL_FLOW_ONLY":
        issues.append("smoke_test_profile.scientific_scope no aísla el smoke")
    if smoke.get("dataset_id") != "test_smoke" or smoke.get("output_namespace") != "smoke_runs":
        issues.append("smoke_test_profile no está confinado al fixture/namespace aprobado")
    engineering = _mapping(config, "pilot_engineering_profile", issues)
    if engineering.get("scientific_scope") != "NON_CONFIRMATORY_REAL_DATA_ENGINEERING_ONLY":
        issues.append("pilot_engineering_profile no declara alcance técnico no confirmatorio")
    expected_engineering = {
        "dataset_id": "Fusco2022",
        "selector": "ANOVA",
        "k": 8,
        "sampler": "RUS",
        "classifier": "LR",
        "outer_splits": 2,
        "outer_repeats": 1,
        "inner_splits": 2,
        "master_seed": 42,
        "key_environment_variable": "CODEX_ENGINEERING_PSEUDONYM_KEY_B64",
        "output_namespace": "engineering_runs",
    }
    mismatches = {
        key: {"expected": expected, "observed": engineering.get(key)}
        for key, expected in expected_engineering.items()
        if engineering.get(key) != expected
    }
    if mismatches:
        issues.append(f"pilot_engineering_profile no está confinado: {mismatches}")
    return sorted(set(issues))


def load_experiment_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuración experimental no encontrada: {path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationSchemaError(f"Configuración YAML ilegible: {path}") from exc
    if not isinstance(config, dict):
        raise ConfigurationSchemaError("La configuración experimental debe ser un objeto YAML.")
    issues = validate_experiment_config(config)
    if issues:
        raise ConfigurationSchemaError("; ".join(issues))
    return config


def canonical_config_sha256(config: Mapping[str, Any]) -> str:
    """Hash all semantic content; no manually editable status is trusted or excluded."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_model_grid(config: Mapping[str, Any], model_name: str) -> Dict[str, list]:
    """Return the sole authoritative model grid from configuration."""
    definition = config.get("models", {}).get(model_name.upper())
    if not isinstance(definition, Mapping):
        raise ConfigurationSchemaError(f"Modelo no declarado: {model_name}")
    if definition.get("inclusion") != "INCLUDED":
        raise ConfigurationFreezeError(
            f"models.{model_name.upper()}.inclusion={definition.get('inclusion')} bloquea ejecución."
        )
    grid = definition.get("grid")
    if not isinstance(grid, Mapping) or not grid:
        raise ConfigurationSchemaError(f"Grid ausente para {model_name}")
    return {str(key): list(values) for key, values in grid.items()}


def _valid_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def confirmatory_configuration_issues(
    config: Mapping[str, Any],
    project_root: str,
    *,
    strict_release: bool = False,
) -> List[str]:
    """Derive unresolved confirmatory decisions from content, never from a status label."""
    issues = list(validate_experiment_config(config))
    root = Path(project_root).resolve()
    contract: Mapping[str, Any] | None = None
    contract_reference = config.get("scientific_contract", {})
    contract_relative = Path(str(contract_reference.get("path", "")))
    contract_path = (root / contract_relative).resolve()
    if (
        contract_relative.is_absolute()
        or ".." in contract_relative.parts
        or root not in contract_path.parents
        or not contract_path.is_file()
    ):
        issues.append("scientific_contract.path no resuelve a un archivo confinado y existente")
    else:
        try:
            contract = load_scientific_contract(contract_path)
        except Exception as exc:
            issues.append(f"scientific_contract inválido: {type(exc).__name__}: {exc}")
        else:
            issues.extend(
                f"scientific_contract: {issue}" for issue in contract_approval_issues(contract)
            )
            expected_contract_hash = contract_reference.get("sha256")
            actual_contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
            if (
                not _valid_sha256(expected_contract_hash)
                or str(expected_contract_hash).lower() != actual_contract_hash
            ):
                issues.append("scientific_contract.sha256 no coincide con el contrato")
    if contract_reference.get("approval_status") != "APPROVED":
        issues.append("scientific_contract.approval_status no es APPROVED")
    governance = config.get("governance", {})
    if governance.get("scientific_decision_status") != "APPROVED":
        issues.append("governance.scientific_decision_status no es APPROVED")
    roles = governance.get("approver_roles")
    if not isinstance(roles, list) or not roles:
        issues.append("governance.approver_roles no registra autoridades")
    pragmatic_gov = (
        not strict_release
        and governance.get("mode") == "CODE_PINNED_GITHUB_REPRODUCIBILITY"
        and str(governance.get("approval_record_path", "")).strip() == "NOT_REQUIRED_PRAGMATIC_MODE"
    )
    if not pragmatic_gov:
        if _is_pending(governance.get("approved_at_utc")):
            issues.append("governance.approved_at_utc está pendiente")
        approval_value = governance.get("approval_record_path")
        if _is_pending(approval_value) or str(approval_value).strip() == "NOT_REQUIRED_PRAGMATIC_MODE":
            issues.append("governance.approval_record_path está pendiente")
        else:
            relative = Path(str(approval_value))
            approval_path = (root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or root not in approval_path.parents:
                issues.append("governance.approval_record_path no es una ruta confinada")
            elif not approval_path.is_file():
                issues.append(f"approval record ausente: {approval_value}")
            else:
                expected = governance.get("approval_record_sha256")
                actual = hashlib.sha256(approval_path.read_bytes()).hexdigest()
                if not _valid_sha256(expected) or str(expected).lower() != actual:
                    issues.append("governance.approval_record_sha256 no coincide")
    calibration = config.get("calibration", {})
    if calibration.get("mode") != "CALIBRATION_FREE" or calibration.get("enabled") is not False:
        issues.append(
            "calibration debe fijar mode=CALIBRATION_FREE y enabled=false en ejecución confirmatoria H1"
        )
    if calibration.get("endpoint_role") not in {"OMITTED", "SECONDARY_ANALYTIC_PRIOR_SHIFT"}:
        issues.append(
            "calibration.endpoint_role debe ser OMITTED o SECONDARY_ANALYTIC_PRIOR_SHIFT en ejecución confirmatoria H1"
        )

    inference = config.get("inference", {})
    contextual = inference.get("contextual_analysis", {})
    if contextual.get("status") != "APPROVED":
        issues.append(
            "inference.contextual_analysis: simulación, aprobación y trazabilidad "
            "de tabla H1/lista congelada pendientes; análisis confirmatorio bloqueado"
        )
    if contextual.get("gsd_status") not in {"EXPLORATORY_APPROVED", "APPROVED", "OMIT"}:
        issues.append("inference.contextual_analysis.gsd_status permanece pendiente")
    if inference.get("practical_relevance_status") not in {"NOT_ASSESSABLE_APPROVED", "APPROVED"}:
        issues.append("inference.practical_relevance_status permanece pendiente")
    if inference.get("alpha") is None:
        issues.append("inference.alpha no está aprobado")
    if inference.get("primary_effect_filter") != "ALL_144_EQUAL_WEIGHTED_CONTEXTS":
        issues.append("inference.primary_effect_filter no fija la grilla completa")
    for field in ("multiplicity_policy", "design_size_decision_rule"):
        if _is_pending(inference.get(field)):
            issues.append(f"inference.{field} no está aprobado")

    preprocessing = config.get("preprocessing", {})
    for field in (
        "constant_feature_policy",
        "near_zero_variance_policy",
        "feature_schema_policy",
        "harmonization_policy",
    ):
        if _is_pending(preprocessing.get(field)):
            issues.append(f"preprocessing.{field} no está aprobado")
    if str(preprocessing.get("harmonization_policy", "")).strip() == "INNER_TRAIN_ONLY":
        issues.append(
            "preprocessing.harmonization_policy=INNER_TRAIN_ONLY requiere un transformador de armonización aún no implementado"
        )

    eligibility = config.get("eligibility", {})
    for field in (
        "pilot_rerun_eligibility_policy",
        "dataset_exclusion_policy",
        "overlap_policy",
        "dataset_family_definition",
        "related_dataset_rule",
    ):
        if _is_pending(eligibility.get(field)):
            issues.append(f"eligibility.{field} no está aprobado")

    for model_name, definition in config.get("models", {}).items():
        if definition.get("inclusion") == "PENDING":
            issues.append(f"models.{model_name}.inclusion no está aprobado")

    mixed = inference.get("mixed_model")
    if isinstance(mixed, Mapping) and mixed.get("scientific_approval") == "APPROVED":
        issues.append(
            "inference.mixed_model.scientific_approval=APPROVED no está autorizado por el contrato científico"
        )

    if contract is not None and contract.get("contract_status") == "APPROVED":
        decisions = contract.get("decisions", {})
        approved = lambda key: (
            decisions.get(key, {}).get("approved_option")
            if isinstance(decisions.get(key), Mapping)
            else None
        )
        approved_alpha = approved("confirmatory_alpha")
        if (
            not isinstance(approved_alpha, bool)
            and isinstance(approved_alpha, (int, float))
            and inference.get("alpha") is not None
            and abs(float(inference["alpha"]) - float(approved_alpha)) > 1e-12
        ):
            issues.append(
                "Contrato vs Config: inference.alpha difiere de decisions.confirmatory_alpha.approved_option"
            )
        approved_mult = approved("multiplicity_correction")
        if (
            approved_mult is not None
            and inference.get("multiplicity_policy") != approved_mult
        ):
            issues.append(
                "Contrato vs Config: inference.multiplicity_policy difiere de decisions.multiplicity_correction"
            )
        approved_cal = approved("calibrator")
        if approved_cal is not None:
            if approved_cal != "NONE_CALIBRATION_FREE":
                issues.append(
                    "Contrato vs Config: decisions.calibrator.approved_option debe ser NONE_CALIBRATION_FREE"
                )
            elif calibration.get("mode") != "CALIBRATION_FREE" or calibration.get("enabled") is not False:
                issues.append(
                    "Contrato vs Config: NONE_CALIBRATION_FREE aprobado exige calibration.mode=CALIBRATION_FREE y enabled=false"
                )
        approved_cal_contrasts = approved("calibration_contrasts")
        expected_endpoint_by_cc = {
            "OMIT": "OMITTED",
            "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF": "SECONDARY_ANALYTIC_PRIOR_SHIFT",
        }
        if approved_cal_contrasts is not None:
            if approved_cal_contrasts not in expected_endpoint_by_cc:
                issues.append(
                    "Contrato vs Config: decisions.calibration_contrasts.approved_option debe ser OMIT o SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF"
                )
            elif (
                calibration.get("endpoint_role")
                != expected_endpoint_by_cc[approved_cal_contrasts]
            ):
                issues.append(
                    f"Contrato vs Config: calibration_contrasts={approved_cal_contrasts} aprobado exige calibration.endpoint_role={expected_endpoint_by_cc[approved_cal_contrasts]}"
                )
        approved_clf = approved("primary_classifier")
        if approved_clf == "ALL_PRESPECIFIED_EQUAL_WEIGHT":
            included_models = {
                name
                for name, spec in config.get("models", {}).items()
                if isinstance(spec, Mapping) and spec.get("inclusion") == "INCLUDED"
            }
            if included_models != {"LR", "RF", "SVM"} or config.get("models", {}).get("XGB", {}).get("inclusion") != "EXCLUDED":
                issues.append(
                    "Contrato vs Config: ALL_PRESPECIFIED_EQUAL_WEIGHT exige LR/RF/SVM=INCLUDED y XGB=EXCLUDED"
                )
        elif approved_clf is not None:
            issues.append(
                "Contrato vs Config: primary_effect_filter=ALL_144_EQUAL_WEIGHTED_CONTEXTS exige primary_classifier=ALL_PRESPECIFIED_EQUAL_WEIGHT"
            )
        for grid_decision in ("primary_selector", "selected_feature_count"):
            if approved(grid_decision) not in {None, "ALL_PRESPECIFIED_EQUAL_WEIGHT"}:
                issues.append(
                    f"Contrato vs Config: {grid_decision} contradice la grilla completa de {H1_PROPOSED_CONTEXT_COUNT} contextos"
                )
        contract_ctx = contract.get("hypothesis_hierarchy", {}).get(
            "contextual_multidimensional_proposal", {}
        )
        contract_selectors = contract_ctx.get("included_selectors")
        config_selectors = config.get("search_space", {}).get("selectors")
        if (
            isinstance(contract_selectors, list)
            and isinstance(config_selectors, list)
            and [str(s).upper() for s in config_selectors] != [str(s).upper() for s in contract_selectors]
        ):
            issues.append(
                "Contrato vs Config: search_space.selectors difiere de contextual_multidimensional_proposal.included_selectors"
            )
        contract_l1 = contract_ctx.get("embedded_selector_l1_ratio")
        if contract_l1 is not None:
            config_l1 = config.get("search_space", {}).get("elasticnet_l1_ratio")
            if (
                config_l1 is None
                or isinstance(config_l1, bool)
                or not isinstance(config_l1, (int, float))
                or not math.isfinite(float(config_l1))
                or abs(float(config_l1) - float(contract_l1)) > 1e-12
            ):
                issues.append(
                    "Contrato vs Config: search_space.elasticnet_l1_ratio difiere de contextual_multidimensional_proposal.embedded_selector_l1_ratio"
                )
        contract_mi_bins = contract_ctx.get("mi_selector_n_bins")
        if contract_mi_bins is not None:
            config_mi_bins = config.get("search_space", {}).get("mi_n_bins")
            if (
                config_mi_bins is None
                or isinstance(config_mi_bins, bool)
                or not isinstance(config_mi_bins, int)
                or int(config_mi_bins) != int(contract_mi_bins)
            ):
                issues.append(
                    "Contrato vs Config: search_space.mi_n_bins difiere de contextual_multidimensional_proposal.mi_selector_n_bins"
                )
        contract_mi_mm = contract_ctx.get("mi_selector_miller_madow")
        if contract_mi_mm is not None:
            config_mi_mm = config.get("search_space", {}).get("mi_miller_madow")
            if not isinstance(config_mi_mm, bool) or config_mi_mm is not bool(contract_mi_mm):
                issues.append(
                    "Contrato vs Config: search_space.mi_miller_madow difiere de contextual_multidimensional_proposal.mi_selector_miller_madow"
                )
        if approved("sampler_analysis_scope") not in {None, "GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS"}:
            issues.append(
                "Contrato vs Config: sampler_analysis_scope contradice la grilla global con 4 samplers descriptivos separados"
            )
        if (
            approved_mult == "NONE_SINGLE_PRIMARY"
            and contextual.get("multiplicity_and_sequential_plan")
            != "NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS"
        ):
            issues.append(
                "Contrato vs Config: NONE_SINGLE_PRIMARY exige multiplicity_and_sequential_plan=NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS"
            )
        if (
            approved_mult == "HOLM_FOUR_RAW_PVALUES"
            and contextual.get("multiplicity_and_sequential_plan")
            != "HOLM_FOUR_RAW_PVALUES_INDEPENDENT_BRANCHES"
        ):
            issues.append(
                "Contrato vs Config: HOLM_FOUR_RAW_PVALUES exige multiplicity_and_sequential_plan=HOLM_FOUR_RAW_PVALUES_INDEPENDENT_BRANCHES"
            )
        approved_cw = approved("class_weighting_implementation")
        if approved_cw not in {None, "SKLEARN_BALANCED_FROM_INNER_TRAIN"}:
            issues.append(
                "Contrato vs Config: el runtime sólo implementa SKLEARN_BALANCED_FROM_INNER_TRAIN"
            )
        approved_fam_def = approved("dataset_family_clustering")
        if approved_fam_def is not None and eligibility.get("dataset_family_definition") != approved_fam_def:
            issues.append(
                "Contrato vs Config: eligibility.dataset_family_definition difiere de decisions.dataset_family_clustering"
            )
        if approved_fam_def == "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP" and (
            eligibility.get("overlap_policy") != "EXCLUDE_MATCHES"
            or eligibility.get("related_dataset_rule") != "EXCLUDE_MATCHES"
        ):
            issues.append(
                "Contrato vs Config: INDEPENDENT_DATASETS_EXCLUDE_OVERLAP exige overlap_policy y related_dataset_rule = EXCLUDE_MATCHES"
            )
        expected_gsd_map = {
            "EXPLORATORY_APPROVED": "EXPLORATORY_APPROVED",
            "CONFIRMATORY_AFTER_VALIDATION": "APPROVED",
            "OMIT": "OMIT",
        }
        approved_gsd = approved("gsd_analysis_status")
        contract_gsd = (
            contract.get("hypothesis_hierarchy", {})
            .get("contextual_multidimensional_proposal", {})
            .get("gsd", {})
            .get("status")
        )
        if approved_gsd in expected_gsd_map:
            expected_gsd = expected_gsd_map[approved_gsd]
            if contextual.get("gsd_status") != expected_gsd or contract_gsd != expected_gsd:
                issues.append(
                    "Contrato vs Config: gsd_status inconsistente con decisions.gsd_analysis_status"
                )
        contract_rel = contract.get("hypothesis_hierarchy", {}).get("practical_relevance", {})
        if (
            inference.get("practical_relevance_status") != contract_rel.get("status")
            or inference.get("practical_relevance_threshold") != contract_rel.get("threshold")
        ):
            issues.append(
                "Contrato vs Config: practical_relevance difiere entre contrato y configuración"
            )
        if approved("tost_margins") == "NO_TOST_FOR_H1" and inference.get("equivalence_margin") is not None:
            issues.append(
                "Contrato vs Config: NO_TOST_FOR_H1 exige inference.equivalence_margin=null"
            )
        approved_pilot = approved("pilot_result_use")
        if (
            approved_pilot == "ENGINEERING_ONLY"
            and eligibility.get("pilot_rerun_eligibility_policy") != "EXCLUDE_PILOTS_FROM_SENSITIVITY"
        ):
            issues.append(
                "Contrato vs Config: pilot_result_use=ENGINEERING_ONLY exige EXCLUDE_PILOTS_FROM_SENSITIVITY"
            )
        elif (
            approved_pilot == "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS"
            and eligibility.get("pilot_rerun_eligibility_policy")
            != "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS"
        ):
            issues.append(
                "Contrato vs Config: pilot_result_use=NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS exige eligibility.pilot_rerun_eligibility_policy=NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS"
            )

    reproducibility = config.get("reproducibility", {})
    lock_value = reproducibility.get("dependency_lock")
    require_lock = strict_release or bool(
        reproducibility.get("require_active_environment_match", False)
    )
    has_explicit_lock = bool(
        isinstance(lock_value, str)
        and lock_value.strip()
        and lock_value.strip().upper() not in PENDING_TOKENS | {"NONE", "OPTIONAL_PRAGMATIC_MODE"}
    )
    if require_lock or has_explicit_lock:
        if _is_pending(lock_value) or str(lock_value or "").strip().upper() in {"", "NONE", "OPTIONAL_PRAGMATIC_MODE"}:
            issues.append("reproducibility.dependency_lock no está definido")
        else:
            relative = Path(str(lock_value))
            lock_path = (root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or root not in lock_path.parents:
                issues.append("reproducibility.dependency_lock no es una ruta confinada")
            elif not lock_path.is_file():
                issues.append(f"dependency lock ausente: {lock_value}")
            else:
                expected = reproducibility.get("dependency_lock_sha256")
                actual = hashlib.sha256(lock_path.read_bytes()).hexdigest()
                if not _valid_sha256(expected) or str(expected).lower() != actual:
                    issues.append("reproducibility.dependency_lock_sha256 no coincide")
        if reproducibility.get("dependency_lock_approval") != "APPROVED":
            issues.append("reproducibility.dependency_lock_approval no es APPROVED")

    privacy = config.get("privacy", {})
    privacy_mode = str(privacy.get("mode", "PRIVATE_HMAC_SHA256")).strip().upper()
    require_hmac_ids = (
        strict_release
        or privacy_mode != "PUBLIC_BENCHMARK_DETERMINISTIC_IDS"
        or any(
            str(privacy.get(field, "")).strip().upper() not in {"", "NOT_REQUIRED_PUBLIC_BENCHMARK"}
            for field in ("key_id", "linkage_key_id", "key_sha256", "linkage_key_sha256")
        )
    )
    if require_hmac_ids:
        for field in ("key_id", "linkage_key_id"):
            if _is_pending(privacy.get(field)) or str(privacy.get(field)).strip().upper() == "NOT_REQUIRED_PUBLIC_BENCHMARK":
                issues.append(f"privacy.{field} no está aprobado")
        for field in ("key_sha256", "linkage_key_sha256"):
            if not _valid_sha256(privacy.get(field)):
                issues.append(f"privacy.{field} no está aprobado")
    return sorted(set(issues))


def derived_configuration_status(
    config: Mapping[str, Any], project_root: str, *, strict_release: bool = False
) -> str:
    """Return a content-derived status; editable labels have no authority."""
    return (
        "CONFIRMATORY_CONFIGURATION_COMPLETE"
        if not confirmatory_configuration_issues(config, project_root, strict_release=strict_release)
        else "DRAFT_BLOCKED"
    )


def require_confirmatory_configuration(
    config: Mapping[str, Any], project_root: str, *, strict_release: bool = False
) -> None:
    issues = confirmatory_configuration_issues(config, project_root, strict_release=strict_release)
    if issues:
        raise ConfigurationFreezeError("; ".join(issues))


def synthetic_smoke_key() -> bytes:
    """Return a public, non-secret key that is valid only for the synthetic fixture."""
    return hashlib.sha256(_SMOKE_KEY_LABEL).digest()


def require_engineering_pseudonym_key(config: Mapping[str, Any]) -> bytes:
    """Load an ephemeral real-data engineering key without granting scientific approval."""
    profile = config.get("pilot_engineering_profile", {})
    variable = str(profile.get("key_environment_variable", ""))
    if variable != "CODEX_ENGINEERING_PSEUDONYM_KEY_B64":
        raise ConfigurationFreezeError(
            "pilot_engineering_profile.key_environment_variable no está autorizado."
        )
    value = _decode_runtime_key(variable)
    if value == synthetic_smoke_key():
        raise ConfigurationFreezeError(
            "La clave pública del smoke sintético no puede pseudonimizar datos reales."
        )
    return value


def _decode_runtime_key(variable: str) -> bytes:
    encoded = os.environ.get(variable, "")
    try:
        value = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ConfigurationFreezeError(f"{variable} debe contener base64 válido.") from exc
    if len(value) < 32:
        raise ConfigurationFreezeError(f"{variable} debe decodificar al menos 32 bytes.")
    return value


def require_pseudonym_key(config: Mapping[str, Any]) -> bytes:
    """Return a production HMAC key only after identifier and fingerprint checks."""
    privacy = config.get("privacy", {})
    variable = str(privacy.get("key_environment_variable", ""))
    key_id = privacy.get("key_id")
    if _is_pending(key_id):
        raise ConfigurationFreezeError("privacy.key_id no está aprobado.")
    value = _decode_runtime_key(variable)
    expected = str(privacy.get("key_sha256", "")).lower()
    if not _valid_sha256(expected) or hashlib.sha256(value).hexdigest() != expected:
        raise ConfigurationFreezeError(
            f"La huella de {variable} no coincide con privacy.key_sha256."
        )
    if privacy.get("production_key_must_differ_from_test_key") is True and value == synthetic_smoke_key():
        raise ConfigurationFreezeError("La clave pública de smoke no puede usarse como clave de producción.")
    return value


def require_linkage_key(config: Mapping[str, Any]) -> bytes:
    """Return the separate production linkage key after fail-closed validation."""
    privacy = config.get("privacy", {})
    variable = str(privacy.get("linkage_key_environment_variable", ""))
    if _is_pending(privacy.get("linkage_key_id")):
        raise ConfigurationFreezeError("privacy.linkage_key_id no está aprobado.")
    value = _decode_runtime_key(variable)
    expected = str(privacy.get("linkage_key_sha256", "")).lower()
    if not _valid_sha256(expected) or hashlib.sha256(value).hexdigest() != expected:
        raise ConfigurationFreezeError(
            f"La huella de {variable} no coincide con privacy.linkage_key_sha256."
        )
    if value == synthetic_smoke_key():
        raise ConfigurationFreezeError("La clave pública de smoke no puede usarse para linkage real.")
    return value


def resolve_audit_key(
    config: Mapping[str, Any], *, strict_release: bool = False
) -> bytes:
    """Return a deterministic public benchmark key or validated HMAC production key."""
    privacy = config.get("privacy", {})
    mode = str(privacy.get("mode", "PRIVATE_HMAC_SHA256")).strip().upper()
    key_id = str(privacy.get("key_id", "")).strip().upper()
    if not strict_release and mode == "PUBLIC_BENCHMARK_DETERMINISTIC_IDS" and key_id in {
        "",
        "NOT_REQUIRED_PUBLIC_BENCHMARK",
    }:
        return hashlib.sha256(b"radiomics-codex-public-benchmark-deterministic-id-v5").digest()
    return require_pseudonym_key(config)


def require_distinct_runtime_keys(
    config: Mapping[str, Any], *, strict_release: bool = False
) -> tuple[bytes, bytes]:
    """Load both runtime surrogate keys (deterministic public salt or distinct HMAC keys)."""
    privacy = config.get("privacy", {})
    mode = str(privacy.get("mode", "PRIVATE_HMAC_SHA256")).strip().upper()
    key_id = str(privacy.get("key_id", "")).strip().upper()
    if not strict_release and mode == "PUBLIC_BENCHMARK_DETERMINISTIC_IDS" and key_id in {
        "",
        "NOT_REQUIRED_PUBLIC_BENCHMARK",
    }:
        return (
            hashlib.sha256(b"radiomics-codex-public-benchmark-deterministic-id-v5").digest(),
            hashlib.sha256(b"radiomics-codex-public-benchmark-linkage-v5").digest(),
        )
    pseudonym_key = require_pseudonym_key(config)
    linkage_key = require_linkage_key(config)
    if pseudonym_key == linkage_key:
        raise ConfigurationFreezeError(
            "Las claves productivas de pseudonimización y linkage deben ser distintas."
        )
    return pseudonym_key, linkage_key
