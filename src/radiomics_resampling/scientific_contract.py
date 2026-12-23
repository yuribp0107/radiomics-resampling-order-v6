"""Machine-readable scientific-contract validation and paired-contrast guards."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import yaml


PINNED_RADMLBENCH_COMMIT = "f757f7b2f2659800a5c0951ec91ff9b37abab130"
# Reference size in original v4 protocol; flexible N >= H1_MIN_COMPLETE_DATASETS is supported in v5.0.
H1_COMPLETE_DATASET_COUNT = 40
H1_MIN_COMPLETE_DATASETS = 2
H1_INCLUDED_SELECTORS = ("ANOVA", "MI", "ELASTICNET")
H1_ELASTICNET_L1_RATIO = 0.5
H1_MI_N_BINS = 5
H1_MI_MILLER_MADOW = True
H1_INCLUDED_K_VALUES = (2, 4, 8, 16)
H1_CORE_SAMPLERS = ("SMOTE", "ROS", "RUS")
H1_SECONDARY_SAMPLERS = ("ADASYN",)
H1_CONTEXTS_PER_SAMPLER = 36
H1_CORE_CONTEXT_COUNT = 108
H1_PROPOSED_CONTEXT_COUNT = 144
DESCRIPTIVE_CHARACTERIZATION_DOMAINS = {
    "CONTEXT_AND_DATASET_PERFORMANCE_DISTRIBUTIONS",
    "FEATURE_SELECTION_STABILITY_JACCARD_AND_NOGUEIRA",
    "PIPELINE_EXECUTION_RUNTIME_BY_ROUTE",
}
ACTUAL_RESAMPLERS = {"SMOTE", "ADASYN", "ROS", "RUS"}
SYNTHETIC_RESAMPLERS = {"SMOTE", "ADASYN"}
BASELINE_INTERVENTIONS = {"NONE", "CW"}
NONLINEAR_DIAGNOSTIC_TARGETS = {"CITL": 0.0, "CAL_SLOPE": 1.0}
DATA_VALIDITY_CATEGORIES = {
    "STRICT_ELIGIBLE",
    "BENCHMARK_ONLY_ELIGIBLE",
    "INELIGIBLE",
    "PENDING_EVIDENCE",
}
ALLOWED_VALIDITY_CLAIMS = {
    "STRICT_ELIGIBLE": {"STRICT_ELIGIBLE", "BENCHMARK_ONLY_ELIGIBLE"},
    "BENCHMARK_ONLY_ELIGIBLE": {"BENCHMARK_ONLY_ELIGIBLE"},
    "PENDING_EVIDENCE": {"PENDING_EVIDENCE"},
    "INELIGIBLE": {"INELIGIBLE"},
}
STRUCTURAL_ZERO_TOST_CONTRASTS = {
    "E2_NONE_MINUS_E1_NONE",
    "E1_NONE_MINUS_E2_NONE",
    "E2_CW_MINUS_E1_CW",
    "E1_CW_MINUS_E2_CW",
    "R0_NONE_MINUS_R0_NONE",
    "R0_CW_MINUS_R0_CW",
}
APPROVED_GSD_DECISION_TO_HIERARCHY_STATUS = {
    "EXPLORATORY_APPROVED": "EXPLORATORY_APPROVED",
    "CONFIRMATORY_AFTER_VALIDATION": "APPROVED",
    "OMIT": "OMIT",
}
REQUIRED_DECISIONS = {
    "primary_selector",
    "selected_feature_count",
    "sampler_analysis_scope",
    "gsd_analysis_status",
    "primary_classifier",
    "class_weighting_implementation",
    "calibrator",
    "confirmatory_alpha",
    "multiplicity_correction",
    "tost_margins",
    "dataset_family_clustering",
    "calibration_contrasts",
    "pilot_result_use",
    "route0_contrast_status",
}


class ScientificContractError(ValueError):
    """Raised when a scientific-contract invariant is violated."""


class PairedContrastError(ScientificContractError):
    """Raised when two results do not support an exact paired contrast."""


class OrderEffectError(ScientificContractError):
    """Raised when a configuration is not eligible for an order estimand."""


@dataclass(frozen=True)
class PairingSignature:
    """Identity of the observations and design used by one route result.

    ``tuning_budget_hash`` binds both ``hyperparameter_space`` and the tuning budget.
    """

    outer_split_hash: str
    inner_split_hash: str
    sample_ids: tuple[str, ...]
    labels: tuple[int, ...]
    outer_folds: tuple[int, ...]
    selector: str
    k: int
    classifier: str
    oof_policy: str
    seed: int
    tuning_budget_hash: str


@dataclass(frozen=True)
class RouteSpecification:
    """Operations and intervention attached to a fitted route."""

    route: str
    operations: tuple[str, ...]
    sampler: str
    class_weighting: bool
    pairing: PairingSignature


def load_scientific_contract(path: str | Path) -> Dict[str, Any]:
    """Load and structurally validate the proposed authoritative contract."""
    contract_path = Path(path)
    try:
        payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ScientificContractError(f"Contrato científico ilegible: {contract_path}") from exc
    if not isinstance(payload, dict):
        raise ScientificContractError("El contrato científico debe ser un objeto YAML.")
    issues = validate_scientific_contract(payload)
    if issues:
        raise ScientificContractError("; ".join(issues))
    return payload


def _mapping(value: Any, label: str, issues: list[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        issues.append(f"{label} debe ser un objeto")
        return {}
    return value


def _string_set(value: Any, label: str, issues: list[str]) -> set[str] | None:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        issues.append(f"{label} debe ser una lista de cadenas no vacías")
        return None
    return set(value)


def _int_set(value: Any, label: str, issues: list[str]) -> set[int] | None:
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        issues.append(f"{label} debe ser una lista de enteros")
        return None
    return set(value)


def _option_in_list(option: Any, options: list[Any]) -> bool:
    if isinstance(option, bool):
        return any(isinstance(item, bool) and item is option for item in options)
    return any(not isinstance(item, bool) and item == option for item in options)


def validate_scientific_contract(contract: Mapping[str, Any]) -> list[str]:
    """Return structural issues while preserving explicitly pending decisions."""
    issues: list[str] = []
    if contract.get("schema_version") != 1:
        issues.append("schema_version debe ser 1")
    if not isinstance(contract.get("contract_version"), str) or not contract["contract_version"].strip():
        issues.append("contract_version debe ser texto no vacío")
    if contract.get("authority") != "AUTHORITATIVE_ON_EXPLICIT_SCIENTIFIC_APPROVAL":
        issues.append("authority debe ser AUTHORITATIVE_ON_EXPLICIT_SCIENTIFIC_APPROVAL")
    contract_status = contract.get("contract_status")
    if contract_status not in {"DRAFT_BLOCKED", "APPROVED"}:
        issues.append("contract_status debe ser DRAFT_BLOCKED o APPROVED")
    is_approved = contract_status == "APPROVED"

    study = _mapping(contract.get("study"), "study", issues)
    if not isinstance(study.get("title"), str) or not study["title"].strip():
        issues.append("study.title debe ser texto no vacío")
    if _string_set(study.get("scope"), "study.scope", issues) != {
        "ORDER_OF_FEATURE_SELECTION_AND_CLASS_RESAMPLING",
        "IMBALANCE_INTERVENTION_VERSUS_NONE",
    }:
        issues.append("study.scope no preserva el alcance del benchmark")
    if study.get("benchmark_type") != "PAIRED_METHODOLOGICAL_BENCHMARK":
        issues.append("study.benchmark_type debe ser PAIRED_METHODOLOGICAL_BENCHMARK")
    if study.get("unit_of_inference") != "DATASET":
        issues.append("study.unit_of_inference debe ser DATASET")
    if study.get("descriptive_distribution_unit") != "DATASET_AND_144_CONTEXTS":
        issues.append("study.descriptive_distribution_unit debe ser DATASET_AND_144_CONTEXTS")
    if (
        study.get("dataset_independence_policy")
        != "EACH_DATASET_INDEPENDENT_EXCLUDE_OVERLAPPING_COHORTS"
    ):
        issues.append(
            "study.dataset_independence_policy debe ser EACH_DATASET_INDEPENDENT_EXCLUDE_OVERLAPPING_COHORTS"
        )

    upstream = _mapping(contract.get("upstream"), "upstream", issues)
    if upstream.get("repository") != "https://github.com/aydindemircioglu/radMLBench":
        issues.append("upstream.repository no coincide con radMLBench")
    if upstream.get("commit") != PINNED_RADMLBENCH_COMMIT:
        issues.append("upstream.commit no coincide con el commit autorizado")
    if upstream.get("artifact_policy") != "REQUIRE_EXACT_SHA256_PER_DATASET":
        issues.append("upstream.artifact_policy debe ser REQUIRE_EXACT_SHA256_PER_DATASET")

    claims = _mapping(contract.get("claims"), "claims", issues)
    if claims.get("permitted") != (
        "PAIRED_METHODOLOGICAL_BENCHMARK_USING_DISTRIBUTED_RADMLBENCH_ARTIFACTS"
    ):
        issues.append("claims.permitted no preserva el alcance metodológico")
    prohibited = _string_set(claims.get("prohibited"), "claims.prohibited", issues)
    required_prohibited = {
        "LEAKAGE_FREE_CLINICAL_VALIDATION",
        "EXTERNAL_CLINICAL_VALIDATION",
        "CLINICAL_DEPLOYMENT_STUDY",
        "CLINICAL_GENERALIZABILITY",
        "CLINICAL_SUPERIORITY",
        "ORIGINAL_BIOMARKER_VALIDATION",
    }
    if prohibited != required_prohibited:
        issues.append("claims.prohibited no contiene exactamente las afirmaciones prohibidas")

    eligibility = _mapping(contract.get("data_eligibility"), "data_eligibility", issues)
    if eligibility.get("permitted_category") != "BENCHMARK_ONLY_ELIGIBLE":
        issues.append("data_eligibility.permitted_category debe ser BENCHMARK_ONLY_ELIGIBLE")
    if eligibility.get("strict_equivalence_forbidden") is not True:
        issues.append("BENCHMARK_ONLY_ELIGIBLE no está protegido frente a STRICT_ELIGIBLE")
    allowed_states = _string_set(
        eligibility.get("allowed_states"), "data_eligibility.allowed_states", issues
    )
    if allowed_states != DATA_VALIDITY_CATEGORIES:
        issues.append("data_eligibility.allowed_states está incompleto")
    if eligibility.get("default_before_verification") != "PENDING_EVIDENCE":
        issues.append("data_eligibility.default_before_verification debe ser PENDING_EVIDENCE")
    required_dataset_checks = {
        "TARGET_DEFINITION",
        "ANALYSIS_UNIT",
        "INDEPENDENT_SUBJECT_OR_GROUPING",
        "ARTIFACT_INTEGRITY",
        "NESTED_CV_FEASIBILITY",
        "RESAMPLING_FEASIBILITY",
        "BENCHMARK_RELEVANT_PROVENANCE",
        "DATASET_FAMILY_AND_OVERLAP",
    }
    if (
        _string_set(
            eligibility.get("required_dataset_checks"),
            "data_eligibility.required_dataset_checks",
            issues,
        )
        != required_dataset_checks
    ):
        issues.append("data_eligibility.required_dataset_checks está incompleto")
    id_rules = _mapping(eligibility.get("id_rules"), "data_eligibility.id_rules", issues)
    for rule in (
        "assume_id_is_patient",
        "sequential_id_proves_patient_identity",
        "unique_lesion_id_provides_patient_grouping",
    ):
        if id_rules.get(rule) is not False:
            issues.append(f"data_eligibility.id_rules.{rule} debe ser false")
    if id_rules.get("row_count_equals_subject_count_only_if_independence_verified") is not True:
        issues.append(
            "data_eligibility.id_rules.row_count_equals_subject_count_only_if_independence_verified debe ser true"
        )
    if (
        _string_set(
            id_rules.get("lesion_without_patient_linkage"),
            "data_eligibility.id_rules.lesion_without_patient_linkage",
            issues,
        )
        != {"PENDING_EVIDENCE", "INELIGIBLE"}
    ):
        issues.append(
            "data_eligibility.id_rules.lesion_without_patient_linkage debe exigir PENDING_EVIDENCE o INELIGIBLE"
        )

    inventory = _mapping(contract.get("local_data_inventory"), "local_data_inventory", issues)
    if (
        _string_set(
            inventory.get("forbidden_inferences_from_local_tables"),
            "local_data_inventory.forbidden_inferences_from_local_tables",
            issues,
        )
        != {
            "SUBJECT_COUNT",
            "ID_SEMANTICS",
            "GROUPING",
            "INDEPENDENCE",
            "CLINICAL_PROVENANCE",
        }
    ):
        issues.append("local_data_inventory.forbidden_inferences_from_local_tables está incompleto")
    related_families = _mapping(
        inventory.get("related_families"), "local_data_inventory.related_families", issues
    )
    brats_upenn = _mapping(
        related_families.get("BraTS_UPENN"),
        "local_data_inventory.related_families.BraTS_UPENN",
        issues,
    )
    if (
        _string_set(
            brats_upenn.get("datasets"),
            "local_data_inventory.related_families.BraTS_UPENN.datasets",
            issues,
        )
        != {"BraTS_2021", "UPENN_GBM"}
        or brats_upenn.get("automatic_reclassification") != "FORBIDDEN"
    ):
        issues.append(
            "local_data_inventory.related_families.BraTS_UPENN no prohíbe reclasificación automática"
        )

    routes = _mapping(contract.get("routes"), "routes", issues)
    expected_routes = {
        "R0_NONE": {
            "operations": ["preprocess", "select", "fit_unweighted_classifier"],
            "sampler": "NONE",
            "class_weighting": False,
            "changes_training_observation_count": False,
            "order_effect_eligible": False,
        },
        "R0_CW": {
            "operations": ["preprocess", "select", "fit_class_weighted_classifier"],
            "sampler": "NONE",
            "class_weighting": True,
            "changes_training_observation_count": False,
            "order_effect_eligible": False,
        },
        "E1": {
            "parameterized_name": "E1_s",
            "operations": ["preprocess", "select", "resample", "fit_classifier"],
            "sampler": "PARAMETER_s",
            "class_weighting": False,
        },
        "E2": {
            "parameterized_name": "E2_s",
            "operations": ["preprocess", "resample", "select", "fit_classifier"],
            "sampler": "PARAMETER_s",
            "class_weighting": False,
        },
    }
    if set(routes) != set(expected_routes):
        issues.append("routes debe contener exactamente R0_NONE, R0_CW, E1 y E2")
    else:
        for name, expected in expected_routes.items():
            route = _mapping(routes.get(name), f"routes.{name}", issues)
            for field, value in expected.items():
                if route.get(field) != value:
                    issues.append(f"routes.{name}.{field} contradice la definición autorizada")
            if name in {"E1", "E2"} and (
                _string_set(
                    route.get("eligible_samplers"),
                    f"routes.{name}.eligible_samplers",
                    issues,
                )
                != ACTUAL_RESAMPLERS
            ):
                issues.append(f"routes.{name}.eligible_samplers debe ser SMOTE/ADASYN/ROS/RUS")

    families = _mapping(
        contract.get("resampling_families"), "resampling_families", issues
    )
    if set(families) != {
        "SYNTHETIC_GEOMETRIC",
        "UNDERSAMPLING",
        "RANDOM_OVERSAMPLING",
        "NON_RESAMPLING",
    }:
        issues.append("resampling_families está incompleto")
    else:
        synth_fam = _mapping(
            families.get("SYNTHETIC_GEOMETRIC"),
            "resampling_families.SYNTHETIC_GEOMETRIC",
            issues,
        )
        if (
            _string_set(
                synth_fam.get("samplers"),
                "resampling_families.SYNTHETIC_GEOMETRIC.samplers",
                issues,
            )
            != SYNTHETIC_RESAMPLERS
            or synth_fam.get("primary_order_family_candidate") is not True
        ):
            issues.append("resampling_families.SYNTHETIC_GEOMETRIC es inválido")
        under_fam = _mapping(
            families.get("UNDERSAMPLING"),
            "resampling_families.UNDERSAMPLING",
            issues,
        )
        if (
            _string_set(
                under_fam.get("samplers"),
                "resampling_families.UNDERSAMPLING.samplers",
                issues,
            )
            != {"RUS"}
            or under_fam.get("pool_with_synthetic") is not False
            or under_fam.get("primary_order_family_candidate") is not True
        ):
            issues.append("resampling_families.UNDERSAMPLING no protege separación de RUS")
        ros_fam = _mapping(
            families.get("RANDOM_OVERSAMPLING"),
            "resampling_families.RANDOM_OVERSAMPLING",
            issues,
        )
        if (
            _string_set(
                ros_fam.get("samplers"),
                "resampling_families.RANDOM_OVERSAMPLING.samplers",
                issues,
            )
            != {"ROS"}
            or ros_fam.get("primary_order_family_candidate") is not True
            or ros_fam.get("explicit_intervention_only") is not True
            or ros_fam.get("silent_fallback_from_geometric_resampling") != "FORBIDDEN"
        ):
            issues.append("resampling_families.RANDOM_OVERSAMPLING no prohíbe fallback silencioso")
        non_fam = _mapping(
            families.get("NON_RESAMPLING"),
            "resampling_families.NON_RESAMPLING",
            issues,
        )
        if (
            _string_set(
                non_fam.get("interventions"),
                "resampling_families.NON_RESAMPLING.interventions",
                issues,
            )
            != BASELINE_INTERVENTIONS
            or non_fam.get("order_effect_eligible") is not False
            or non_fam.get("structural_zero_is_equivalence_evidence") is not False
        ):
            issues.append("resampling_families.NON_RESAMPLING permite elegibilidad indebida")

    estimands = _mapping(contract.get("estimands"), "estimands", issues)
    order = _mapping(estimands.get("order"), "estimands.order", issues)
    if (
        order.get("definition") != "AUPRC_E2_s_d_MINUS_AUPRC_E1_s_d"
        or order.get("positive_direction") != "E2_IMPROVES_OVER_E1"
        or _string_set(order.get("primary_samplers"), "estimands.order.primary_samplers", issues)
        != ACTUAL_RESAMPLERS
        or order.get("rus_pooled_with_synthetic") is not False
        or _string_set(
            order.get("excluded_interventions"),
            "estimands.order.excluded_interventions",
            issues,
        )
        != BASELINE_INTERVENTIONS
    ):
        issues.append("estimands.order no preserva el estimando primario autorizado")
    intervention_estimands = estimands.get("intervention", [])
    expected_interventions = {
        "DELTA_E1_NONE_s_d_M": (
            "M_E1_s_d_MINUS_M_R0_NONE_d_FOR_HIGHER_IS_BETTER",
            "M_R0_NONE_d_MINUS_M_E1_s_d",
        ),
        "DELTA_E2_NONE_s_d_M": (
            "M_E2_s_d_MINUS_M_R0_NONE_d_FOR_HIGHER_IS_BETTER",
            "M_R0_NONE_d_MINUS_M_E2_s_d",
        ),
        "DELTA_CW_NONE_d_M": (
            "M_R0_CW_d_MINUS_M_R0_NONE_d_FOR_HIGHER_IS_BETTER",
            "M_R0_NONE_d_MINUS_M_R0_CW_d",
        ),
        "DELTA_E1_CW_s_d_M": (
            "M_E1_s_d_MINUS_M_R0_CW_d_FOR_HIGHER_IS_BETTER",
            "M_R0_CW_d_MINUS_M_E1_s_d",
        ),
        "DELTA_E2_CW_s_d_M": (
            "M_E2_s_d_MINUS_M_R0_CW_d_FOR_HIGHER_IS_BETTER",
            "M_R0_CW_d_MINUS_M_E2_s_d",
        ),
    }
    if not isinstance(intervention_estimands, list):
        issues.append("estimands.intervention debe ser una lista")
    else:
        indexed = {
            record.get("id"): record
            for record in intervention_estimands
            if isinstance(record, Mapping)
        }
        if set(indexed) != set(expected_interventions):
            issues.append("estimands.intervention no contiene el registro completo")
        else:
            for estimand_id, (definition, loss_definition) in expected_interventions.items():
                if (
                    indexed[estimand_id].get("definition") != definition
                    or indexed[estimand_id].get("loss_definition") != loss_definition
                ):
                    issues.append(f"estimands.intervention.{estimand_id} cambia su dirección")
    metrics = _mapping(contract.get("metric_directions"), "metric_directions", issues)
    if (
        _string_set(
            metrics.get("higher_is_better"), "metric_directions.higher_is_better", issues
        )
        != {"AUPRC", "AUC"}
    ):
        issues.append("metric_directions.higher_is_better debe ser AUPRC/AUC")
    if metrics.get("lower_is_better") != []:
        issues.append("metric_directions.lower_is_better debe estar vacío ([]) en benchmark calibration-free")
    if metrics.get("calibration_enabled") is not False:
        issues.append("metric_directions.calibration_enabled debe ser false")
    if metrics.get("positive_always_means") != "INTERVENTION_IMPROVEMENT":
        issues.append("La dirección positiva de efectos no está fijada como mejora")

    pairing = _mapping(contract.get("pairing"), "pairing", issues)
    required_pairing = {
        "outer_folds",
        "held_out_observations",
        "sample_ids",
        "labels",
        "outer_fold_assignments",
        "inner_folds",
        "seeds",
        "selector",
        "k",
        "classifier",
        "hyperparameter_space",
        "tuning_budget",
        "oof_policy",
    }
    if (
        _string_set(
            pairing.get("required_equal_fields"), "pairing.required_equal_fields", issues
        )
        != required_pairing
    ):
        issues.append("pairing.required_equal_fields está incompleto")
    if pairing.get("mismatch_policy") != "REJECT_CONTRAST":
        issues.append("pairing.mismatch_policy debe ser REJECT_CONTRAST")
    if pairing.get("e1_e2_only_authorized_difference") != "SELECT_RESAMPLE_OPERATION_ORDER":
        issues.append(
            "pairing.e1_e2_only_authorized_difference debe ser SELECT_RESAMPLE_OPERATION_ORDER"
        )
    if pairing.get("r0_none_r0_cw_only_authorized_difference") != "CLASS_WEIGHTED_LOSS":
        issues.append("pairing.r0_none_r0_cw_only_authorized_difference debe ser CLASS_WEIGHTED_LOSS")
    legacy_pair = _mapping(
        pairing.get("legacy_none_cw_e1_e2"), "pairing.legacy_none_cw_e1_e2", issues
    )
    for flag in (
        "require_identical_predictions",
        "collapse_to_one_baseline",
        "exclude_from_order_effect",
        "prohibit_sample_size_inflation",
    ):
        if legacy_pair.get(flag) is not True:
            issues.append(f"pairing.legacy_none_cw_e1_e2.{flag} debe ser true")

    cv = _mapping(contract.get("cross_validation"), "cross_validation", issues)
    required_cv_ops = {
        "IMPUTATION",
        "SCALING",
        "VARIANCE_FILTERING",
        "CORRELATION_FILTERING",
        "FEATURE_SELECTION",
        "DIMENSIONALITY_REDUCTION",
        "RESAMPLING",
        "HYPERPARAMETER_OPTIMIZATION",
        "MODEL_SELECTION",
    }
    if (
        cv.get("outer_test_untouched") is not True
        or cv.get("resample_inner_validation") is not False
        or cv.get("resample_outer_test") is not False
        or cv.get("grouped_nested_cv_when_repeated_subjects") != "REQUIRED"
        or cv.get("oof_aggregation") != "FOLD_WEIGHTED_DISCRIMINATION_WITHIN_REPEAT"
        or cv.get("raw_prediction_source") != "FITTED_OUTER_ROUTE"
        or cv.get("calibration_mode") != "CALIBRATION_FREE"
        or "calibrated_prediction_source" in cv
        or _string_set(
            cv.get("learned_operations_inner_or_outer_training_only"),
            "cross_validation.learned_operations_inner_or_outer_training_only",
            issues,
        )
        != required_cv_ops
    ):
        issues.append("cross_validation no preserva aislamiento estricto de entrenamiento/OOF")

    hierarchy = _mapping(contract.get("hypothesis_hierarchy"), "hypothesis_hierarchy", issues)
    primary_family = _mapping(hierarchy.get("primary_family"), "primary_family", issues)
    if (
        primary_family.get("estimand")
        != "GLOBAL_EQUAL_DATASET_AND_CONTEXT_MEAN_DELTA"
        or _string_set(primary_family.get("tests"), "primary_family.tests", issues)
        != {"GLOBAL_DIFFERENCE_FROM_ZERO"}
    ):
        issues.append("hypothesis_hierarchy.primary_family contradice el estimando global")
    sampler_family = _mapping(
        hierarchy.get("sampler_heterogeneity_family"),
        "sampler_heterogeneity_family",
        issues,
    )
    multiplicity = _mapping(
        hierarchy.get("multiplicity_proposal"), "multiplicity_proposal", issues
    )
    mult_status = multiplicity.get("status")
    allowed_mult_status = (
        {"APPROVED"}
        if is_approved
        else {"PROPOSED_PENDING_SIMULATION_AND_APPROVAL", "APPROVED"}
    )
    alpha_val = multiplicity.get("familywise_alpha")
    mult_policy = multiplicity.get("policy")
    elem_hyp = _string_set(
        multiplicity.get("elementary_hypotheses"),
        "multiplicity_proposal.elementary_hypotheses",
        issues,
    )
    sep_samplers_mult = _string_set(
        multiplicity.get("separate_descriptive_samplers"),
        "multiplicity_proposal.separate_descriptive_samplers",
        issues,
    )
    sampler_effects_set = _string_set(
        sampler_family.get("sampler_specific_effects"),
        "sampler_heterogeneity_family.sampler_specific_effects",
        issues,
    )

    if (
        sampler_effects_set != ACTUAL_RESAMPLERS
        or mult_status not in allowed_mult_status
        or isinstance(alpha_val, bool)
        or not isinstance(alpha_val, (int, float))
        or not 0.0 < float(alpha_val) < 0.5
        or sep_samplers_mult != ACTUAL_RESAMPLERS
        or multiplicity.get("double_adjustment") != "FORBIDDEN"
    ):
        issues.append(
            "La propuesta de multiplicidad y la familia por sampler no conservan alfa, los 4 samplers o la prohibición de doble ajuste"
        )

    if mult_policy == "NONE_SINGLE_PRIMARY":
        if (
            sampler_family.get("role") != "DESCRIPTIVE_PER_SAMPLER_ESTIMATES_AND_CI"
            or sampler_family.get("confirmatory_decision") != "NONE_DESCRIPTIVE_ONLY"
            or not isinstance(sampler_family.get("planned_contrasts"), list)
            or len(sampler_family.get("planned_contrasts", [])) != 0
            or elem_hyp != {"GLOBAL_ORDER_EFFECT"}
        ):
            issues.append(
                "NONE_SINGLE_PRIMARY exige un único contraste global primario y 4 samplers descriptivos sin contrastes pareados"
            )
    elif mult_policy == "HOLM_FOUR_RAW_PVALUES":
        planned_contrasts_set = _string_set(
            sampler_family.get("planned_contrasts"),
            "sampler_heterogeneity_family.planned_contrasts",
            issues,
        )
        expected_holm_contrasts = {
            "OVERSAMPLING_MINUS_RUS",
            "SYNTHETIC_MINUS_ROS",
            "SMOTE_MINUS_ADASYN",
        }
        if (
            sampler_family.get("role") != "CONFIRMATORY_PLANNED_CONTRASTS_WITH_HOLM"
            or sampler_family.get("confirmatory_decision") != "HOLM_FOUR_RAW_PVALUES"
            or planned_contrasts_set != expected_holm_contrasts
            or elem_hyp != ({"GLOBAL_ORDER_EFFECT"} | expected_holm_contrasts)
        ):
            issues.append(
                "HOLM_FOUR_RAW_PVALUES exige 4 hipótesis elementales (GLOBAL_ORDER_EFFECT + 3 contrastes por sampler)"
            )
    else:
        issues.append(
            "multiplicity_proposal.policy debe ser NONE_SINGLE_PRIMARY o HOLM_FOUR_RAW_PVALUES"
        )

    primary_dec = hierarchy.get("primary_family_decision")
    allowed_primary_dec = {"APPROVED"} if is_approved else {"PENDING", "APPROVED"}
    if primary_dec not in allowed_primary_dec:
        issues.append(
            "hypothesis_hierarchy.primary_family_decision tiene un estado inválido para el estado del contrato"
        )

    relevance = _mapping(
        hierarchy.get("practical_relevance"), "practical_relevance", issues
    )
    rel_status = relevance.get("status")
    rel_threshold = relevance.get("threshold")
    allowed_rel_status = (
        {"NOT_ASSESSABLE_APPROVED", "APPROVED"}
        if is_approved
        else {"PENDING_EXTERNAL_ANCHOR", "NOT_ASSESSABLE_APPROVED", "APPROVED"}
    )
    rel_threshold_ok = (
        (rel_status in {"PENDING_EXTERNAL_ANCHOR", "NOT_ASSESSABLE_APPROVED"} and rel_threshold is None)
        or (
            rel_status == "APPROVED"
            and not isinstance(rel_threshold, bool)
            and isinstance(rel_threshold, (int, float))
            and 0.0 < float(rel_threshold) < 1.0
        )
    )
    if (
        rel_status not in allowed_rel_status
        or not rel_threshold_ok
        or relevance.get("statistical_rejection_implies_operational_recommendation") is not False
    ):
        issues.append("La relevancia práctica no conserva la regla de ancla o validez de umbral")

    if hierarchy.get("automatic_tost") is not False:
        issues.append("TOST automático debe estar prohibido")
    if hierarchy.get("structural_none_cw_zero_tost") != "FORBIDDEN":
        issues.append("TOST de ceros estructurales NONE/CW debe estar prohibido")

    sec1 = _mapping(hierarchy.get("secondary_family_1"), "secondary_family_1", issues)
    if (
        sec1.get("label") != "RESAMPLING_VERSUS_NONE"
        or _string_set(sec1.get("contrasts"), "secondary_family_1.contrasts", issues)
        != {
            f"{route}_{sampler}_MINUS_NONE"
            for route in ("E1", "E2")
            for sampler in ACTUAL_RESAMPLERS
        }
    ):
        issues.append("secondary_family_1 no conserva los contrastes frente a NONE")
    sec2 = _mapping(hierarchy.get("secondary_family_2"), "secondary_family_2", issues)
    if (
        sec2.get("label") != "CLASS_WEIGHTING_VERSUS_NONE"
        or _string_set(sec2.get("contrasts"), "secondary_family_2.contrasts", issues)
        != {"CW_MINUS_NONE"}
    ):
        issues.append("secondary_family_2 no conserva CW_MINUS_NONE")
    sec3 = _mapping(hierarchy.get("secondary_family_3"), "secondary_family_3", issues)
    if (
        sec3.get("label") != "RESAMPLING_VERSUS_CLASS_WEIGHTING"
        or _string_set(sec3.get("contrasts"), "secondary_family_3.contrasts", issues)
        != {
            f"{route}_{sampler}_MINUS_CW"
            for route in ("E1", "E2")
            for sampler in ACTUAL_RESAMPLERS
        }
    ):
        issues.append("secondary_family_3 no conserva los contrastes frente a CW")

    contextual = _mapping(
        hierarchy.get("contextual_multidimensional_proposal"),
        "contextual_multidimensional_proposal",
        issues,
    )
    allowed_ctx_status = (
        {"APPROVED"}
        if is_approved
        else {"PROPOSED_PENDING_SIMULATION_AND_APPROVAL", "APPROVED"}
    )
    if contextual.get("status") not in allowed_ctx_status:
        issues.append("La propuesta contextual tiene un estado inválido")
    if contextual.get("context_dimensions") != ["sampler", "selector", "k", "classifier"]:
        issues.append("La propuesta contextual no define los cuatro factores")
    if contextual.get("primary_estimand") != "GLOBAL_EQUAL_DATASET_AND_CONTEXT_MEAN_DELTA":
        issues.append("La propuesta contextual no fija el estimando global")
    if (
        _string_set(
            contextual.get("included_samplers"),
            "contextual_multidimensional_proposal.included_samplers",
            issues,
        )
        != ACTUAL_RESAMPLERS
    ):
        issues.append("La propuesta contextual no conserva los remuestreadores implementados")
    if (
        _string_set(
            contextual.get("included_selectors"),
            "contextual_multidimensional_proposal.included_selectors",
            issues,
        )
        != set(H1_INCLUDED_SELECTORS)
    ):
        issues.append("La propuesta contextual no conserva los selectores")
    if "embedded_selector_l1_ratio" in contextual:
        l1_val = contextual.get("embedded_selector_l1_ratio")
        if (
            isinstance(l1_val, bool)
            or not isinstance(l1_val, (int, float))
            or not np.isfinite(float(l1_val))
            or not (0.0 < float(l1_val) < 1.0)
        ):
            issues.append(
                "contextual_multidimensional_proposal.embedded_selector_l1_ratio debe pertenecer a (0, 1)"
            )
    if "mi_selector_n_bins" in contextual:
        mi_bins = contextual.get("mi_selector_n_bins")
        if isinstance(mi_bins, bool) or not isinstance(mi_bins, int) or mi_bins < 2:
            issues.append(
                "contextual_multidimensional_proposal.mi_selector_n_bins debe ser un entero >= 2"
            )
    if "mi_selector_miller_madow" in contextual and not isinstance(
        contextual.get("mi_selector_miller_madow"), bool
    ):
        issues.append(
            "contextual_multidimensional_proposal.mi_selector_miller_madow debe ser booleano"
        )
    if (
        _int_set(
            contextual.get("included_k_values"),
            "contextual_multidimensional_proposal.included_k_values",
            issues,
        )
        != set(H1_INCLUDED_K_VALUES)
    ):
        issues.append("La propuesta contextual no conserva los valores k")
    if (
        _string_set(
            contextual.get("included_classifiers"),
            "contextual_multidimensional_proposal.included_classifiers",
            issues,
        )
        != {"LR", "RF", "SVM"}
    ):
        issues.append("La propuesta contextual no conserva los clasificadores")
    if contextual.get("proposed_context_count") != H1_PROPOSED_CONTEXT_COUNT:
        issues.append("La propuesta contextual no conserva los 144 contextos")
    ctx_primary_fams = _string_set(
        contextual.get("primary_families"),
        "contextual_multidimensional_proposal.primary_families",
        issues,
    )
    ctx_plan = contextual.get("multiplicity_and_sequential_plan")
    if mult_policy == "NONE_SINGLE_PRIMARY":
        if ctx_primary_fams != {"GLOBAL_ORDER_EFFECT"}:
            issues.append(
                "La propuesta contextual no conserva GLOBAL_ORDER_EFFECT como familia primaria"
            )
        if ctx_plan != "NONE_SINGLE_PRIMARY_GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS":
            issues.append(
                "La propuesta contextual no conserva un único primario global y cuatro samplers separados"
            )
    elif mult_policy == "HOLM_FOUR_RAW_PVALUES":
        if ctx_primary_fams != {"GLOBAL_ORDER_EFFECT", "SAMPLER_HETEROGENEITY"}:
            issues.append(
                "HOLM_FOUR_RAW_PVALUES exige primary_families=[GLOBAL_ORDER_EFFECT, SAMPLER_HETEROGENEITY]"
            )
        if ctx_plan != "HOLM_FOUR_RAW_PVALUES_INDEPENDENT_BRANCHES":
            issues.append(
                "HOLM_FOUR_RAW_PVALUES exige multiplicity_and_sequential_plan=HOLM_FOUR_RAW_PVALUES_INDEPENDENT_BRANCHES"
            )
    if (
        _string_set(
            contextual.get("separate_sampler_summaries"),
            "contextual_multidimensional_proposal.separate_sampler_summaries",
            issues,
        )
        != ACTUAL_RESAMPLERS
    ):
        issues.append("La propuesta contextual no conserva los cuatro samplers descriptivos separados")
    if (
        _string_set(
            contextual.get("secondary_modifiers"),
            "contextual_multidimensional_proposal.secondary_modifiers",
            issues,
        )
        != {"selector", "k", "classifier"}
    ):
        issues.append("La propuesta contextual no separa los modificadores secundarios")
    gsd = _mapping(contextual.get("gsd"), "contextual_multidimensional_proposal.gsd", issues)
    allowed_gsd_status = (
        {"EXPLORATORY_APPROVED", "APPROVED", "OMIT"}
        if is_approved
        else {"SECONDARY_EXPLORATORY_PENDING_SIMULATION", "EXPLORATORY_APPROVED", "APPROVED", "OMIT"}
    )
    if (
        gsd.get("status") not in allowed_gsd_status
        or gsd.get("role") != "COMPLEMENTARY_MULTICRITERIA_ANALYSIS"
        or gsd.get("replaces_primary_auprc_inference") is not False
        or gsd.get("paired_dataset_randomization_required") is not True
    ):
        issues.append("La propuesta GSD no conserva su papel complementario")
    calibration_family = _mapping(
        hierarchy.get("calibration_family"), "hypothesis_hierarchy.calibration_family", issues
    )
    cal_fam_status = calibration_family.get("status")
    if cal_fam_status == "OMITTED_CALIBRATION_FREE_RANKING_BENCHMARK":
        if (
            calibration_family.get("metrics") != []
            or calibration_family.get("diagnostic_metrics") != []
            or calibration_family.get("separate_from_discrimination") is not True
        ):
            issues.append(
                "hypothesis_hierarchy.calibration_family debe declararse omitido y vacío en benchmark calibration-free"
            )
    elif cal_fam_status == "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF":
        if (
            calibration_family.get("method")
            != "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING"
            or _string_set(
                calibration_family.get("included_classifiers"),
                "calibration_family.included_classifiers",
                issues,
            )
            != {"LR", "RF"}
            or _string_set(
                calibration_family.get("excluded_classifiers"),
                "calibration_family.excluded_classifiers",
                issues,
            )
            != {"SVM"}
            or calibration_family.get("exclusion_reason")
            != "NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
            or _string_set(
                calibration_family.get("metrics"),
                "calibration_family.metrics",
                issues,
            )
            != {"BRIER", "BSS", "LOG_LOSS", "ECE_QUANTILE"}
            or _string_set(
                calibration_family.get("diagnostic_metrics"),
                "calibration_family.diagnostic_metrics",
                issues,
            )
            != {"CITL", "CALIBRATION_SLOPE", "CALIBRATION_SLOPE_STRATOS_L2"}
            or calibration_family.get("separate_from_discrimination") is not True
        ):
            issues.append(
                "hypothesis_hierarchy.calibration_family=SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF no conserva la especificación secundaria autorizada"
            )
    else:
        issues.append(
            "hypothesis_hierarchy.calibration_family.status debe ser OMITTED_CALIBRATION_FREE_RANKING_BENCHMARK o SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF"
        )
    descriptive = _mapping(
        hierarchy.get("descriptive_characterization"),
        "hypothesis_hierarchy.descriptive_characterization",
        issues,
    )
    if (
        descriptive.get("role") != "DISTRIBUTIONAL_DESCRIPTIVE_NO_WINNER_CLAIM"
        or _string_set(
            descriptive.get("domains"),
            "descriptive_characterization.domains",
            issues,
        )
        != DESCRIPTIVE_CHARACTERIZATION_DOMAINS
    ):
        issues.append(
            "hypothesis_hierarchy.descriptive_characterization no preserva estabilidad y tiempos de ejecución"
        )

    limitations = _mapping(
        contract.get("upstream_preprocessing_limitations"),
        "upstream_preprocessing_limitations",
        issues,
    )
    required_upstream_operations = {
        "GLOBAL_MEAN_IMPUTATION",
        "GLOBAL_STANDARDIZATION",
        "HIGH_MISSING_COLUMN_RANDOM_REPLACEMENT",
        "CONSTANT_COLUMN_RANDOM_REPLACEMENT",
        "DATASET_SPECIFIC_DEDUPLICATION",
        "DATASET_SPECIFIC_LESION_ROI_BIOPSY_OR_TIMEPOINT_SELECTION",
    }
    if (
        limitations.get("occurs_before_local_nested_cv") is not True
        or limitations.get("reversible_by_local_fold_preprocessing") is not False
        or _string_set(
            limitations.get("operations"),
            "upstream_preprocessing_limitations.operations",
            issues,
        )
        != required_upstream_operations
        or limitations.get("resulting_claim_scope") != "BENCHMARK_ONLY"
    ):
        issues.append("upstream_preprocessing_limitations no preserva las limitaciones auditadas")

    amendments = _mapping(contract.get("amendments"), "amendments", issues)
    if (
        amendments.get("pre_approval_changes") != "REQUIRE_REVIEWED_DIFF_AND_NEW_CONTRACT_HASH"
        or amendments.get("post_approval_changes")
        != "REQUIRE_FORMAL_PROTOCOL_AMENDMENT_NEW_VERSION_AND_NEW_HASH"
        or amendments.get("post_results_relaxation") != "FORBIDDEN"
        or amendments.get("performance_informed_cohort_selection") != "FORBIDDEN"
    ):
        issues.append("amendments no protege la inmutabilidad post-aprobación")

    decisions = _mapping(contract.get("decisions"), "decisions", issues)
    missing_decisions = sorted(REQUIRED_DECISIONS.difference(decisions))
    extra_decisions = sorted(set(decisions).difference(REQUIRED_DECISIONS))
    if missing_decisions or extra_decisions:
        issues.append(
            f"Registro de decisiones inconsistente: ausentes={missing_decisions}, extras={extra_decisions}"
        )
    for decision_id, raw in decisions.items():
        decision = _mapping(raw, f"decisions.{decision_id}", issues)
        options = decision.get("options")
        valid_options = isinstance(options, list) and bool(options)
        if not valid_options:
            issues.append(f"decisions.{decision_id}.options debe ser una lista no vacía")
        recommended = decision.get("recommended_option")
        if recommended is None or isinstance(recommended, (list, dict)) or recommended == "":
            issues.append(f"decisions.{decision_id}.recommended_option está ausente")
        elif valid_options and not _option_in_list(recommended, options):
            issues.append(
                f"decisions.{decision_id}.recommended_option ({recommended!r}) no pertenece a options"
            )
        if not isinstance(decision.get("methodological_consequences"), str) or not decision.get(
            "methodological_consequences"
        ):
            issues.append(f"decisions.{decision_id}.methodological_consequences está ausente")
        if not isinstance(decision.get("required_approval"), str) or not decision.get(
            "required_approval"
        ):
            issues.append(f"decisions.{decision_id}.required_approval está ausente")
        dec_status = decision.get("status")
        if dec_status not in {"PENDING", "APPROVED"}:
            issues.append(f"decisions.{decision_id}.status debe ser PENDING o APPROVED")
        elif dec_status == "APPROVED" or "approved_option" in decision:
            if "approved_option" not in decision:
                issues.append(f"decisions.{decision_id}.approved_option requerido cuando status=APPROVED")
            else:
                if valid_options and not _option_in_list(decision["approved_option"], options):
                    issues.append(
                        f"decisions.{decision_id}.approved_option ({decision['approved_option']!r}) no pertenece a options"
                    )
                if dec_status == "APPROVED":
                    if (
                        decision_id == "gsd_analysis_status"
                        and decision.get("approved_option") == "SECONDARY_EXPLORATORY_PENDING_SIMULATION"
                    ):
                        issues.append(
                            "decisions.gsd_analysis_status.approved_option no puede permanecer en SECONDARY_EXPLORATORY_PENDING_SIMULATION cuando status=APPROVED"
                        )
                    if decision_id == "confirmatory_alpha":
                        approved_alpha = decision.get("approved_option")
                        if (
                            isinstance(approved_alpha, bool)
                            or not isinstance(approved_alpha, (int, float))
                            or not 0.0 < float(approved_alpha) < 0.5
                        ):
                            issues.append(
                                "decisions.confirmatory_alpha.approved_option debe ser un número en (0, 0.5) cuando status=APPROVED"
                            )

    if is_approved:
        issues.extend(_decision_hierarchy_consistency_issues(decisions, hierarchy))

    pilot_policy = _mapping(contract.get("pilot_policy"), "pilot_policy", issues)
    if pilot_policy.get("pilot_split_active") is not False:
        issues.append("pilot_policy.pilot_split_active debe ser false")
    if pilot_policy.get("all_eligible_datasets_reusable") is not True:
        issues.append("pilot_policy.all_eligible_datasets_reusable debe ser true")
    if pilot_policy.get("engineering_diagnostics_non_tuning_disclosure_required") is not True:
        issues.append(
            "pilot_policy.engineering_diagnostics_non_tuning_disclosure_required debe ser true"
        )
    pilot_use = _mapping(
        pilot_policy.get("historical_performance_use"),
        "pilot_policy.historical_performance_use",
        issues,
    )
    for flag in ("confirmatory_selection", "margin_selection", "confirmatory_claims"):
        if pilot_use.get(flag) != "FORBIDDEN":
            issues.append(
                f"pilot_policy.historical_performance_use.{flag} debe ser FORBIDDEN"
            )

    if "execution_policy" in contract:
        exec_pol = _mapping(contract.get("execution_policy"), "execution_policy", issues)
        if exec_pol.get("mode") not in {"PRAGMATIC_GITHUB_REPRODUCIBLE", "STRICT_FROZEN_GOVERNANCE"}:
            issues.append("execution_policy.mode inválido")
        min_ds = exec_pol.get("min_complete_datasets")
        if isinstance(min_ds, bool) or not isinstance(min_ds, int) or min_ds < 2:
            issues.append("execution_policy.min_complete_datasets debe ser un entero >= 2")

    if "sampler_failure_isolation" in contract:
        iso = _mapping(contract.get("sampler_failure_isolation"), "sampler_failure_isolation", issues)
        if iso.get("silent_fallback") != "FORBIDDEN":
            issues.append("sampler_failure_isolation.silent_fallback debe ser FORBIDDEN")
        core_set = _string_set(
            iso.get("core_zero_attrition_samplers"),
            "sampler_failure_isolation.core_zero_attrition_samplers",
            issues,
        )
        if core_set != set(H1_CORE_SAMPLERS):
            issues.append("sampler_failure_isolation.core_zero_attrition_samplers debe ser [SMOTE, ROS, RUS]")
        sec_set = _string_set(
            iso.get("conditional_secondary_samplers"),
            "sampler_failure_isolation.conditional_secondary_samplers",
            issues,
        )
        if sec_set != set(H1_SECONDARY_SAMPLERS):
            issues.append("sampler_failure_isolation.conditional_secondary_samplers debe ser [ADASYN]")

    return sorted(set(issues))


def _decision_hierarchy_consistency_issues(
    decisions: Mapping[str, Any], hierarchy: Mapping[str, Any]
) -> list[str]:
    """Check cross-section consistency between approved decisions and hypothesis hierarchy."""
    issues: list[str] = []
    multiplicity = hierarchy.get("multiplicity_proposal")
    if isinstance(multiplicity, Mapping):
        alpha_dec = decisions.get("confirmatory_alpha")
        if isinstance(alpha_dec, Mapping) and alpha_dec.get("status") == "APPROVED":
            approved_alpha = alpha_dec.get("approved_option")
            alpha_val = multiplicity.get("familywise_alpha")
            if (
                not isinstance(approved_alpha, bool)
                and isinstance(approved_alpha, (int, float))
                and not isinstance(alpha_val, bool)
                and isinstance(alpha_val, (int, float))
                and abs(float(approved_alpha) - float(alpha_val)) > 1e-12
            ):
                issues.append(
                    "decisions.confirmatory_alpha.approved_option difiere de hypothesis_hierarchy.multiplicity_proposal.familywise_alpha"
                )
        mult_dec = decisions.get("multiplicity_correction")
        if (
            isinstance(mult_dec, Mapping)
            and mult_dec.get("status") == "APPROVED"
            and mult_dec.get("approved_option") != multiplicity.get("policy")
        ):
            issues.append(
                "decisions.multiplicity_correction.approved_option difiere de hypothesis_hierarchy.multiplicity_proposal.policy"
            )

    contextual = hierarchy.get("contextual_multidimensional_proposal")
    if isinstance(contextual, Mapping):
        gsd_dec = decisions.get("gsd_analysis_status")
        gsd = contextual.get("gsd")
        if (
            isinstance(gsd_dec, Mapping)
            and gsd_dec.get("status") == "APPROVED"
            and isinstance(gsd, Mapping)
        ):
            approved_gsd = gsd_dec.get("approved_option")
            if (
                approved_gsd in APPROVED_GSD_DECISION_TO_HIERARCHY_STATUS
                and gsd.get("status") != APPROVED_GSD_DECISION_TO_HIERARCHY_STATUS[approved_gsd]
            ):
                issues.append(
                    "decisions.gsd_analysis_status.approved_option contradice hypothesis_hierarchy.contextual_multidimensional_proposal.gsd.status"
                )
        if contextual.get("proposed_context_count") == H1_PROPOSED_CONTEXT_COUNT:
            for grid_dec in ("primary_selector", "selected_feature_count", "primary_classifier"):
                dec_entry = decisions.get(grid_dec)
                if (
                    isinstance(dec_entry, Mapping)
                    and dec_entry.get("status") == "APPROVED"
                    and dec_entry.get("approved_option") != "ALL_PRESPECIFIED_EQUAL_WEIGHT"
                ):
                    issues.append(
                        f"decisions.{grid_dec}.approved_option contradice proposed_context_count=144"
                    )
            sampler_dec = decisions.get("sampler_analysis_scope")
            if (
                isinstance(sampler_dec, Mapping)
                and sampler_dec.get("status") == "APPROVED"
                and sampler_dec.get("approved_option") != "GLOBAL_PLUS_FOUR_SEPARATE_SAMPLERS"
            ):
                issues.append(
                    "decisions.sampler_analysis_scope.approved_option contradice proposed_context_count=144"
                )
    cal_dec = decisions.get("calibrator")
    if (
        isinstance(cal_dec, Mapping)
        and cal_dec.get("status") == "APPROVED"
        and cal_dec.get("approved_option") != "NONE_CALIBRATION_FREE"
    ):
        issues.append(
            "decisions.calibrator.approved_option debe ser NONE_CALIBRATION_FREE en benchmark calibration-free"
        )
    cal_contrast_dec = decisions.get("calibration_contrasts")
    if isinstance(cal_contrast_dec, Mapping) and cal_contrast_dec.get("status") == "APPROVED":
        approved_cc = cal_contrast_dec.get("approved_option")
        cal_fam = hierarchy.get("calibration_family")
        cal_fam_status = cal_fam.get("status") if isinstance(cal_fam, Mapping) else None
        expected_cal_map = {
            "OMIT": "OMITTED_CALIBRATION_FREE_RANKING_BENCHMARK",
            "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF": "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF",
        }
        if approved_cc not in expected_cal_map:
            issues.append(
                "decisions.calibration_contrasts.approved_option debe ser OMIT o SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF en benchmark calibration-free"
            )
        elif cal_fam_status != expected_cal_map[approved_cc]:
            issues.append(
                "decisions.calibration_contrasts.approved_option contradice hypothesis_hierarchy.calibration_family.status"
            )
    return issues


def contract_approval_issues(contract: Mapping[str, Any]) -> list[str]:
    """Return every reason the draft cannot yet be scientifically approved."""
    issues = validate_scientific_contract(contract)
    if contract.get("contract_status") != "APPROVED":
        issues.append("contract_status no es APPROVED")
    decisions = contract.get("decisions", {})
    if isinstance(decisions, Mapping):
        for decision_id in sorted(REQUIRED_DECISIONS):
            raw = decisions.get(decision_id)
            if not isinstance(raw, Mapping) or raw.get("status") != "APPROVED":
                issues.append(f"decisions.{decision_id} permanece PENDING")
            else:
                options = raw.get("options")
                if not isinstance(options, list) or not _option_in_list(
                    raw.get("approved_option"), options
                ):
                    issues.append(
                        f"decisions.{decision_id}.approved_option ausente o fuera de options"
                    )
    hierarchy = contract.get("hypothesis_hierarchy", {})
    if not isinstance(hierarchy, Mapping):
        issues.append("hypothesis_hierarchy ausente")
    else:
        if hierarchy.get("primary_family_decision") != "APPROVED":
            issues.append("hypothesis_hierarchy.primary_family_decision permanece PENDING")
        if (
            not isinstance(hierarchy.get("multiplicity_proposal"), Mapping)
            or hierarchy["multiplicity_proposal"].get("status") != "APPROVED"
        ):
            issues.append("hypothesis_hierarchy.multiplicity_proposal.status no es APPROVED")
        contextual = hierarchy.get("contextual_multidimensional_proposal")
        if not isinstance(contextual, Mapping) or contextual.get("status") != "APPROVED":
            issues.append(
                "hypothesis_hierarchy.contextual_multidimensional_proposal.status no es APPROVED"
            )
        elif (
            not isinstance(contextual.get("gsd"), Mapping)
            or contextual["gsd"].get("status")
            not in {"EXPLORATORY_APPROVED", "APPROVED", "OMIT"}
        ):
            issues.append(
                "hypothesis_hierarchy.contextual_multidimensional_proposal.gsd.status permanece pendiente"
            )
        relevance = hierarchy.get("practical_relevance")
        if not isinstance(relevance, Mapping) or relevance.get("status") not in {
            "NOT_ASSESSABLE_APPROVED",
            "APPROVED",
        }:
            issues.append("hypothesis_hierarchy.practical_relevance.status permanece pendiente")
    if isinstance(decisions, Mapping) and isinstance(hierarchy, Mapping):
        issues.extend(_decision_hierarchy_consistency_issues(decisions, hierarchy))
    return sorted(set(issues))


def assert_exact_pairing(first: PairingSignature, second: PairingSignature) -> None:
    """Reject a contrast if design, observations, or tuning fairness differ."""
    differing = [
        field
        for field in PairingSignature.__dataclass_fields__
        if getattr(first, field) != getattr(second, field)
    ]
    if differing:
        raise PairedContrastError(f"Contraste no pareado; difieren campos: {differing}")


def assert_e1_e2_order_only(first: RouteSpecification, second: RouteSpecification) -> None:
    """Prove E1 and E2 differ only by selection/resampling order."""
    by_name = {first.route: first, second.route: second}
    if set(by_name) != {"E1", "E2"}:
        raise OrderEffectError("La comparación de orden requiere exactamente E1 y E2.")
    e1, e2 = by_name["E1"], by_name["E2"]
    if e1.sampler != e2.sampler or e1.sampler not in ACTUAL_RESAMPLERS:
        raise OrderEffectError("E1/E2 deben usar el mismo remuestreador real.")
    if e1.class_weighting or e2.class_weighting:
        raise OrderEffectError("El efecto de orden no admite class weighting.")
    if e1.operations != ("preprocess", "select", "resample", "fit_classifier"):
        raise OrderEffectError("E1 no conserva selección antes de remuestreo.")
    if e2.operations != ("preprocess", "resample", "select", "fit_classifier"):
        raise OrderEffectError("E2 no conserva remuestreo antes de selección.")
    assert_exact_pairing(e1.pairing, e2.pairing)


def assert_r0_weighting_only(first: RouteSpecification, second: RouteSpecification) -> None:
    """Prove R0_NONE and R0_CW differ only by classifier class weighting."""
    by_name = {first.route: first, second.route: second}
    if set(by_name) != {"R0_NONE", "R0_CW"}:
        raise ScientificContractError(
            "La comparación de baselines requiere exactamente R0_NONE y R0_CW."
        )
    none, weighted = by_name["R0_NONE"], by_name["R0_CW"]
    if none.sampler != "NONE" or weighted.sampler != "NONE":
        raise ScientificContractError("Los baselines R0 no pueden remuestrear.")
    if none.class_weighting or not weighted.class_weighting:
        raise ScientificContractError(
            "R0_NONE debe ser no ponderado y R0_CW debe ponderar la pérdida."
        )
    if none.operations != (
        "preprocess",
        "select",
        "fit_unweighted_classifier",
    ):
        raise ScientificContractError("R0_NONE no conserva su secuencia autorizada.")
    if weighted.operations != (
        "preprocess",
        "select",
        "fit_class_weighted_classifier",
    ):
        raise ScientificContractError("R0_CW no conserva su secuencia autorizada.")
    assert_exact_pairing(none.pairing, weighted.pairing)


def assert_order_sampler_eligible(sampler: str, pooled_family: str) -> None:
    """Block baselines and prohibit pooling RUS with synthetic resamplers."""
    sampler_up = sampler.upper()
    family_up = str(pooled_family).upper()
    if sampler_up in BASELINE_INTERVENTIONS:
        raise OrderEffectError(f"{sampler_up} no ejecuta un orden de remuestreo elegible.")
    if sampler_up not in ACTUAL_RESAMPLERS:
        raise OrderEffectError(f"Remuestreador no registrado: {sampler_up}.")
    if sampler_up == "RUS" and family_up == "SYNTHETIC_GEOMETRIC":
        raise OrderEffectError("RUS no puede agruparse con SMOTE/ADASYN.")
    if sampler_up in SYNTHETIC_RESAMPLERS and family_up != "SYNTHETIC_GEOMETRIC":
        raise OrderEffectError("SMOTE/ADASYN requieren la familia SYNTHETIC_GEOMETRIC.")
    if sampler_up == "RUS" and family_up != "UNDERSAMPLING":
        raise OrderEffectError("RUS requiere la familia UNDERSAMPLING.")
    if sampler_up == "ROS" and family_up != "RANDOM_OVERSAMPLING":
        raise OrderEffectError("ROS requiere la familia RANDOM_OVERSAMPLING.")


def collapse_legacy_baseline_predictions(
    intervention: str, e1_predictions: Sequence[float], e2_predictions: Sequence[float]
) -> np.ndarray:
    """Collapse duplicate legacy E1/E2 NONE or CW runs into one baseline result."""
    intervention_up = intervention.upper()
    if intervention_up not in BASELINE_INTERVENTIONS:
        raise ScientificContractError("Sólo NONE/CW pueden colapsarse como baseline estructural.")
    first = np.asarray(e1_predictions, dtype=float)
    second = np.asarray(e2_predictions, dtype=float)
    if first.ndim != 1 or second.ndim != 1 or first.size == 0:
        raise ScientificContractError(
            "Las predicciones baseline legacy deben ser vectores 1D no vacíos."
        )
    if (
        first.shape != second.shape
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
        or not np.allclose(first, second, rtol=0.0, atol=1e-12)
    ):
        raise ScientificContractError(
            f"Las ejecuciones legacy {intervention_up} no son idénticas y no pueden colapsarse."
        )
    return first.copy()


def assert_tost_eligible(contrast_id: str, approved_contrasts: Sequence[str]) -> None:
    """TOST is opt-in and structural baseline duplicates are never eligible."""
    if isinstance(approved_contrasts, (str, bytes)) or not isinstance(approved_contrasts, Iterable):
        raise OrderEffectError(
            "approved_contrasts debe ser una secuencia de identificadores de contraste, no una cadena."
        )
    contrast_norm = str(contrast_id).strip().upper()
    if not contrast_norm:
        raise OrderEffectError("contrast_id no puede estar vacío.")
    if contrast_norm in STRUCTURAL_ZERO_TOST_CONTRASTS:
        raise OrderEffectError("Un cero estructural NONE/CW no puede entrar en TOST.")
    approved_set = {str(item).strip().upper() for item in approved_contrasts}
    if contrast_norm not in approved_set:
        raise OrderEffectError(f"TOST no está aprobado para {contrast_id}.")


def improvement_delta(
    metric: str, intervention_value: float, comparator_value: float
) -> float:
    """Return an effect whose positive direction always means improvement."""
    metric_up = metric.upper()
    if metric_up in {"AUPRC", "AUC", "BSS"}:
        return float(intervention_value - comparator_value)
    if metric_up in {"BRIER", "LOG_LOSS", "ECE", "ECE_QUANTILE"}:
        return float(comparator_value - intervention_value)
    raise ScientificContractError(f"Métrica sin dirección registrada: {metric}.")


def order_delta(e2_auprc: float, e1_auprc: float) -> float:
    """Primary order effect: E2 minus E1."""
    return improvement_delta("AUPRC", e2_auprc, e1_auprc)


def assert_validity_claim(source_category: str, claimed_category: str) -> None:
    """Prevent benchmark-only or invalid artifacts from being promoted to higher validity."""
    source = str(source_category).strip().upper()
    claim = str(claimed_category).strip().upper()
    if source not in DATA_VALIDITY_CATEGORIES or claim not in DATA_VALIDITY_CATEGORIES:
        raise ScientificContractError("Categoría de validez desconocida.")
    if claim not in ALLOWED_VALIDITY_CLAIMS[source]:
        raise ScientificContractError(f"{source} nunca puede etiquetarse {claim}.")
