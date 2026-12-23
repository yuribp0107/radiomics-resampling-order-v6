import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from radiomics_resampling.configuration import (
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.loaders import DatasetLoader
from radiomics_resampling.preprocessing import compute_fold_selection_stability
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.scientific_contract import (
    OrderEffectError,
    PairingSignature,
    PairedContrastError,
    RouteSpecification,
    ScientificContractError,
    assert_e1_e2_order_only,
    assert_exact_pairing,
    assert_order_sampler_eligible,
    assert_r0_weighting_only,
    assert_tost_eligible,
    assert_validity_claim,
    collapse_legacy_baseline_predictions,
    contract_approval_issues,
    improvement_delta,
    load_scientific_contract,
    order_delta,
    validate_scientific_contract,
)
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits


CONTRACT_PATH = "configs/scientific_contract.yaml"


def _pairing() -> PairingSignature:
    return PairingSignature(
        outer_split_hash="outer",
        inner_split_hash="inner",
        sample_ids=("S1", "S2", "S3", "S4"),
        labels=(0, 1, 0, 1),
        outer_folds=(0, 0, 1, 1),
        selector="ANOVA",
        k=32,
        classifier="LR",
        oof_policy="FOLD_WEIGHTED_DISCRIMINATION_WITHIN_REPEAT",
        seed=42,
        tuning_budget_hash="budget",
    )


def _route(name: str, sampler: str = "SMOTE") -> RouteSpecification:
    operations = {
        "E1": ("preprocess", "select", "resample", "fit_classifier"),
        "E2": ("preprocess", "resample", "select", "fit_classifier"),
        "R0_NONE": ("preprocess", "select", "fit_unweighted_classifier"),
        "R0_CW": ("preprocess", "select", "fit_class_weighted_classifier"),
    }[name]
    return RouteSpecification(
        route=name,
        operations=operations,
        sampler=sampler,
        class_weighting=name == "R0_CW",
        pairing=_pairing(),
    )


def _training_fixture() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(340)
    y = np.array([0] * 45 + [1] * 15)
    X = pd.DataFrame(rng.normal(size=(len(y), 8)), columns=[f"f{i}" for i in range(8)])
    X.loc[y == 1, "f0"] += 0.35
    ids = np.array([f"S{i:03d}" for i in range(len(y))])
    return X, y, ids


def test_machine_readable_contract_preserves_authorized_scope_and_is_approved():
    contract = load_scientific_contract(CONTRACT_PATH)
    assert contract["contract_status"] == "APPROVED"
    assert contract["upstream"]["commit"] == "f757f7b2f2659800a5c0951ec91ff9b37abab130"
    assert contract["claims"]["permitted"].startswith("PAIRED_METHODOLOGICAL_BENCHMARK")
    assert contract["data_eligibility"]["permitted_category"] == "BENCHMARK_ONLY_ELIGIBLE"
    assert set(contract["estimands"]["order"]["primary_samplers"]) == {
        "SMOTE", "ADASYN", "ROS", "RUS"
    }
    hierarchy = contract["hypothesis_hierarchy"]
    sampler_family = hierarchy["sampler_heterogeneity_family"]
    assert set(sampler_family["planned_contrasts"]) == {
        "OVERSAMPLING_MINUS_RUS",
        "SYNTHETIC_MINUS_ROS",
        "SMOTE_MINUS_ADASYN",
    }
    assert set(sampler_family["sampler_specific_effects"]) == {
        "SMOTE", "ADASYN", "ROS", "RUS"
    }
    assert hierarchy["multiplicity_proposal"]["policy"] == "HOLM_FOUR_RAW_PVALUES"
    cal_family = hierarchy["calibration_family"]
    assert cal_family["status"] == "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF"
    assert cal_family["method"] == "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING"
    assert cal_family["included_classifiers"] == ["LR", "RF"]
    assert cal_family["excluded_classifiers"] == ["SVM"]
    assert cal_family["exclusion_reason"] == "NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
    assert cal_family["metrics"] == ["BRIER", "BSS", "LOG_LOSS", "ECE_QUANTILE"]
    assert cal_family["diagnostic_metrics"] == [
        "CITL",
        "CALIBRATION_SLOPE",
        "CALIBRATION_SLOPE_STRATOS_L2",
    ]
    assert cal_family["separate_from_discrimination"] is True
    contextual = hierarchy["contextual_multidimensional_proposal"]
    assert contextual["included_k_values"] == [2, 4, 8, 16]
    assert contextual["proposed_context_count"] == 144
    assert contextual["gsd"]["status"] == "OMIT"
    assert len(contract["decisions"]) == 14
    for removed in (
        "mixed_effects_model",
        "random_effects_structure",
        "convergence_policy",
        "singularity_policy",
    ):
        assert removed not in contract["decisions"]
    assert contract["decisions"]["dataset_family_clustering"]["approved_option"] == (
        "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP"
    )
    assert contract["decisions"]["pilot_result_use"]["approved_option"] == (
        "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS"
    )
    assert contract["pilot_policy"]["pilot_split_active"] is False
    assert contract["pilot_policy"]["all_eligible_datasets_reusable"] is True
    assert contract_approval_issues(contract) == []


def test_executable_configuration_is_bound_to_approved_contract():
    config = load_experiment_config("configs/confirmatory_experiment.yaml")
    assert config["scientific_contract"]["path"] == CONTRACT_PATH
    assert config["scientific_contract"]["approval_status"] == "APPROVED"
    assert config["search_space"]["samplers"] == ["RUS", "ROS", "SMOTE", "ADASYN"]
    assert config["search_space"]["k_values"] == [2, 4, 8, 16]
    assert config["inference"]["contextual_analysis"]["proposed_context_count"] == 144
    assert config["inference"]["contextual_analysis"]["contexts_per_sampler"] == 36
    assert config["inference"]["contextual_analysis"]["gsd_status"] == "OMIT"
    assert config["search_space"]["baseline_routes"] == ["R0_NONE", "R0_CW"]
    assert not {"NONE", "CW"}.intersection(config["search_space"]["samplers"])
    issues = confirmatory_configuration_issues(config, ".")
    assert issues == []
    strict_issues = confirmatory_configuration_issues(config, ".", strict_release=True)
    assert any("governance.approval_record_path" in issue for issue in strict_issues)
    assert any("privacy.key_id" in issue for issue in strict_issues)
    assert any("reproducibility.dependency_lock" in issue for issue in strict_issues)


def test_e1_e2_only_authorized_difference_is_operation_order():
    assert_e1_e2_order_only(_route("E1"), _route("E2"))
    assert_e1_e2_order_only(_route("E1", "ROS"), _route("E2", "ROS"))


def test_e1_e2_reject_different_sampler_even_when_both_are_actual():
    with pytest.raises(OrderEffectError, match="mismo remuestreador"):
        assert_e1_e2_order_only(
            _route("E1", "SMOTE"),
            _route("E2", "ADASYN"),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("outer_split_hash", "different-outer"),
        ("inner_split_hash", "different-inner"),
        ("sample_ids", ("S1", "S2", "S3", "X")),
        ("labels", (0, 1, 1, 0)),
        ("outer_folds", (0, 1, 0, 1)),
        ("selector", "MI"),
        ("k", 64),
        ("classifier", "RF"),
        ("oof_policy", "OTHER_OOF_POLICY"),
        ("seed", 43),
        ("tuning_budget_hash", "different-budget"),
    ],
)
def test_pairing_rejects_data_fold_seed_model_or_budget_mismatch(field, value):
    with pytest.raises(PairedContrastError, match=field):
        assert_exact_pairing(_pairing(), replace(_pairing(), **{field: value}))


def test_materialized_outer_and_inner_folds_can_be_reused_by_every_route():
    X, y, _ = _training_fixture()
    outer = list(
        DatasetLoader.get_outer_cv_splits(
            X, y, n_splits=3, n_repeats=1, random_state=42
        )
    )
    assert len(outer) == 3
    _, _, outer_train, outer_test = outer[0]
    inner = build_inner_splits(y[outer_train], None, n_splits=3, random_state=42)
    first = [(train.copy(), val.copy()) for train, val in inner]
    second = [(train.copy(), val.copy()) for train, val in inner]
    assert all(
        np.array_equal(a_train, b_train) and np.array_equal(a_val, b_val)
        for (a_train, a_val), (b_train, b_val) in zip(first, second)
    )
    assert set(outer_train).isdisjoint(outer_test)


@pytest.mark.parametrize("sampler", ["SMOTE", "ADASYN"])
def test_synthetic_resamplers_generate_training_observations(sampler):
    X, y, _ = _training_fixture()
    X_resampled, y_resampled, metrics = ResamplingEngine(
        sampler, random_state=42
    ).fit_resample(X.to_numpy(), y)
    assert len(X_resampled) == len(y_resampled) > len(y)
    assert metrics["n_synthetic_samples"] > 0
    before = np.bincount(y)
    after = np.bincount(y_resampled)
    assert after[0] == before[0]
    assert after[1] > before[1]


def test_rus_executes_actual_undersampling():
    X, y, _ = _training_fixture()
    X_resampled, y_resampled, metrics = ResamplingEngine(
        "RUS", random_state=42
    ).fit_resample(X.to_numpy(), y)
    assert len(X_resampled) == len(y_resampled) < len(y)
    assert metrics["n_synthetic_samples"] == 0
    assert np.bincount(y_resampled).tolist() == [15, 15]


@pytest.mark.parametrize(
    "route,expected_weight,expected_order",
    [
        (
            "R0_NONE",
            None,
            ["preprocess", "select", "fit_unweighted_classifier"],
        ),
        (
            "R0_CW",
            "balanced",
            ["preprocess", "select", "fit_class_weighted_classifier"],
        ),
    ],
)
def test_explicit_baselines_do_not_resample_and_only_cw_weights_loss(
    route, expected_weight, expected_order
):
    X, y, ids = _training_fixture()
    splits = build_inner_splits(y, None, n_splits=3, random_state=42)
    estimator = RouteAwareNestedEstimator(
        route=route,
        selector="ANOVA",
        k=4,
        sampler="NONE",
        classifier="LR",
        random_state=42,
        param_grid={"C": [1.0]},
    ).fit(X, y, None, splits, ids)
    metrics = estimator.sampler_metrics_
    assert metrics["status"] == "NO_RESAMPLING"
    assert metrics["n_samples_before"] == metrics["n_samples_after"] == len(y)
    assert metrics["operation_order"] == expected_order
    assert estimator.fitted_route_.classifier.class_weight == expected_weight


@pytest.mark.parametrize("route", ["R0_NONE", "R0_CW"])
def test_explicit_baselines_reject_a_resampler(route):
    with pytest.raises(ValueError, match="sampler='NONE'"):
        RouteAwareNestedEstimator(
            route, "ANOVA", 4, "SMOTE", "LR", 42, {"C": [1.0]}
        )


def test_r0_none_and_r0_cw_differ_only_by_class_weighting():
    assert_r0_weighting_only(
        _route("R0_NONE", "NONE"),
        _route("R0_CW", "NONE"),
    )
    with pytest.raises(PairedContrastError, match="sample_ids"):
        assert_r0_weighting_only(
            _route("R0_NONE", "NONE"),
            replace(
                _route("R0_CW", "NONE"),
                pairing=replace(_pairing(), sample_ids=("S1", "S2", "S3", "X")),
            ),
        )


def test_every_intervention_baseline_contrast_requires_exact_pairing():
    intervention_signature = _pairing()
    none_signature = _pairing()
    assert_exact_pairing(intervention_signature, none_signature)
    with pytest.raises(PairedContrastError, match="outer_split_hash"):
        assert_exact_pairing(
            intervention_signature,
            replace(none_signature, outer_split_hash="different-outer"),
        )


@pytest.mark.parametrize("intervention", ["NONE", "CW"])
def test_legacy_none_cw_duplicates_collapse_once_and_cannot_enter_tost(intervention):
    predictions = np.array([0.1, 0.7, 0.2, 0.8])
    collapsed = collapse_legacy_baseline_predictions(
        intervention, predictions, predictions.copy()
    )
    assert np.array_equal(collapsed, predictions)
    with pytest.raises(OrderEffectError, match="estructural"):
        assert_tost_eligible(f"E2_{intervention}_MINUS_E1_{intervention}", [])


def test_nonidentical_legacy_baselines_fail_instead_of_being_averaged():
    with pytest.raises(ScientificContractError, match="no son idénticas"):
        collapse_legacy_baseline_predictions("NONE", [0.1, 0.2], [0.1, 0.3])


@pytest.mark.parametrize("sampler", ["NONE", "CW"])
def test_none_and_cw_cannot_enter_order_effect(sampler):
    with pytest.raises(OrderEffectError, match="no ejecuta"):
        assert_order_sampler_eligible(sampler, "NON_RESAMPLING")


def test_rus_cannot_be_pooled_with_synthetic_resamplers():
    with pytest.raises(OrderEffectError, match="no puede agruparse"):
        assert_order_sampler_eligible("RUS", "SYNTHETIC_GEOMETRIC")
    assert_order_sampler_eligible("RUS", "UNDERSAMPLING")
    assert_order_sampler_eligible("SMOTE", "SYNTHETIC_GEOMETRIC")
    assert_order_sampler_eligible("ADASYN", "SYNTHETIC_GEOMETRIC")


def test_order_route_rejects_none_even_if_legacy_engine_can_execute_it():
    with pytest.raises(OrderEffectError, match="remuestreador real"):
        assert_e1_e2_order_only(_route("E1", "NONE"), _route("E2", "NONE"))


def test_tost_is_opt_in_not_automatic():
    with pytest.raises(OrderEffectError, match="no está aprobado"):
        assert_tost_eligible("E2_SMOTE_MINUS_E1_SMOTE", [])
    assert_tost_eligible(
        "E2_SMOTE_MINUS_E1_SMOTE", ["E2_SMOTE_MINUS_E1_SMOTE"]
    )


def test_metric_effect_directions_make_positive_mean_improvement():
    assert improvement_delta("AUPRC", 0.55, 0.50) == pytest.approx(0.05)
    assert improvement_delta("AUC", 0.75, 0.70) == pytest.approx(0.05)
    assert improvement_delta("BRIER", 0.15, 0.20) == pytest.approx(0.05)
    assert improvement_delta("LOG_LOSS", 0.40, 0.45) == pytest.approx(0.05)
    assert order_delta(0.55, 0.50) == pytest.approx(0.05)


def test_benchmark_only_dataset_cannot_be_labeled_strict():
    with pytest.raises(ScientificContractError, match="nunca"):
        assert_validity_claim("BENCHMARK_ONLY_ELIGIBLE", "STRICT_ELIGIBLE")
    assert_validity_claim(
        "BENCHMARK_ONLY_ELIGIBLE", "BENCHMARK_ONLY_ELIGIBLE"
    )


def test_contract_cannot_be_approved_while_required_decisions_are_pending():
    contract = load_scientific_contract(CONTRACT_PATH)
    incomplete = copy.deepcopy(contract)
    incomplete["decisions"]["primary_selector"]["status"] = "PENDING"
    incomplete["hypothesis_hierarchy"]["primary_family_decision"] = "PENDING"
    issues = contract_approval_issues(incomplete)
    assert any("primary_selector" in issue for issue in issues)
    assert any("primary_family_decision" in issue for issue in issues)


def _approved_contract() -> dict:
    contract = copy.deepcopy(load_scientific_contract(CONTRACT_PATH))
    contract["contract_status"] = "APPROVED"
    for spec in contract["decisions"].values():
        spec["status"] = "APPROVED"
        spec["approved_option"] = spec["recommended_option"]
    contract["decisions"]["gsd_analysis_status"]["approved_option"] = "EXPLORATORY_APPROVED"
    hierarchy = contract["hypothesis_hierarchy"]
    hierarchy["primary_family_decision"] = "APPROVED"
    hierarchy["multiplicity_proposal"]["status"] = "APPROVED"
    hierarchy["contextual_multidimensional_proposal"]["status"] = "APPROVED"
    hierarchy["contextual_multidimensional_proposal"]["gsd"]["status"] = "EXPLORATORY_APPROVED"
    hierarchy["practical_relevance"]["status"] = "NOT_ASSESSABLE_APPROVED"
    hierarchy["practical_relevance"]["threshold"] = None
    return contract


def test_validity_claim_lattice_blocks_all_invalid_promotions_and_relabelings():
    assert_validity_claim("STRICT_ELIGIBLE", "STRICT_ELIGIBLE")
    assert_validity_claim("STRICT_ELIGIBLE", "BENCHMARK_ONLY_ELIGIBLE")
    assert_validity_claim("BENCHMARK_ONLY_ELIGIBLE", "BENCHMARK_ONLY_ELIGIBLE")
    assert_validity_claim("PENDING_EVIDENCE", "PENDING_EVIDENCE")
    assert_validity_claim("INELIGIBLE", "INELIGIBLE")
    for source, claim in (
        ("INELIGIBLE", "BENCHMARK_ONLY_ELIGIBLE"),
        ("INELIGIBLE", "STRICT_ELIGIBLE"),
        ("PENDING_EVIDENCE", "BENCHMARK_ONLY_ELIGIBLE"),
        ("PENDING_EVIDENCE", "STRICT_ELIGIBLE"),
        ("BENCHMARK_ONLY_ELIGIBLE", "STRICT_ELIGIBLE"),
    ):
        with pytest.raises(ScientificContractError, match="nunca"):
            assert_validity_claim(source, claim)


def test_approved_contract_rejects_internal_decision_hierarchy_mismatches():
    base = _approved_contract()
    assert contract_approval_issues(base) == []

    bad_gsd_pending = copy.deepcopy(base)
    bad_gsd_pending["decisions"]["gsd_analysis_status"]["approved_option"] = (
        "SECONDARY_EXPLORATORY_PENDING_SIMULATION"
    )
    assert any(
        "SECONDARY_EXPLORATORY_PENDING_SIMULATION" in issue
        for issue in contract_approval_issues(bad_gsd_pending)
    )
    assert any(
        "SECONDARY_EXPLORATORY_PENDING_SIMULATION" in issue
        for issue in validate_scientific_contract(bad_gsd_pending)
    )

    bad_alpha_token = copy.deepcopy(base)
    bad_alpha_token["decisions"]["confirmatory_alpha"]["approved_option"] = (
        "OTHER_PRESPECIFIED_VALUE"
    )
    assert any(
        "confirmatory_alpha.approved_option" in issue
        for issue in contract_approval_issues(bad_alpha_token)
    )

    bad_mult = copy.deepcopy(base)
    bad_mult["decisions"]["multiplicity_correction"]["approved_option"] = "BENJAMINI_HOCHBERG"
    assert any(
        "multiplicity_correction.approved_option" in issue
        for issue in contract_approval_issues(bad_mult)
    )

    bad_gsd_mismatch = copy.deepcopy(base)
    bad_gsd_mismatch["decisions"]["gsd_analysis_status"]["approved_option"] = "OMIT"
    assert any(
        "gsd_analysis_status.approved_option" in issue
        for issue in contract_approval_issues(bad_gsd_mismatch)
    )

    bad_selector = copy.deepcopy(base)
    bad_selector["decisions"]["primary_selector"]["approved_option"] = "ANOVA_SINGLE"
    assert any(
        "primary_selector.approved_option" in issue
        for issue in contract_approval_issues(bad_selector)
    )


def test_validate_scientific_contract_checks_inventory_pairing_and_pilot_locks():
    base = load_scientific_contract(CONTRACT_PATH)
    assert validate_scientific_contract(base) == []

    bad_family = copy.deepcopy(base)
    bad_family["local_data_inventory"]["related_families"]["BraTS_UPENN"][
        "automatic_reclassification"
    ] = "ALLOWED"
    assert any("BraTS_UPENN" in issue for issue in validate_scientific_contract(bad_family))

    bad_pairing = copy.deepcopy(base)
    bad_pairing["pairing"]["legacy_none_cw_e1_e2"]["collapse_to_one_baseline"] = False
    assert any(
        "collapse_to_one_baseline" in issue
        for issue in validate_scientific_contract(bad_pairing)
    )

    bad_pilot = copy.deepcopy(base)
    bad_pilot["pilot_policy"]["historical_performance_use"]["confirmatory_selection"] = (
        "ALLOWED"
    )
    assert any(
        "confirmatory_selection" in issue
        for issue in validate_scientific_contract(bad_pilot)
    )

    bad_pilot_split = copy.deepcopy(base)
    bad_pilot_split["pilot_policy"]["pilot_split_active"] = True
    assert any(
        "pilot_split_active" in issue
        for issue in validate_scientific_contract(bad_pilot_split)
    )

    extra_mixed = copy.deepcopy(base)
    extra_mixed["decisions"]["mixed_effects_model"] = {
        "options": ["OMIT"],
        "recommended_option": "OMIT",
        "approved_option": "OMIT",
        "methodological_consequences": "Should be rejected as extra.",
        "required_approval": "STATISTICAL_AUTHORITY",
        "status": "APPROVED",
    }
    assert any(
        "mixed_effects_model" in issue
        for issue in validate_scientific_contract(extra_mixed)
    )

    bad_route = copy.deepcopy(base)
    bad_route["routes"]["R0_NONE"]["order_effect_eligible"] = True
    assert any(
        "R0_NONE.order_effect_eligible" in issue
        for issue in validate_scientific_contract(bad_route)
    )


def test_collapse_legacy_baseline_and_tost_edge_cases():
    with pytest.raises(ScientificContractError, match="1D no vacíos"):
        collapse_legacy_baseline_predictions("NONE", [], [])
    with pytest.raises(ScientificContractError, match="1D no vacíos"):
        collapse_legacy_baseline_predictions("CW", [[0.1, 0.2]], [[0.1, 0.2]])

    for contrast in (" e1_none_minus_e2_none ", "E1_CW_MINUS_E2_CW"):
        with pytest.raises(OrderEffectError, match="estructural"):
            assert_tost_eligible(contrast, [contrast])
    with pytest.raises(OrderEffectError, match="no una cadena"):
        assert_tost_eligible("E2_SMOTE_MINUS_E1_SMOTE", "E2_SMOTE_MINUS_E1_SMOTE")  # type: ignore[arg-type]


def test_fold_selection_stability_jaccard_and_nogueira():
    identical = compute_fold_selection_stability([[0, 2, 4], [0, 2, 4], [0, 2, 4]], n_features=12)
    assert identical["mean_pairwise_jaccard"] == pytest.approx(1.0)
    assert identical["nogueira_stability"] == pytest.approx(1.0)
    assert identical["mean_effective_k"] == pytest.approx(3.0)

    disjoint = compute_fold_selection_stability([[0, 1], [2, 3], [4, 5]], n_features=12)
    assert disjoint["mean_pairwise_jaccard"] == pytest.approx(0.0)
    assert disjoint["nogueira_stability"] < 0.0

    variable = compute_fold_selection_stability([[0, 1, 2], [0, 1], [0, 2, 3, 4]], n_features=10)
    assert variable["n_folds"] == 3
    assert 0.0 < variable["mean_pairwise_jaccard"] < 1.0
    assert -1.0 <= variable["nogueira_stability"] <= 1.0
    assert variable["std_effective_k"] > 0.0
