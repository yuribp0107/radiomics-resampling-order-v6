import sys
import types

import numpy as np
import pandas as pd
import pytest

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    MixedModelFitError,
    aggregate_h1_context_effects,
    fit_prespecified_mixed_model,
    run_h1_dataset_level_inference,
    run_dataset_level_tost,
)
from radiomics_resampling.scientific_contract import H1_INCLUDED_SELECTORS


def _effects(n=40):
    return pd.DataFrame(
        {
            "dataset_id": [f"D{i:02d}" for i in range(n)],
            "phase": ["confirmatory"] * n,
            "cohort_family": [f"F{i:02d}" for i in range(n)],
            "Delta_AUPRC": np.linspace(-0.002, 0.002, n),
            "status": ["SUCCESS"] * n,
            "experimental_unit": ["dataset"] * n,
        }
    )


def test_dataset_level_tost_uses_exactly_one_effect_per_dataset():
    result = run_dataset_level_tost(_effects(40), margin=0.01, alpha=0.05, design_size=40)
    assert result["experimental_unit"] == "dataset"
    assert result["n_observations"] == 40
    assert result["is_equivalent"] is True
    assert result["p_lower"] < 0.05
    assert result["p_upper"] < 0.05
    assert result["confidence_level"] == 0.9


def test_dataset_level_tost_rejects_fold_or_repeat_pseudoreplication():
    effects = pd.concat([_effects(40), _effects(40).iloc[[0]]], ignore_index=True)
    with pytest.raises(ConfirmatoryInferenceError, match="Pseudorreplicación"):
        run_dataset_level_tost(effects, 0.01, 0.05, 40)


def test_dataset_level_tost_rejects_failed_or_incomplete_design():
    effects = _effects(40)
    effects.loc[0, "status"] = "FAILED"
    with pytest.raises(ConfirmatoryInferenceError, match="fallidos"):
        run_dataset_level_tost(effects, 0.01, 0.05, 40)
    for legacy_n in (20, 27):
        with pytest.raises(ConfirmatoryInferenceError, match="40"):
            run_dataset_level_tost(_effects(legacy_n), 0.01, 0.05, design_size=40)
    with pytest.raises(ConfirmatoryInferenceError, match="al menos 2"):
        run_dataset_level_tost(_effects(1), 0.01, 0.05, design_size=None)
    flex = run_dataset_level_tost(_effects(20), 0.01, 0.05, design_size=None)
    assert flex["n_observations"] == 20


def _h1_context_effects():
    rng = np.random.default_rng(20260914)
    rows = []
    sampler_shift = {"SMOTE": 0.004, "ADASYN": 0.003, "ROS": -0.001, "RUS": -0.004}
    for dataset_index in range(40):
        dataset_noise = rng.normal(0, 0.006)
        for sampler in ("SMOTE", "ADASYN", "ROS", "RUS"):
            for selector in H1_INCLUDED_SELECTORS:
                for k in (2, 4, 8, 16):
                    for classifier in ("LR", "RF", "SVM"):
                        rows.append({
                            "dataset_id": f"D{dataset_index:02d}",
                            "sampler": sampler,
                            "selector": selector,
                            "k": k,
                            "classifier": classifier,
                            "Delta_AUPRC": dataset_noise + sampler_shift[sampler]
                            + rng.normal(0, 0.001),
                            "status": "SUCCESS",
                            "experimental_unit": "dataset",
                        })
    return pd.DataFrame(rows)


def test_h1_aggregates_exactly_144_equal_weight_contexts_per_dataset():
    context = _h1_context_effects()
    aggregated = aggregate_h1_context_effects(context)
    assert len(aggregated) == 40 * 4
    assert set(aggregated["contexts_averaged"]) == {36}
    direct = context.groupby(["dataset_id", "sampler"])["Delta_AUPRC"].mean()
    observed = aggregated.set_index(["dataset_id", "sampler"])["Delta_AUPRC"]
    pd.testing.assert_series_equal(observed.sort_index(), direct.sort_index(), check_names=False)


def test_h1_rejects_incomplete_or_failed_context_grid():
    context = _h1_context_effects()
    with pytest.raises(ConfirmatoryInferenceError, match="144 contextos"):
        aggregate_h1_context_effects(context.iloc[:-1])
    failed = context.copy()
    failed.loc[0, "status"] = "FAILED_COMPUTATIONAL"
    with pytest.raises(ConfirmatoryInferenceError, match="fallidas"):
        aggregate_h1_context_effects(failed)


def test_h1_uses_one_holm_adjustment_and_max_t_is_not_a_gate():
    aggregated = aggregate_h1_context_effects(_h1_context_effects())
    result = run_h1_dataset_level_inference(
        aggregated,
        bootstrap_draws=999,
        seed=20260914,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
    )
    assert result["n_datasets"] == 40
    assert result["multiplicity_policy"] == "HOLM_FOUR_RAW_PVALUES"
    assert result["max_t_complementary"]["role"] == "SECONDARY_COHERENCE_NOT_A_GATE"
    assert set(result["per_sampler"]) == {"SMOTE", "ADASYN", "ROS", "RUS"}
    raw = np.array([
        result["global"]["raw_p"],
        *(value["raw_p"] for value in result["contrasts"].values()),
    ])
    adjusted = np.array([
        result["global"]["holm_p"],
        *(value["holm_p"] for value in result["contrasts"].values()),
    ])
    order = np.argsort(raw)
    expected_ordered = np.maximum.accumulate(
        np.minimum(1.0, raw[order] * np.arange(4, 0, -1))
    )
    expected = np.empty(4)
    expected[order] = expected_ordered
    np.testing.assert_allclose(adjusted, expected)
    assert result["practical_relevance"] == {"status": "NOT_ASSESSABLE", "threshold": None}


def test_h1_default_single_primary_global_and_four_separate_samplers():
    aggregated = aggregate_h1_context_effects(_h1_context_effects())
    result = run_h1_dataset_level_inference(aggregated, alpha=0.05)
    assert result["n_datasets"] == 40
    assert result["multiplicity_policy"] == "NONE_SINGLE_PRIMARY"
    assert result["contrasts"] == {}
    assert result["sampler_heterogeneity_confirmed"] is None
    assert result["max_t_complementary"] is None
    assert result["global"]["reject"] == (result["global"]["raw_p"] <= 0.05)
    assert "holm_p" not in result["global"]
    assert "marginal_ci95" in result["global"]
    assert set(result["per_sampler"]) == {"SMOTE", "ADASYN", "ROS", "RUS"}
    for sampler_name, summary in result["per_sampler"].items():
        assert summary["role"] == "DESCRIPTIVE_SEPARATE_SAMPLER_DISTRIBUTION"
        for field in (
            "estimate",
            "standard_error",
            "std",
            "median",
            "q25",
            "q75",
            "iqr",
            "marginal_ci",
            "marginal_ci95",
        ):
            assert field in summary, f"missing {field} in {sampler_name}"
        assert np.isfinite(summary["estimate"])
        assert summary["iqr"] == pytest.approx(summary["q75"] - summary["q25"])


def test_h1_requires_exactly_40_complete_four_sampler_vectors():
    aggregated = aggregate_h1_context_effects(_h1_context_effects())
    with pytest.raises(ConfirmatoryInferenceError, match="40 datasets"):
        run_h1_dataset_level_inference(
            aggregated.loc[aggregated["dataset_id"] != "D39"],
            design_size=40,
            bootstrap_draws=999,
        )
    flex_res = run_h1_dataset_level_inference(
        aggregated.loc[aggregated["dataset_id"] != "D39"],
        design_size=None,
        bootstrap_draws=999,
    )
    assert flex_res["n_datasets"] == 39
    with pytest.raises(ConfirmatoryInferenceError, match="al menos 2"):
        run_h1_dataset_level_inference(
            aggregated.loc[aggregated["dataset_id"] == "D00"],
            design_size=None,
            bootstrap_draws=999,
        )


def test_mixed_model_requires_scientific_approval():
    with pytest.raises(MixedModelFitError, match="aprobación"):
        fit_prespecified_mixed_model(_effects(), {"scientific_approval": "PENDING"})


def test_delta_mixed_model_rejects_route_fixed_effect():
    spec = _approved_specification()
    spec["formula"] = "Delta_AUPRC ~ route"
    with pytest.raises(MixedModelFitError, match="no puede incluir route"):
        fit_prespecified_mixed_model(_mixed_effects(), spec)


def _install_fake_statsmodels(monkeypatch, result):
    class FakeModel:
        exog = np.ones((40, 1))

        def fit(self, **kwargs):
            return result

    formula = types.ModuleType("statsmodels.formula.api")
    formula.mixedlm = lambda *args, **kwargs: FakeModel()
    exceptions = types.ModuleType("statsmodels.tools.sm_exceptions")
    exceptions.ConvergenceWarning = type("ConvergenceWarning", (Warning,), {})
    monkeypatch.setitem(sys.modules, "statsmodels", types.ModuleType("statsmodels"))
    monkeypatch.setitem(sys.modules, "statsmodels.formula", types.ModuleType("statsmodels.formula"))
    monkeypatch.setitem(sys.modules, "statsmodels.formula.api", formula)
    monkeypatch.setitem(sys.modules, "statsmodels.tools", types.ModuleType("statsmodels.tools"))
    monkeypatch.setitem(sys.modules, "statsmodels.tools.sm_exceptions", exceptions)


def _approved_specification():
    return {
        "scientific_approval": "APPROVED",
        "convergence_failure_policy": "FAIL_ANALYSIS",
        "singularity_policy": "FAIL_ANALYSIS",
        "warning_policy": "FAIL_ANALYSIS",
        "variance_threshold": 1e-10,
        "estimation_method": "REML_LBFGS",
        "formula": "Delta_AUPRC ~ 1",
        "group_column": "cohort_family",
        "dataset_id_column": "dataset_id",
        "dataset_random_effect_policy": "VARIANCE_COMPONENT",
        "dataset_variance_component_justification": "Repeated prespecified configurations per dataset.",
    }


def _mixed_effects():
    base = _effects(20)
    base["cohort_family"] = [f"F{i // 2:02d}" for i in range(len(base))]
    return pd.concat([base, base.assign(Delta_AUPRC=base["Delta_AUPRC"] + 0.0001)])


def test_mixed_model_nonconvergence_is_blocking(monkeypatch):
    result = types.SimpleNamespace(converged=False)
    _install_fake_statsmodels(monkeypatch, result)
    with pytest.raises(MixedModelFitError, match="no convergente"):
        fit_prespecified_mixed_model(_mixed_effects(), _approved_specification())


def test_mixed_model_singularity_is_blocking(monkeypatch):
    result = types.SimpleNamespace(converged=True, cov_re=np.array([[0.0]]))
    _install_fake_statsmodels(monkeypatch, result)
    with pytest.raises(MixedModelFitError, match="singular"):
        fit_prespecified_mixed_model(_mixed_effects(), _approved_specification())


def test_mixed_model_success_reports_diagnostics(monkeypatch):
    params = pd.Series({"Intercept": 0.001})
    confidence = pd.DataFrame({0: [-0.001], 1: [0.003]}, index=["Intercept"])
    result = types.SimpleNamespace(
        converged=True,
        cov_re=np.array([[0.002]]),
        vcomp=np.array([0.001]),
        params=params,
        nobs=40,
        conf_int=lambda: confidence,
    )
    _install_fake_statsmodels(monkeypatch, result)
    report = fit_prespecified_mixed_model(_mixed_effects(), _approved_specification())
    assert report["converged"] is True
    assert report["singular"] is False
    assert report["n_cohort_families"] == 10
    assert report["n_datasets"] == 20
    assert report["convergence_failure_policy"] == "FAIL_ANALYSIS"


@pytest.mark.parametrize("dataset_id", [None, np.nan, "", "   "])
def test_h1_never_silently_drops_missing_dataset_identity(dataset_id):
    frame = pd.DataFrame([{
        "dataset_id": dataset_id, "sampler": "SMOTE", "selector": "ANOVA",
        "k": 8, "classifier": "LR", "Delta_AUPRC": 0.01,
        "status": "SUCCESS", "experimental_unit": "dataset",
    }])
    for operation in (aggregate_h1_context_effects, run_h1_dataset_level_inference):
        with pytest.raises(ConfirmatoryInferenceError, match="dataset_id"):
            operation(frame)
