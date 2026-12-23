"""Tests for Critical Finding #1 remediation: ElasticNet selector & effective_k E1/E2 parity."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radiomics_resampling.analysis import audit_effective_k_asymmetry
from radiomics_resampling.configuration import (
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.loaders import DatasetLoader
from radiomics_resampling.preprocessing import (
    FeatureSelector,
    PreprocessingValidationError,
    RadiomicsPreprocessor,
)
from radiomics_resampling.scientific_contract import (
    H1_ELASTICNET_L1_RATIO,
    H1_INCLUDED_SELECTORS,
    contract_approval_issues,
    load_scientific_contract,
)
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_collinear_radiomics(
    rng: np.random.Generator,
    *,
    n_pos: int,
    n_neg: int,
    n_blocks: int = 20,
    block_size: int = 10,
    signal_shift: float = 1.1,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n_tot = n_pos + n_neg
    y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    rng.shuffle(y)
    latent = rng.normal(0.0, 1.0, size=(n_tot, n_blocks))
    cols = {}
    col_idx = 0
    for b in range(n_blocks):
        for j in range(block_size):
            vec = latent[:, b] + rng.normal(0.0, 0.35, size=n_tot)
            if signal_shift != 0.0 and b < 2:
                vec = vec + y * signal_shift
            cols[f"rad_{col_idx:03d}"] = vec
            col_idx += 1
    X = pd.DataFrame(cols)
    ids = np.array([f"S_{i:04d}" for i in range(n_tot)], dtype=str)
    return X, y, ids


@pytest.mark.parametrize("sampler", ["RUS", "SMOTE", "ROS"])
def test_elasticnet_preserves_exact_effective_k_parity_across_e1_and_e2(sampler: str):
    rng = np.random.default_rng(42)
    X, y, ids = _make_collinear_radiomics(rng, n_pos=12, n_neg=36, n_blocks=15, block_size=10)
    outer = list(DatasetLoader.get_outer_cv_splits(X, y, n_splits=5, n_repeats=1, random_state=42))
    _, _, tr_idx, _ = outer[0]
    inner = build_inner_splits(y[tr_idx], None, n_splits=3, random_state=42, dataset_id="C1", repeat=0, outer_fold=0)

    k_req = 32
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings(
            "ignore",
            message=r".*disp.*iprint.*L-BFGS-B.*",
            category=DeprecationWarning,
        )
        est_e1 = RouteAwareNestedEstimator(
            route="E1",
            selector="ELASTICNET",
            k=k_req,
            sampler=sampler,
            classifier="LR",
            random_state=42,
            param_grid={"C": [0.1, 1.0]},
            allow_explicit_ros=(sampler == "ROS"),
            dataset_id="C1",
            elasticnet_l1_ratio=0.5,
        ).fit(X.iloc[tr_idx], y[tr_idx], None, inner, ids[tr_idx])
        est_e2 = RouteAwareNestedEstimator(
            route="E2",
            selector="ELASTICNET",
            k=k_req,
            sampler=sampler,
            classifier="LR",
            random_state=42,
            param_grid={"C": [0.1, 1.0]},
            allow_explicit_ros=(sampler == "ROS"),
            dataset_id="C1",
            elasticnet_l1_ratio=0.5,
        ).fit(X.iloc[tr_idx], y[tr_idx], None, inner, ids[tr_idx])

    assert not caught
    assert est_e1.sampler_metrics_["effective_k_"] == k_req
    assert est_e2.sampler_metrics_["effective_k_"] == k_req
    assert est_e1.sampler_metrics_["l1_ratio_used_"] == pytest.approx(0.5)
    assert est_e2.sampler_metrics_["l1_ratio_used_"] == pytest.approx(0.5)
    assert est_e1.sampler_metrics_["penalized_converged_"] is True
    assert est_e2.sampler_metrics_["penalized_converged_"] is True
    assert est_e1.sampler_metrics_["penalized_max_kkt_residual_"] <= 1e-6
    assert est_e2.sampler_metrics_["penalized_max_kkt_residual_"] <= 1e-6

    # Verify every inner fold also maintained exact effective_k == k_req
    for row_e1, row_e2 in zip(est_e1.audit_, est_e2.audit_):
        assert row_e1["sampler_metrics"]["effective_k_"] == k_req
        assert row_e2["sampler_metrics"]["effective_k_"] == k_req
        assert row_e1["sampler_metrics"]["penalized_converged_"] is True
        assert row_e2["sampler_metrics"]["penalized_converged_"] is True


def test_elasticnet_no_zero_padding_and_kkt_convergence():
    rng = np.random.default_rng(7)
    X, y, _ = _make_collinear_radiomics(rng, n_pos=6, n_neg=6, n_blocks=30, block_size=10, signal_shift=2.5)
    X_prep = RadiomicsPreprocessor().fit_transform(X, y)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings(
            "ignore",
            message=r".*disp.*iprint.*L-BFGS-B.*",
            category=DeprecationWarning,
        )
        sel = FeatureSelector("ELASTICNET", k=32, random_state=42, l1_ratio=0.5).fit(X_prep, y)

    assert not caught
    selected = sel.get_selected_indices()
    assert len(selected) == 32
    assert sel.effective_k_ == 32
    assert sel.penalized_converged_ is True
    assert sel.penalized_max_kkt_residual_ is not None and sel.penalized_max_kkt_residual_ <= 1e-6
    coefs = np.abs(sel.selector_.coef_.ravel())
    assert all(coefs[j] > 1e-12 for j in selected)


def test_elasticnet_permutation_invariant_under_collinearity_and_ros_duplicates():
    rng = np.random.default_rng(99)
    X, y, _ = _make_collinear_radiomics(rng, n_pos=10, n_neg=38, n_blocks=20, block_size=10, signal_shift=1.2)
    X_prep = RadiomicsPreprocessor().fit_transform(X, y)
    # Also simulate ROS-like exact duplicated minority rows
    idx_dup = np.concatenate([np.arange(len(y)), np.flatnonzero(y == 1), np.flatnonzero(y == 1)])
    X_dup = X_prep[idx_dup]
    y_dup = y[idx_dup]

    for X_mat, y_vec in ((X_prep, y), (X_dup, y_dup)):
        base_sel = FeatureSelector("ELASTICNET", k=16, random_state=42, l1_ratio=0.5).fit(X_mat, y_vec)
        base_idx = base_sel.get_selected_indices()
        assert len(base_idx) == 16
        assert base_sel.penalized_converged_ is True
        for p_seed in (11, 22, 33):
            perm = np.random.default_rng(p_seed).permutation(X_mat.shape[1])
            sel_perm = FeatureSelector("ELASTICNET", k=16, random_state=42, l1_ratio=0.5).fit(
                X_mat[:, perm], y_vec
            )
            assert sorted(perm[sel_perm.get_selected_indices()].tolist()) == base_idx


def test_elasticnet_edge_cases_and_invalid_l1_ratio():
    rng = np.random.default_rng(123)
    # 1. Constant columns exceeding remaining non-constant features (< k)
    X_const = np.hstack([np.ones((24, 30)), rng.normal(size=(24, 10))])
    y_bin = np.array([1] * 8 + [0] * 16, dtype=int)
    X_const[y_bin == 1, 30:33] += 1.5
    sel_const = FeatureSelector("ELASTICNET", k=20, random_state=42, l1_ratio=0.5).fit(X_const, y_bin)
    assert sel_const.effective_k_ == 10
    assert all(idx >= 30 for idx in sel_const.get_selected_indices())

    # 2. All constant -> PreprocessingValidationError
    with pytest.raises(PreprocessingValidationError):
        FeatureSelector("ELASTICNET", k=5).fit(np.ones((20, 10)), np.array([0] * 15 + [1] * 5))

    # 3. Extreme separation (shift=4.5) and pure noise (shift=0.0) and k=1
    for shift, k_val in ((4.5, 32), (0.0, 32), (1.0, 1)):
        X_e, y_e, _ = _make_collinear_radiomics(
            rng, n_pos=6, n_neg=6, n_blocks=20, block_size=10, signal_shift=shift
        )
        Xp = RadiomicsPreprocessor().fit_transform(X_e, y_e)
        sel_e = FeatureSelector("ELASTICNET", k=k_val, random_state=42, l1_ratio=0.5).fit(Xp, y_e)
        assert sel_e.effective_k_ == k_val
        assert sel_e.penalized_converged_ is True

    # 4. Invalid l1_ratio values
    for bad in (0.0, 1.0, -0.5, 1.5, True, float("nan")):
        with pytest.raises(ValueError, match="l1_ratio"):
            FeatureSelector("ELASTICNET", k=8, l1_ratio=bad)  # type: ignore[arg-type]
        if bad != 1.0:
            with pytest.raises(ValueError, match="elasticnet_l1_ratio"):
                RouteAwareNestedEstimator(
                    "E1", "ELASTICNET", 8, "SMOTE", "LR", 42, {"C": [1.0]},
                    elasticnet_l1_ratio=bad,  # type: ignore[arg-type]
                )
        else:
            with pytest.raises(ValueError, match="elasticnet_l1_ratio"):
                RouteAwareNestedEstimator(
                    "E1", "ELASTICNET", 8, "SMOTE", "LR", 42, {"C": [1.0]},
                    elasticnet_l1_ratio=1.0,
                )


def test_audit_effective_k_asymmetry_passes_elasticnet_and_flags_lasso():
    traces_enet = pd.DataFrame(
        [
            {
                "selector": "ELASTICNET",
                "sampler": "RUS",
                "k": 32,
                "effective_k_e1": 32,
                "effective_k_e2": 32,
                "penalized_converged_e1": True,
                "penalized_converged_e2": True,
                "bundle_status": "SUCCESS",
            },
            {
                "selector": "ELASTICNET",
                "sampler": "SMOTE",
                "k": 32,
                "effective_k_e1": 32,
                "effective_k_e2": 32,
                "penalized_converged_e1": True,
                "penalized_converged_e2": True,
                "bundle_status": "SUCCESS",
            },
        ]
    )
    res_pass = audit_effective_k_asymmetry(traces_enet, max_allowed_abs_mean_delta=0.0)
    assert res_pass["parity_pass"] is True
    assert res_pass["asymmetry_violation_detected"] is False
    assert res_pass["max_abs_mean_delta_effective_k"] == 0.0
    assert res_pass["overall_truncation_rate_e1"] == 0.0
    assert res_pass["overall_truncation_rate_e2"] == 0.0

    traces_lasso = pd.DataFrame(
        [
            {
                "selector": "LASSO",
                "sampler": "RUS",
                "k": 32,
                "effective_k_e1": 28,
                "effective_k_e2": 10,
                "penalized_converged_e1": True,
                "penalized_converged_e2": True,
                "bundle_status": "SUCCESS",
            }
        ]
    )
    res_fail = audit_effective_k_asymmetry(traces_lasso, max_allowed_abs_mean_delta=0.0)
    assert res_fail["parity_pass"] is False
    assert res_fail["asymmetry_violation_detected"] is True
    assert res_fail["max_abs_mean_delta_effective_k"] == pytest.approx(18.0)


def test_contract_and_config_bind_elasticnet_and_sha256():
    contract_path = REPO_ROOT / "configs" / "scientific_contract.yaml"
    config_path = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"

    contract = load_scientific_contract(contract_path)
    assert contract["contract_version"] == "6.0"
    assert contract_approval_issues(contract) == []
    ctx = contract["hypothesis_hierarchy"]["contextual_multidimensional_proposal"]
    assert tuple(ctx["included_selectors"]) == H1_INCLUDED_SELECTORS
    assert ctx["embedded_selector_l1_ratio"] == pytest.approx(H1_ELASTICNET_L1_RATIO)

    config = load_experiment_config(str(config_path))
    assert config["protocol_version"] == "6.0"
    assert tuple(config["search_space"]["selectors"]) == H1_INCLUDED_SELECTORS
    assert config["search_space"]["elasticnet_l1_ratio"] == pytest.approx(H1_ELASTICNET_L1_RATIO)
    actual_sha = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    assert config["scientific_contract"]["sha256"] == actual_sha

    issues = confirmatory_configuration_issues(config, str(REPO_ROOT))
    assert issues == []


def test_elasticnet_converged_flag_honors_kkt_certificate_under_ros_duplicates():
    """Ensure KKT-optimal solutions near float64 ftol floor still report penalized_converged_=True."""
    rng = np.random.default_rng(1000)
    X, y, _ = _make_collinear_radiomics(
        rng, n_pos=7, n_neg=19, n_blocks=30, block_size=10, signal_shift=1.1
    )
    X_prep = RadiomicsPreprocessor().fit_transform(X, y)
    # Oversample minority class via ROS to exact balance with duplicate rows
    ros_pos = np.random.default_rng(732571668).choice(np.flatnonzero(y == 1), size=12, replace=True)
    idx_ros = np.concatenate([np.arange(len(y)), ros_pos])
    X_ros = X_prep[idx_ros]
    y_ros = y[idx_ros]

    for k_val in (1, 8, 32):
        sel = FeatureSelector("ELASTICNET", k=k_val, random_state=42, l1_ratio=0.5).fit(X_ros, y_ros)
        assert sel.effective_k_ == k_val
        assert sel.penalized_max_kkt_residual_ is not None
        assert sel.penalized_max_kkt_residual_ <= 1e-7
        assert sel.penalized_converged_ is True
