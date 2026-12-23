"""Tests for MAYOR-M1 remediation: fixed-bin quantile discrete MI with Kish Miller-Madow ranking."""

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
    RadiomicsPreprocessor,
)
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.scientific_contract import (
    H1_MI_MILLER_MADOW,
    H1_MI_N_BINS,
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
    n_blocks: int = 12,
    block_size: int = 8,
    signal_shift: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n_tot = n_pos + n_neg
    y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    rng.shuffle(y)
    latent = rng.normal(0.0, 1.0, size=(n_tot, n_blocks))
    cols = {}
    col_idx = 0
    for b in range(n_blocks):
        for _ in range(block_size):
            vec = latent[:, b] + rng.normal(0.0, 0.35, size=n_tot)
            if signal_shift != 0.0 and b < 2:
                vec = vec + y * signal_shift
            cols[f"rad_{col_idx:03d}"] = vec
            col_idx += 1
    X = pd.DataFrame(cols)
    ids = np.array([f"S_{i:04d}" for i in range(n_tot)], dtype=str)
    return X, y, ids


@pytest.mark.parametrize("sampler", ["RUS", "ROS", "SMOTE", "ADASYN"])
def test_mi_fixed_bins_parity_across_all_routes_and_inner_outer_folds(sampler: str):
    rng = np.random.default_rng(101)
    X, y, ids = _make_collinear_radiomics(rng, n_pos=16, n_neg=64, n_blocks=10, block_size=8)
    outer = list(DatasetLoader.get_outer_cv_splits(X, y, n_splits=5, n_repeats=1, random_state=42))
    _, _, tr_idx, _ = outer[0]
    inner = build_inner_splits(
        y[tr_idx], None, n_splits=3, random_state=42, dataset_id="M1", repeat=0, outer_fold=0
    )

    k_req = 16
    ests = {}
    for route in ("R0_NONE", "R0_CW", "E1", "E2"):
        route_sampler = "NONE" if route.startswith("R0_") else sampler
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = RouteAwareNestedEstimator(
                route=route,
                selector="MI",
                k=k_req,
                sampler=route_sampler,
                classifier="LR",
                random_state=42,
                param_grid={"C": [0.1, 1.0]},
                allow_explicit_ros=(sampler == "ROS"),
                dataset_id="M1",
            ).fit(X.iloc[tr_idx], y[tr_idx], None, inner, ids[tr_idx])
        assert all(w.category is not UserWarning and w.category is not RuntimeWarning for w in caught)
        ests[route] = est

        assert est.sampler_metrics_["mi_strategy_used_"] == "quantile_discrete"
        assert est.sampler_metrics_["mi_n_bins_used_"] == 5
        assert est.sampler_metrics_["mi_miller_madow_used_"] is True
        assert est.sampler_metrics_["effective_k_"] == k_req
        assert est.sampler_metrics_["mi_n_eff_"] is not None
        if route == "E2" and sampler == "ROS":
            assert est.sampler_metrics_["mi_n_eff_"] < float(
                est.sampler_metrics_["selector_fit_n_rows"]
            )
        for row in est.audit_:
            sm = row["sampler_metrics"]
            assert sm["mi_n_bins_used_"] == 5
            assert sm["mi_miller_madow_used_"] is True
            assert sm["effective_k_"] == k_req


def test_mi_effective_k_parity_no_truncation_collapse_compact_p40():
    rng = np.random.default_rng(202)
    X, y, _ = _make_collinear_radiomics(
        rng, n_pos=6, n_neg=34, n_blocks=8, block_size=5, signal_shift=0.9
    )
    X_prep = RadiomicsPreprocessor().fit_transform(X, y)

    trace_rows = []
    for sampler in ("RUS", "ROS", "SMOTE"):
        sel_e1 = FeatureSelector("MI", k=32, random_state=42).fit(X_prep, y)
        Xr, yr, _ = ResamplingEngine(
            sampler, allow_explicit_ros=True, random_state=42
        ).fit_resample(X_prep, y)
        sel_e2 = FeatureSelector("MI", k=32, random_state=42).fit(Xr, yr)

        assert sel_e1.mi_n_bins_used_ == 5
        assert sel_e2.mi_n_bins_used_ == 5
        assert sel_e1.effective_k_ == 32
        assert sel_e2.effective_k_ == 32
        trace_rows.append(
            {
                "selector": "MI",
                "sampler": sampler,
                "k": 32,
                "effective_k_e1": sel_e1.effective_k_,
                "effective_k_e2": sel_e2.effective_k_,
                "bundle_status": "SUCCESS",
            }
        )

    audit = audit_effective_k_asymmetry(pd.DataFrame(trace_rows), max_allowed_abs_mean_delta=0.0)
    assert audit["parity_pass"] is True
    assert audit["max_abs_mean_delta_effective_k"] == 0.0


def test_mi_permutation_invariant_mixed_cardinality_and_kish_n_eff():
    rng = np.random.default_rng(303)
    n = 90
    y = np.array([0] * 72 + [1] * 18, dtype=int)
    rng.shuffle(y)

    # 30 continuous noise + 30 binary noise + 2 moderate binary signals
    X_cont = rng.normal(size=(n, 30))
    X_bin_noise = (rng.random((n, 30)) < 0.35).astype(float)
    X_bin_sig = np.column_stack(
        [
            (rng.random(n) < np.where(y == 1, 0.78, 0.25)).astype(float),
            (rng.random(n) < np.where(y == 1, 0.75, 0.28)).astype(float),
        ]
    )
    X = np.hstack([X_cont, X_bin_noise, X_bin_sig])
    X_prep = RadiomicsPreprocessor().fit_transform(X, y)

    # Without duplicates: mi_n_eff_ == n
    sel_orig = FeatureSelector("MI", k=6, random_state=42).fit(X_prep, y)
    assert sel_orig.mi_n_bins_used_ == 5
    assert sel_orig.mi_miller_madow_used_ is True
    assert sel_orig.mi_n_eff_ == pytest.approx(float(n), rel=1e-9)

    # With ROS duplicates: mi_n_eff_ < n_resampled and permutation invariant
    X_ros, y_ros, _ = ResamplingEngine("ROS", allow_explicit_ros=True, random_state=42).fit_resample(
        X_prep, y
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sel_ros = FeatureSelector("MI", k=6, random_state=42).fit(X_ros, y_ros)
    assert caught == []
    assert sel_ros.mi_n_bins_used_ == 5
    assert sel_ros.mi_n_eff_ is not None
    assert sel_ros.mi_n_eff_ < float(len(X_ros))
    assert 60 in sel_ros.get_selected_indices() or 61 in sel_ros.get_selected_indices()

    for seed in (11, 22, 33):
        perm = np.random.default_rng(seed).permutation(X_ros.shape[1])
        sel_p = FeatureSelector("MI", k=6, random_state=42).fit(X_ros[:, perm], y_ros)
        assert sorted(perm[sel_p.get_selected_indices()].tolist()) == sel_ros.get_selected_indices()

    # Mixed-cardinality ranking: untruncated Kish MM gives discrete binary signals higher rank than unadjusted
    sel_mm = FeatureSelector("MI", k=4, random_state=42, mi_miller_madow=True).fit(X_prep, y)
    sel_nomm = FeatureSelector("MI", k=4, random_state=42, mi_miller_madow=False).fit(X_prep, y)
    assert len(set(sel_mm.get_selected_indices()) & {60, 61}) >= len(
        set(sel_nomm.get_selected_indices()) & {60, 61}
    )


def test_mi_invalid_params_rejected():
    for bad_bins in (0, 1, -2, True, 3.5):
        with pytest.raises(ValueError, match="mi_n_bins"):
            FeatureSelector("MI", k=4, mi_n_bins=bad_bins)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mi_n_bins"):
            RouteAwareNestedEstimator(
                "E1", "MI", 4, "SMOTE", "LR", 42, {"C": [1.0]}, mi_n_bins=bad_bins  # type: ignore[arg-type]
            )

    for bad_mm in (1, "true", None):
        with pytest.raises(ValueError, match="mi_miller_madow"):
            FeatureSelector("MI", k=4, mi_miller_madow=bad_mm)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mi_miller_madow"):
            RouteAwareNestedEstimator(
                "E1", "MI", 4, "SMOTE", "LR", 42, {"C": [1.0]}, mi_miller_madow=bad_mm  # type: ignore[arg-type]
            )


def test_contract_and_config_bind_mi_fixed_bins_and_sha256():
    contract_path = REPO_ROOT / "configs" / "scientific_contract.yaml"
    config_path = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"

    contract = load_scientific_contract(contract_path)
    assert contract["contract_version"] == "6.0"
    assert contract_approval_issues(contract) == []
    ctx = contract["hypothesis_hierarchy"]["contextual_multidimensional_proposal"]
    assert ctx["mi_selector_n_bins"] == H1_MI_N_BINS == 5
    assert ctx["mi_selector_miller_madow"] is H1_MI_MILLER_MADOW is True

    config = load_experiment_config(str(config_path))
    assert config["protocol_version"] == "6.0"
    assert config["search_space"]["mi_n_bins"] == 5
    assert config["search_space"]["mi_miller_madow"] is True
    actual_sha = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    assert config["scientific_contract"]["sha256"] == actual_sha
    assert confirmatory_configuration_issues(config, str(REPO_ROOT)) == []
