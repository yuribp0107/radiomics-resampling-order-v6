"""Pre-freeze synthetic Monte Carlo and grouped-radiomics decision workbench."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    MixedModelFitError,
    evaluate_completion_bias,
    fit_prespecified_mixed_model,
    run_h1_dataset_level_inference,
)
from radiomics_resampling.analysis.confirmatory import H1_SAMPLERS
from radiomics_resampling.configuration import (
    get_model_grid,
    load_experiment_config,
    synthetic_smoke_key,
)
from radiomics_resampling.evaluation import ConcatenatedOOFAggregator
from radiomics_resampling.loaders import DatasetLoader
from radiomics_resampling.preprocessing import FeatureSelector, PreprocessingValidationError, RadiomicsPreprocessor
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.scientific_contract import load_scientific_contract
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from radiomics_resampling.utils import GeometricResamplingError


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bh_reject_any(raw_pvalues: Sequence[float], alpha: float) -> bool:
    p = np.asarray(raw_pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ordered = p[order]
    scaled = ordered * m / np.arange(1, m + 1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return bool(np.any(adjusted <= alpha))


def _default_sampler_covariance(sd: float = 0.06) -> np.ndarray:
    corr = np.array(
        [
            [1.00, 0.75, 0.60, 0.40],
            [0.75, 1.00, 0.60, 0.40],
            [0.60, 0.60, 1.00, 0.40],
            [0.40, 0.40, 0.40, 1.00],
        ],
        dtype=float,
    )
    return (sd**2) * corr


def _effects_df_from_matrix(
    matrix: np.ndarray, *, cohort_families: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds_idx in range(matrix.shape[0]):
        fam = cohort_families[ds_idx] if cohort_families is not None else f"F{ds_idx:02d}"
        for s_idx, sampler in enumerate(H1_SAMPLERS):
            row: Dict[str, Any] = {
                "dataset_id": f"SIM_DS_{ds_idx:02d}",
                "sampler": sampler,
                "Delta_AUPRC": float(np.clip(matrix[ds_idx, s_idx], -0.99, 0.99)),
                "status": "SUCCESS",
                "experimental_unit": "dataset",
            }
            if cohort_families is not None:
                row["cohort_family"] = fam
            rows.append(row)
    return pd.DataFrame(rows)


def run_multiplicity_simulation(
    *,
    n_mc: int,
    bootstrap_draws: int,
    alpha: float,
    seed: int,
) -> Dict[str, Any]:
    """Compare Holm vs BH vs unadjusted and cohort-family clustering on N=40 panels."""
    rng = np.random.default_rng(seed)
    cov = _default_sampler_covariance()
    n_datasets = 40

    scenarios = {
        "global_null": np.array([0.0, 0.0, 0.0, 0.0]),
        "global_homogeneous_alt": np.array([0.025, 0.025, 0.025, 0.025]),
        "sampler_heterogeneous_alt": np.array([0.030, 0.025, 0.005, -0.020]),
    }

    results: Dict[str, Any] = {}
    hyp_names = (
        "GLOBAL_ORDER_EFFECT",
        "OVERSAMPLING_MINUS_RUS",
        "SYNTHETIC_MINUS_ROS",
        "SMOTE_MINUS_ADASYN",
    )

    for scen_name, mu in scenarios.items():
        holm_family_reject = 0
        bh_family_reject = 0
        unadj_family_reject = 0
        max_t_reject = 0
        single_primary_t_reject = 0
        single_primary_boot_ci_reject = 0
        per_hyp_holm = {name: 0 for name in hyp_names}
        per_hyp_raw = {name: 0 for name in hyp_names}

        for rep in range(n_mc):
            mat = rng.multivariate_normal(mean=mu, cov=cov, size=n_datasets)
            df = _effects_df_from_matrix(mat)
            h1 = run_h1_dataset_level_inference(
                df,
                alpha=alpha,
                design_size=n_datasets,
                bootstrap_draws=bootstrap_draws,
                seed=seed + 10_000 * (list(scenarios).index(scen_name) + 1) + rep,
                cluster_by_cohort_family=False,
                multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
            )
            h1_sp = run_h1_dataset_level_inference(
                df,
                alpha=alpha,
                design_size=n_datasets,
                bootstrap_draws=bootstrap_draws,
                seed=seed + 50_000 * (list(scenarios).index(scen_name) + 1) + rep,
                cluster_by_cohort_family=False,
                multiplicity_policy="NONE_SINGLE_PRIMARY",
            )
            if h1_sp["global"]["reject"]:
                single_primary_t_reject += 1
            b_lo, b_hi = h1_sp["global"]["bootstrap_ci"]
            if float(b_lo) > 0.0 or float(b_hi) < 0.0:
                single_primary_boot_ci_reject += 1
            raw_ps = [
                h1["global"]["raw_p"],
                *[h1["contrasts"][c]["raw_p"] for c in hyp_names[1:]],
            ]
            holm_rejects = [
                h1["global"]["reject"],
                *[h1["contrasts"][c]["reject"] for c in hyp_names[1:]],
            ]
            if any(holm_rejects):
                holm_family_reject += 1
            if _bh_reject_any(raw_ps, alpha):
                bh_family_reject += 1
            if any(p <= alpha for p in raw_ps):
                unadj_family_reject += 1
            if float(h1["max_t_complementary"]["omnibus_p"]) <= alpha:
                max_t_reject += 1
            for idx, name in enumerate(hyp_names):
                if holm_rejects[idx]:
                    per_hyp_holm[name] += 1
                if raw_ps[idx] <= alpha:
                    per_hyp_raw[name] += 1

        results[scen_name] = {
            "n_mc": n_mc,
            "bootstrap_draws": bootstrap_draws,
            "alpha": alpha,
            "true_mean_by_sampler": dict(zip(H1_SAMPLERS, mu.tolist())),
            "holm_family_rejection_rate": holm_family_reject / n_mc,
            "bh_family_rejection_rate": bh_family_reject / n_mc,
            "unadjusted_family_rejection_rate": unadj_family_reject / n_mc,
            "max_t_omnibus_rejection_rate": max_t_reject / n_mc,
            "single_primary_global_t_rejection_rate": single_primary_t_reject / n_mc,
            "single_primary_bootstrap_ci_rejection_rate": single_primary_boot_ci_reject / n_mc,
            "per_hypothesis_holm_rate": {k: v / n_mc for k, v in per_hyp_holm.items()},
            "per_hypothesis_raw_rate": {k: v / n_mc for k, v in per_hyp_raw.items()},
        }

    # Clustered cohort_family null (20 families x 2 datasets/family, intra-family rho=0.6)
    families = [f"FAM_{i // 2:02d}" for i in range(n_datasets)]
    rho = 0.6
    fam_cov = rho * cov
    ind_cov = (1.0 - rho) * cov
    naive_holm_reject = 0
    clustered_holm_reject = 0
    naive_global_reject = 0
    clustered_global_reject = 0
    for rep in range(n_mc):
        fam_effects = rng.multivariate_normal(mean=np.zeros(4), cov=fam_cov, size=20)
        ds_noise = rng.multivariate_normal(mean=np.zeros(4), cov=ind_cov, size=n_datasets)
        mat = np.repeat(fam_effects, 2, axis=0) + ds_noise
        df_naive = _effects_df_from_matrix(mat, cohort_families=None)
        df_clust = _effects_df_from_matrix(mat, cohort_families=families)
        h1_naive = run_h1_dataset_level_inference(
            df_naive,
            alpha=alpha,
            design_size=n_datasets,
            bootstrap_draws=bootstrap_draws,
            seed=seed + 90_000 + rep,
            cluster_by_cohort_family=False,
            multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
        )
        h1_clust = run_h1_dataset_level_inference(
            df_clust,
            alpha=alpha,
            design_size=n_datasets,
            bootstrap_draws=bootstrap_draws,
            seed=seed + 90_000 + rep,
            cluster_by_cohort_family=True,
            multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
        )
        if h1_naive["global"]["reject"] or h1_naive["sampler_heterogeneity_confirmed"]:
            naive_holm_reject += 1
        if h1_naive["global"]["reject"]:
            naive_global_reject += 1
        if h1_clust["global"]["reject"] or h1_clust["sampler_heterogeneity_confirmed"]:
            clustered_holm_reject += 1
        if h1_clust["global"]["reject"]:
            clustered_global_reject += 1

    results["clustered_cohort_family_null"] = {
        "n_mc": n_mc,
        "n_datasets": n_datasets,
        "n_families": 20,
        "intra_family_rho": rho,
        "naive_ignoring_family_fwer": naive_holm_reject / n_mc,
        "clustered_by_family_fwer": clustered_holm_reject / n_mc,
        "naive_global_type1_error": naive_global_reject / n_mc,
        "clustered_global_type1_error": clustered_global_reject / n_mc,
    }

    # Completion bias policy check (MCAR 10% vs MNAR 15% adverse tail)
    true_mu = 0.015
    mcar_means: List[float] = []
    mnar_means: List[float] = []
    full_means: List[float] = []
    for _ in range(max(n_mc, 200)):
        full = rng.normal(true_mu, 0.04, size=n_datasets)
        full_means.append(float(np.mean(full)))
        keep_mask = rng.random(n_datasets) >= 0.10
        if not keep_mask.any():
            keep_mask[0] = True
        mcar_means.append(float(np.mean(full[keep_mask])))
        order = np.argsort(full)
        drop_n = int(round(0.15 * n_datasets))
        mnar_means.append(float(np.mean(full[order[drop_n:]])))

    emp_se = float(np.std(full_means, ddof=1))
    mcar_eval = evaluate_completion_bias(
        float(np.mean(mcar_means)), true_mu, emp_se, scenario="regular"
    )
    mnar_eval = evaluate_completion_bias(
        float(np.mean(mnar_means)), true_mu, emp_se, scenario="adverse"
    )
    results["completion_bias_policy_check"] = {
        "mcar_10pct": mcar_eval,
        "mnar_15pct_lower_tail": mnar_eval,
    }
    return results


def _build_mixed_model_panel(
    rng: np.random.Generator,
    *,
    tau_family: float,
    tau_dataset: float,
) -> pd.DataFrame:
    samplers = ("SMOTE", "ADASYN", "ROS", "RUS")
    selectors = ("ANOVA", "MI", "ELASTICNET")
    k_vals = (2, 4, 8, 16)
    classifiers = ("LR", "RF", "SVM")
    sampler_eff = {"SMOTE": 0.015, "ADASYN": 0.010, "ROS": 0.002, "RUS": -0.012}

    all_contexts = [
        (s, sel, k, clf)
        for s in samplers
        for sel in selectors
        for k in k_vals
        for clf in classifiers
    ]

    # 15 families across 40 datasets -> repeated datasets inside families + repeated contexts per dataset
    family_ids = [f"FAM_{i % 15:02d}" for i in range(40)]
    fam_intercepts = {f"FAM_{j:02d}": float(rng.normal(0.0, tau_family)) for j in range(15)}

    rows: List[Dict[str, Any]] = []
    # Sample 24 distinct contexts independently from the 144-cell grid per dataset
    for ds_idx in range(40):
        fam = family_ids[ds_idx]
        ds_eff = fam_intercepts[fam] + float(rng.normal(0.0, tau_dataset))
        p_over_n = float(rng.uniform(0.6, 12.0))
        imbalance = float(rng.uniform(1.2, 6.5))
        chosen = rng.choice(len(all_contexts), size=24, replace=False)
        for ctx_idx in chosen:
            sampler, selector, k_val, clf = all_contexts[int(ctx_idx)]
            mu = (
                0.010
                + sampler_eff[sampler]
                + (0.004 if selector == "ELASTICNET" else 0.0)
                + (0.0002 * k_val)
                + (0.005 if clf == "RF" else 0.0)
                + 0.001 * p_over_n
                - 0.0015 * imbalance
            )
            delta = float(np.clip(mu + ds_eff + rng.normal(0.0, 0.015), -0.95, 0.95))
            rows.append(
                {
                    "dataset_id": f"DS_{ds_idx:02d}",
                    "cohort_family": fam,
                    "sampler": sampler,
                    "selector": selector,
                    "k": k_val,
                    "classifier": clf,
                    "p_over_n": p_over_n,
                    "imbalance": imbalance,
                    "Delta_AUPRC": delta,
                    "status": "SUCCESS",
                    "phase": "confirmatory",
                    "experimental_unit": "dataset",
                }
            )
    return pd.DataFrame(rows)


def run_mixed_model_simulation(
    *,
    config: Mapping[str, Any],
    n_panels: int,
    seed: int,
) -> Dict[str, Any]:
    """Benchmark fit_prespecified_mixed_model convergence and singularity regimes."""
    rng = np.random.default_rng(seed)
    base_formula = str(
        config.get("inference", {})
        .get("mixed_model", {})
        .get(
            "formula",
            "Delta_AUPRC ~ sampler + selector + C(k) + classifier + p_over_n + imbalance",
        )
    )
    regimes = [
        {"name": "zero_random_var_boundary", "tau_family": 0.0, "tau_dataset": 0.0},
        {"name": "moderate_random_var", "tau_family": 0.008, "tau_dataset": 0.005},
        {"name": "strong_random_var", "tau_family": 0.020, "tau_dataset": 0.015},
    ]
    thresholds = (1e-6, 1e-5)
    policies = ("VARIANCE_COMPONENT", "NONE")

    summary: Dict[str, Any] = {"formula": base_formula, "n_panels": n_panels, "regimes": {}}
    for regime in regimes:
        r_name = regime["name"]
        panels = [
            _build_mixed_model_panel(
                rng, tau_family=regime["tau_family"], tau_dataset=regime["tau_dataset"]
            )
            for _ in range(n_panels)
        ]
        regime_out: Dict[str, Any] = {}
        for ds_policy in policies:
            for vt in thresholds:
                key = f"{ds_policy}_vt_{vt:.0e}"
                converged = 0
                blocked = 0
                durations: List[float] = []
                error_counts: Dict[str, int] = {}
                spec = {
                    "scientific_approval": "APPROVED",
                    "convergence_failure_policy": "FAIL_ANALYSIS",
                    "singularity_policy": "FAIL_ANALYSIS",
                    "warning_policy": "FAIL_ANALYSIS",
                    "estimation_method": "REML_LBFGS",
                    "variance_threshold": vt,
                    "formula": base_formula,
                    "group_column": "cohort_family",
                    "dataset_id_column": "dataset_id",
                    "dataset_random_effect_policy": ds_policy,
                    "dataset_variance_component_justification": "Repeated contexts per dataset in pre-freeze sim.",
                }
                for panel in panels:
                    t0 = time.perf_counter()
                    try:
                        res = fit_prespecified_mixed_model(panel, spec)
                        if res.get("converged"):
                            converged += 1
                    except MixedModelFitError as exc:
                        blocked += 1
                        msg = str(exc)
                        error_counts[msg] = error_counts.get(msg, 0) + 1
                    durations.append((time.perf_counter() - t0) * 1000.0)
                regime_out[key] = {
                    "converged": converged,
                    "blocked_singular_or_nonconv": blocked,
                    "convergence_rate": converged / n_panels,
                    "median_ms": float(np.median(durations)),
                    "error_breakdown": error_counts,
                }
        summary["regimes"][r_name] = regime_out
    return summary


def _make_synthetic_cohort(
    rng: np.random.Generator, *, n_patients: int, rows_per_patient: int, pos_patients: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    n_samples = n_patients * rows_per_patient
    patient_ids = np.repeat([f"SIMP_{i:03d}" for i in range(n_patients)], rows_per_patient)
    y = np.repeat(
        np.array([1] * pos_patients + [0] * (n_patients - pos_patients), dtype=int),
        rows_per_patient,
    )
    cols: Dict[str, np.ndarray] = {}
    for idx in range(110):
        vec = rng.normal(0.0, 1.0, size=n_samples)
        if idx < 5:
            vec = vec + y * (1.2 - 0.15 * idx)
        # 3% missing values (never leaving a training column 100% NaN)
        nan_mask = rng.random(n_samples) < 0.03
        if nan_mask.all():
            nan_mask[0] = False
        vec[nan_mask] = np.nan
        cols[f"feat_{idx:03d}"] = vec
    for idx in range(5):
        cols[f"const_{idx}"] = np.full(n_samples, float(idx + 1.0))
    for idx in range(5):
        cols[f"nzv_{idx}"] = 1.0 + rng.normal(0.0, 1e-10, size=n_samples)
    X = pd.DataFrame(cols)
    sample_ids, _ = DatasetLoader.make_audit_surrogates(
        "pre_freeze_sim", "0" * 64, n_samples, patient_ids, synthetic_smoke_key()
    )
    return X, y, patient_ids, sample_ids


def _compact_grid(config: Mapping[str, Any], classifier: str) -> Dict[str, list]:
    raw_grid = config.get("models", {}).get(classifier.upper(), {}).get("grid", {})
    compact: Dict[str, list] = {}
    for idx, (param, values) in enumerate(raw_grid.items()):
        compact[str(param)] = list(values[:2]) if idx == 0 else [values[0]]
    return compact


def run_preprocessing_and_classifier_simulation(
    *,
    config: Mapping[str, Any],
    classifiers: Sequence[str],
    variance_policies: Sequence[str],
    seed: int,
) -> List[Dict[str, Any]]:
    """Test preprocessing policies, v4 calibration-free routes, and XGB/route guards on synthetic cohorts."""
    rng = np.random.default_rng(seed)
    cohorts = [
        ("small_n48_pos16", *_make_synthetic_cohort(rng, n_patients=24, rows_per_patient=2, pos_patients=8)),
        ("medium_n96_pos36", *_make_synthetic_cohort(rng, n_patients=48, rows_per_patient=2, pos_patients=18)),
    ]
    records: List[Dict[str, Any]] = []

    for cohort_name, X, y, groups, sample_ids in cohorts:
        outer_splits = list(
            DatasetLoader.get_outer_cv_splits(
                X, y, groups=groups, n_splits=2, n_repeats=1, random_state=seed
            )
        )
        for policy in variance_policies:
            for clf in classifiers:
                inclusion = str(config.get("models", {}).get(clf, {}).get("inclusion", "UNKNOWN"))
                grid = _compact_grid(config, clf)
                t0 = time.perf_counter()
                route_errors: Dict[str, str] = {}
                succeeded_routes: List[str] = []
                e1_nogueira: List[float] = []
                agg = ConcatenatedOOFAggregator(
                    n_repeats=1, n_samples=len(y), routes=("R0_NONE", "R0_CW", "E1", "E2")
                )
                agg_e1_e2 = ConcatenatedOOFAggregator(
                    n_repeats=1, n_samples=len(y), routes=("E1", "E2")
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    for _, fold, train_idx, test_idx in outer_splits:
                        inner_splits = build_inner_splits(
                            y[train_idx],
                            groups[train_idx],
                            n_splits=2,
                            random_state=seed,
                            dataset_id=cohort_name,
                            repeat=0,
                            outer_fold=int(fold),
                        )
                        for route in ("R0_NONE", "R0_CW", "E1", "E2"):
                            if route in route_errors:
                                continue
                            sampler = "NONE" if route.startswith("R0_") else "RUS"
                            try:
                                est = RouteAwareNestedEstimator(
                                    route=route,
                                    selector="ANOVA",
                                    k=16,
                                    sampler=sampler,
                                    classifier=clf,
                                    random_state=seed,
                                    param_grid=grid,
                                    allow_explicit_ros=True,
                                    constant_feature_policy=policy,
                                    near_zero_variance_policy=policy,
                                    dataset_id=cohort_name,
                                    repeat_idx=0,
                                    outer_fold_idx=int(fold),
                                    track_memory=False,
                                    cache_inner_fold_prep=True,
                                ).fit(
                                    X.iloc[train_idx],
                                    y[train_idx],
                                    groups[train_idx],
                                    inner_splits,
                                    sample_ids[train_idx],
                                )
                                raw = est.predict_scores(X.iloc[test_idx])
                                agg.add_fold_prediction(
                                    route, 0, test_idx, y[test_idx], raw,
                                    sample_ids[test_idx], outer_fold=fold,
                                )
                                if route in {"E1", "E2"}:
                                    agg_e1_e2.add_fold_prediction(
                                        route, 0, test_idx, y[test_idx], raw,
                                        sample_ids[test_idx], outer_fold=fold,
                                    )
                                    if route == "E1" and est.inner_stability_nogueira_ is not None:
                                        e1_nogueira.append(float(est.inner_stability_nogueira_))
                                if fold == 0 and route not in succeeded_routes:
                                    succeeded_routes.append(route)
                            except Exception as exc:
                                route_errors[route] = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - t0
                delta_auprc: Optional[float] = None
                e1_metrics: Optional[Dict[str, float]] = None
                if not route_errors:
                    paired = agg.compute_paired_deltas()
                    delta_auprc = float(paired["Delta_AUPRC"])
                    e1_metrics = paired["route_metrics"]["E1"]
                elif "E1" not in route_errors and "E2" not in route_errors:
                    paired_e = agg_e1_e2.compute_paired_deltas()
                    delta_auprc = float(paired_e["Delta_AUPRC"])
                    e1_metrics = paired_e["route_metrics"]["E1"]

                records.append(
                    {
                        "cohort": cohort_name,
                        "n_samples": int(len(y)),
                        "n_positives": int(np.sum(y == 1)),
                        "variance_policy": policy,
                        "classifier": clf,
                        "config_inclusion_status": inclusion,
                        "calibration_mode": "CALIBRATION_FREE",
                        "all_four_routes_succeeded": len(route_errors) == 0,
                        "blocked_routes": route_errors,
                        "elapsed_seconds": round(elapsed, 4),
                        "warnings_count": len(caught),
                        "Delta_AUPRC": delta_auprc,
                        "E1_auprc_precal": e1_metrics["auprc_precal"] if e1_metrics else None,
                        "E1_rocauc_precal": e1_metrics["rocauc_precal"] if e1_metrics else None,
                        "E1_inner_nogueira": (
                            float(np.mean(e1_nogueira)) if e1_nogueira else None
                        ),
                    }
                )
    return records


def run_lasso_and_adasyn_diagnostics(
    *,
    seed: int,
    n_cohorts: int = 6,
) -> Dict[str, Any]:
    """Quantify LASSO vs ELASTICNET effective_k_ parity in p >> n and ADASYN MNAR attrition."""
    rng = np.random.default_rng(seed)
    lasso_records: List[Dict[str, Any]] = []
    elasticnet_records: List[Dict[str, Any]] = []
    route_specs = (
        ("E1_ORIGINAL", "NONE"),
        ("E2_SMOTE", "SMOTE"),
        ("E2_RUS", "RUS"),
        ("E2_ROS", "ROS"),
    )
    for selector_name, out_records in (("LASSO", lasso_records), ("ELASTICNET", elasticnet_records)):
        for route_label, sampler_name in route_specs:
            for k_val in (2, 4, 8, 16):
                effective_ks: List[int] = []
                nonzero_counts: List[int] = []
                failures = 0
                for c_idx in range(n_cohorts):
                    cohort_rng = np.random.default_rng(seed + c_idx)
                    y = np.array([0] * 45 + [1] * 15, dtype=int)
                    X = cohort_rng.normal(0.0, 1.0, size=(60, 120))
                    X[y == 1, :6] += 1.2
                    X_prep = RadiomicsPreprocessor().fit_transform(X, y)
                    if sampler_name != "NONE":
                        try:
                            X_fit, y_fit, _ = ResamplingEngine(
                                sampler_name,
                                random_state=seed + c_idx,
                                allow_explicit_ros=(sampler_name == "ROS"),
                            ).fit_resample(X_prep, y)
                        except GeometricResamplingError:
                            failures += 1
                            continue
                    else:
                        X_fit, y_fit = X_prep, y
                    try:
                        sel = FeatureSelector(
                            selector_name, k=k_val, random_state=seed + c_idx, l1_ratio=0.5
                        ).fit(X_fit, y_fit)
                        effective_ks.append(int(sel.effective_k_ or 0))
                        nonzero_counts.append(int(sel.n_nonzero_candidates_ or 0))
                    except PreprocessingValidationError:
                        failures += 1
                out_records.append(
                    {
                        "selector": selector_name,
                        "route": route_label,
                        "requested_k": int(k_val),
                        "n_evaluated": len(effective_ks),
                        "n_failed": failures,
                        "mean_effective_k": float(np.mean(effective_ks)) if effective_ks else 0.0,
                        "mean_n_nonzero_candidates": (
                            float(np.mean(nonzero_counts)) if nonzero_counts else 0.0
                        ),
                        "collapse_rate": (
                            float(np.mean([ek < k_val for ek in effective_ks]))
                            if effective_ks
                            else 1.0
                        ),
                    }
                )

    adasyn_records: List[Dict[str, Any]] = []
    for regime_name, signal_shift in (
        ("moderate_separability", 1.0),
        ("high_separability", 4.5),
    ):
        for route_name in ("E1", "E2"):
            n_failed = 0
            for c_idx in range(n_cohorts):
                y = np.array([0] * 48 + [1] * 12, dtype=int)
                X = pd.DataFrame(
                    rng.normal(0.0, 1.0, size=(60, 20)),
                    columns=[f"f{i}" for i in range(20)],
                )
                X.loc[y == 1, [f"f{i}" for i in range(8)]] += signal_shift
                ids = np.array([f"A_{c_idx}_{i:02d}" for i in range(60)])
                splits = build_inner_splits(
                    y, None, n_splits=2, random_state=seed + c_idx,
                    dataset_id=f"ADASYN_{regime_name}_{c_idx}", repeat=0, outer_fold=0,
                )
                try:
                    RouteAwareNestedEstimator(
                        route=route_name,
                        selector="ANOVA",
                        k=8,
                        sampler="ADASYN",
                        classifier="LR",
                        random_state=seed + c_idx,
                        param_grid={"C": [1.0]},
                        dataset_id=f"ADASYN_{regime_name}_{c_idx}",
                        repeat_idx=0,
                        outer_fold_idx=0,
                        track_memory=False,
                        cache_inner_fold_prep=True,
                    ).fit(X, y, None, splits, ids)
                except GeometricResamplingError:
                    n_failed += 1
            adasyn_records.append(
                {
                    "regime": regime_name,
                    "route": route_name,
                    "k": 8,
                    "n_cohorts": n_cohorts,
                    "n_failed": n_failed,
                    "attrition_rate": float(n_failed / max(1, n_cohorts)),
                }
            )
    n_min_eligibility_sweep: List[Dict[str, Any]] = []
    outer_splits_sweep = 5
    inner_splits_sweep = 3
    inner_frac = ((outer_splits_sweep - 1) / outer_splits_sweep) * (
        (inner_splits_sweep - 1) / inner_splits_sweep
    )
    for n_min in (12, 20, 30):
        n_total = 4 * n_min
        expected_inner_n_min = n_min * inner_frac
        epv_k16 = expected_inner_n_min / 16.0
        inner_n = int(round(n_total * inner_frac))
        inner_pos = max(2, int(round(expected_inner_n_min)))
        inner_neg = max(2, inner_n - inner_pos)
        adasyn_fail = 0
        mi_fail = 0
        for c_idx in range(n_cohorts):
            y_in = np.array([0] * inner_neg + [1] * inner_pos, dtype=int)
            X_in = rng.normal(0.0, 1.0, size=(len(y_in), 120))
            X_in[y_in == 1, :6] += 2.0
            X_prep = RadiomicsPreprocessor().fit_transform(X_in, y_in)
            try:
                ResamplingEngine("ADASYN", random_state=seed + c_idx).fit_resample(X_prep, y_in)
            except GeometricResamplingError:
                adasyn_fail += 1
            try:
                FeatureSelector(
                    "MI", k=min(8, X_prep.shape[1]), random_state=seed + c_idx
                ).fit(X_prep, y_in)
            except (PreprocessingValidationError, ValueError):
                mi_fail += 1
        n_min_eligibility_sweep.append(
            {
                "n_min": int(n_min),
                "n_total": int(n_total),
                "expected_inner_n_min": round(float(expected_inner_n_min), 2),
                "epv_k16": round(float(epv_k16), 4),
                "adasyn_attrition_rate": float(adasyn_fail / max(1, n_cohorts)),
                "mi_failure_rate": float(mi_fail / max(1, n_cohorts)),
            }
        )
    return {
        "n_cohorts": n_cohorts,
        "lasso_effective_k": lasso_records,
        "elasticnet_effective_k": elasticnet_records,
        "adasyn_attrition": adasyn_records,
        "n_min_eligibility_sweep": n_min_eligibility_sweep,
    }


def write_decision_worksheet(
    path: Path, *, contract: Mapping[str, Any], report: Mapping[str, Any]
) -> None:
    """Emit a human-readable worksheet linking pending contract keys to observed evidence."""
    lines = [
        "# Pre-Freeze Methodological Decision Worksheet",
        "",
        f"> **Execution scope:** `{report['execution_scope']}` (synthetic only; zero confirmatory data accessed)",
        f"> **Contract status:** `{contract.get('contract_status')}` (`configs/scientific_contract.yaml`)",
        "",
        "## 1. Contract Decisions (Status & Empirical Evidence)",
        "",
        "| Decision Key | Recommended Option | Approved Option | Status | Empirical Note from Simulation |",
        "| --- | --- | --- | --- | --- |",
    ]
    mult = report.get("multiplicity", {})
    null_m = mult.get("global_null", {})
    clust_m = mult.get("clustered_cohort_family_null", {})
    mm = report.get("mixed_model", {})
    prep_rows = report.get("preprocessing_guards") or report.get("calibration_preprocessing", [])

    evidence_notes = {
        "multiplicity_correction": (
            f"global_null Single-Primary t={null_m.get('single_primary_global_t_rejection_rate', 'n/a')}, "
            f"Boot CI={null_m.get('single_primary_bootstrap_ci_rejection_rate', 'n/a')}, "
            f"Holm FWER={null_m.get('holm_family_rejection_rate', 'n/a')}, "
            f"BH={null_m.get('bh_family_rejection_rate', 'n/a')}, "
            f"unadj={null_m.get('unadjusted_family_rejection_rate', 'n/a')}"
        ),
        "dataset_family_clustering": (
            f"Clustered null naive FWER={clust_m.get('naive_ignoring_family_fwer', 'n/a')} "
            f"vs clustered FWER={clust_m.get('clustered_by_family_fwer', 'n/a')}"
        ),
        "mixed_effects_model": f"MixedLM tested across {mm.get('n_panels', 'n/a')} panels/regime (REML_LBFGS).",
        "calibrator": "Calibration omitted: benchmark runs 100% calibration-free v4 ranking pipeline (CALIBRATION_FREE).",
        "primary_classifier": f"Tested {sorted({r['classifier'] for r in prep_rows})}; XGB blocks R0_CW until fold-local weighting exists.",
    }
    for key, spec in contract.get("decisions", {}).items():
        rec = spec.get("recommended_option", "")
        approved = spec.get("approved_option", "PENDING")
        status = spec.get("status", "PENDING")
        note = evidence_notes.get(key, "Structural/governance decision (see contract & config)")
        lines.append(f"| `{key}` | `{rec}` | `{approved}` | `{status}` | {note} |")

    if mult:
        lines.extend(
            [
                "",
                "## 2. Multiplicity & Completion Bias Summary",
                "",
                "| Scenario | Single-Primary t | Single-Primary Boot CI | Holm FWER/Power | BH Rate | Unadjusted Rate | max-\\|t\\| Rate |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for s_name in ("global_null", "global_homogeneous_alt", "sampler_heterogeneous_alt"):
            item = mult.get(s_name, {})
            if item:
                sp_t = item.get("single_primary_global_t_rejection_rate")
                sp_boot = item.get("single_primary_bootstrap_ci_rejection_rate")
                sp_t_str = f"{float(sp_t):.3f}" if sp_t is not None else "n/a"
                sp_boot_str = f"{float(sp_boot):.3f}" if sp_boot is not None else "n/a"
                lines.append(
                    f"| `{s_name}` | {sp_t_str} | {sp_boot_str} | "
                    f"{item['holm_family_rejection_rate']:.3f} | "
                    f"{item['bh_family_rejection_rate']:.3f} | "
                    f"{item['unadjusted_family_rejection_rate']:.3f} | "
                    f"{item['max_t_omnibus_rejection_rate']:.3f} |"
                )

    if mm and mm.get("regimes"):
        lines.extend(
            [
                "",
                "## 3. MixedLM Convergence & Singularity Summary",
                "",
                "| Regime | Policy & Threshold | Converged | Blocked | Rate | Median ms |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for reg_name, runs in mm["regimes"].items():
            for cfg_key, stats in runs.items():
                lines.append(
                    f"| `{reg_name}` | `{cfg_key}` | {stats['converged']} | "
                    f"{stats['blocked_singular_or_nonconv']} | "
                    f"{stats['convergence_rate']:.2f} | {stats['median_ms']:.1f} |"
                )

    if prep_rows:
        lines.extend(
            [
                "",
                "## 4. Preprocessing, Ranking & Variance Policy Guard Checks",
                "",
                "| Cohort | Policy | Classifier | All 4 Routes | E1 AUPRC | E1 ROC-AUC | E1 Inner Nogueira | Elapsed (s) | Blocked Routes |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in prep_rows:
            blocked_str = ", ".join(f"{r}: {m.split(':')[0]}" for r, m in row["blocked_routes"].items()) or "none"
            auprc_str = f"{row['E1_auprc_precal']:.3f}" if row.get("E1_auprc_precal") is not None else "n/a"
            roc_str = f"{row['E1_rocauc_precal']:.3f}" if row.get("E1_rocauc_precal") is not None else "n/a"
            nog_str = f"{row['E1_inner_nogueira']:.3f}" if row.get("E1_inner_nogueira") is not None else "n/a"
            lines.append(
                f"| `{row['cohort']}` | `{row['variance_policy']}` | `{row['classifier']}` | "
                f"{row['all_four_routes_succeeded']} | {auprc_str} | {roc_str} | {nog_str} | "
                f"{row['elapsed_seconds']:.2f} | `{blocked_str}` |"
            )

    lasso_adasyn = report.get("lasso_adasyn", {})
    if lasso_adasyn:
        lines.extend(
            [
                "",
                "## 5. LASSO vs ELASTICNET Effective-k Parity & ADASYN MNAR Attrition",
                "",
                "| Selector | Route | Requested k | Mean effective_k | Collapse Rate |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for row in lasso_adasyn.get("lasso_effective_k", []):
            lines.append(
                f"| `{row.get('selector', 'LASSO')}` | `{row['route']}` | {row['requested_k']} | "
                f"{row['mean_effective_k']:.2f} | {row['collapse_rate']:.2f} |"
            )
        for row in lasso_adasyn.get("elasticnet_effective_k", []):
            lines.append(
                f"| `{row.get('selector', 'ELASTICNET')}` | `{row['route']}` | {row['requested_k']} | "
                f"{row['mean_effective_k']:.2f} | {row['collapse_rate']:.2f} |"
            )
        lines.extend(
            [
                "",
                "| Regime | Route | k | Attrition Rate |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in lasso_adasyn.get("adasyn_attrition", []):
            lines.append(
                f"| `{row['regime']}` | `{row['route']}` | {row['k']} | {row['attrition_rate']:.2f} |"
            )
        sweep_rows = lasso_adasyn.get("n_min_eligibility_sweep", [])
        if sweep_rows:
            lines.extend(
                [
                    "",
                    "Note: Primary confirmatory protocol uses `min_imbalance_ratio: 1.50` (sensitivity stratum `1.85`) and `k_values: [2, 4, 8, 16]` (`144` contexts).",
                    "",
                    "| n_min | n_total | Expected inner n_min | EPV @ k=16 | ADASYN Attrition | MI Failure |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for row in sweep_rows:
                lines.append(
                    f"| {row['n_min']} | {row['n_total']} | "
                    f"{row['expected_inner_n_min']:.2f} | {row['epv_k16']:.4f} | "
                    f"{row['adasyn_attrition_rate']:.2f} | {row['mi_failure_rate']:.2f} |"
                )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_simulation(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_experiment_config(str(args.config))
    contract = load_scientific_contract(args.contract)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = {
        "preprocessing_guards" if item == "calibration_preprocessing" else item
        for item in args.experiments
    }
    if "all" in selected:
        selected = {
            "multiplicity",
            "mixed_model",
            "preprocessing_guards",
            "lasso_adasyn",
        }

    report: Dict[str, Any] = {
        "execution_scope": "NON_CONFIRMATORY_PRE_FREEZE_SIMULATION",
        "study_phase": "pre_freeze_simulation",
        "calibration_mode": "CALIBRATION_FREE",
        "seed": args.seed,
        "alpha": args.alpha,
        "n_mc": args.n_mc,
        "bootstrap_draws": args.bootstrap_draws,
        "contract_status": contract.get("contract_status"),
    }

    if "multiplicity" in selected:
        report["multiplicity"] = run_multiplicity_simulation(
            n_mc=args.n_mc,
            bootstrap_draws=args.bootstrap_draws,
            alpha=args.alpha,
            seed=args.seed,
        )
    if "mixed_model" in selected:
        report["mixed_model"] = run_mixed_model_simulation(
            config=config,
            n_panels=min(args.n_mc, 30),
            seed=args.seed + 1000,
        )
    if "preprocessing_guards" in selected:
        report["preprocessing_guards"] = run_preprocessing_and_classifier_simulation(
            config=config,
            classifiers=args.classifiers,
            variance_policies=args.variance_policies,
            seed=args.seed + 2000,
        )
    if "lasso_adasyn" in selected:
        report["lasso_adasyn"] = run_lasso_and_adasyn_diagnostics(
            seed=args.seed + 3000,
            n_cohorts=min(args.n_mc, 6),
        )

    report_path = out_dir / "simulation_report.json"
    worksheet_path = out_dir / "DECISION_WORKSHEET.md"
    _write_json(report_path, report)
    write_decision_worksheet(worksheet_path, contract=contract, report=report)
    return {
        "execution_scope": report["execution_scope"],
        "report_path": str(report_path),
        "worksheet_path": str(worksheet_path),
        "experiments_run": sorted(selected),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run non-confirmatory pre-freeze simulations to inform PENDING contract decisions."
    )
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--contract", default="configs/scientific_contract.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[
            "all",
            "multiplicity",
            "mixed_model",
            "preprocessing_guards",
            "calibration_preprocessing",
            "lasso_adasyn",
        ],
        default=["all"],
    )
    parser.add_argument("--n-mc", type=int, default=40)
    parser.add_argument("--bootstrap-draws", type=int, default=1999)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classifiers", nargs="+", default=["LR", "RF", "SVM", "XGB"])
    parser.add_argument(
        "--variance-policies",
        nargs="+",
        default=["DROP_INNER_TRAIN_ONLY", "KEEP"],
    )
    args = parser.parse_args(argv)
    if args.n_mc < 2:
        parser.error("--n-mc must be >= 2")
    if args.bootstrap_draws < 999:
        parser.error("--bootstrap-draws must be >= 999")
    if not 0.0 < args.alpha < 0.5:
        parser.error("--alpha must satisfy 0 < alpha < 0.5")

    summary = run_simulation(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
