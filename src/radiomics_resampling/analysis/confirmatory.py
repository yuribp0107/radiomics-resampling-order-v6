"""Confirmatory inference with datasets, never folds or repetitions, as units."""

from __future__ import annotations

import json
import hashlib
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..evaluation import perform_tost_equivalence
from ..scientific_contract import (
    H1_COMPLETE_DATASET_COUNT,
    H1_CONTEXTS_PER_SAMPLER,
    H1_CORE_SAMPLERS,
    H1_INCLUDED_K_VALUES,
    H1_INCLUDED_SELECTORS,
    H1_MIN_COMPLETE_DATASETS,
    H1_PROPOSED_CONTEXT_COUNT,
    H1_SECONDARY_SAMPLERS,
)


class ConfirmatoryInferenceError(RuntimeError):
    """Raised when confirmatory effects violate frozen design assumptions."""


class MixedModelFitError(RuntimeError):
    """Raised for unavailable, non-converged, singular, or unapproved mixed models."""


H1_SAMPLERS = ("SMOTE", "ADASYN", "ROS", "RUS")
H1_SENSITIVITY_THREE_SAMPLERS = H1_CORE_SAMPLERS
_STATSMODELS_UNSCALED_BOUNDARY_WARNING = "The MLE may be on the boundary of the parameter space."
H1_CONTRASTS = {
    "OVERSAMPLING_MINUS_RUS": np.array([1 / 3, 1 / 3, 1 / 3, -1.0]),
    "SYNTHETIC_MINUS_ROS": np.array([1 / 2, 1 / 2, -1.0, 0.0]),
    "SMOTE_MINUS_ADASYN": np.array([1.0, -1.0, 0.0, 0.0]),
}
H1_SENSITIVITY_THREE_SAMPLER_CONTRASTS = {
    "OVERSAMPLING_MINUS_RUS": np.array([0.5, 0.5, -1.0]),
    "SMOTE_MINUS_ROS": np.array([1.0, -1.0, 0.0]),
}
VALID_CLUSTER_WEIGHTINGS = {"EQUAL_FAMILY", "EQUAL_DATASET"}
VALID_H1_MULTIPLICITY_POLICIES = {"NONE_SINGLE_PRIMARY", "HOLM_FOUR_RAW_PVALUES"}


def _holm_adjust(pvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Holm adjusted p-values and the raw-p ordering."""
    order = np.argsort(pvalues)
    ordered = pvalues[order]
    adjusted_ordered = np.maximum.accumulate(
        np.minimum(1.0, ordered * np.arange(len(pvalues), 0, -1))
    )
    adjusted = np.empty_like(adjusted_ordered)
    adjusted[order] = adjusted_ordered
    return adjusted, order


def _build_sampler_contrasts(samplers: Sequence[str]) -> Dict[str, np.ndarray]:
    """Build named contrast vectors aligned by sampler name (never positional order)."""
    samplers_up = [str(s).strip().upper() for s in samplers]
    idx_of = {name: i for i, name in enumerate(samplers_up)}
    n_s = len(samplers_up)

    def _vec(pos_names: Sequence[str], neg_names: Sequence[str]) -> np.ndarray:
        w = np.zeros(n_s, dtype=float)
        for nm in pos_names:
            w[idx_of[nm]] = 1.0 / float(len(pos_names))
        for nm in neg_names:
            w[idx_of[nm]] = -1.0 / float(len(neg_names))
        return w

    contrasts: Dict[str, np.ndarray] = {}
    over_names = [s for s in ("SMOTE", "ADASYN", "ROS") if s in idx_of]
    if "RUS" in idx_of and over_names:
        contrasts["OVERSAMPLING_MINUS_RUS"] = _vec(over_names, ["RUS"])
    synth_names = [s for s in ("SMOTE", "ADASYN") if s in idx_of]
    if synth_names and "ROS" in idx_of:
        if len(synth_names) == 2:
            contrasts["SYNTHETIC_MINUS_ROS"] = _vec(["SMOTE", "ADASYN"], ["ROS"])
        elif "SMOTE" in idx_of:
            contrasts["SMOTE_MINUS_ROS"] = _vec(["SMOTE"], ["ROS"])
        else:
            contrasts["ADASYN_MINUS_ROS"] = _vec(["ADASYN"], ["ROS"])
    if "SMOTE" in idx_of and "ADASYN" in idx_of:
        contrasts["SMOTE_MINUS_ADASYN"] = _vec(["SMOTE"], ["ADASYN"])
    return contrasts


def aggregate_h1_context_effects(
    context_effects: pd.DataFrame,
    *,
    expected_samplers: Optional[Sequence[str]] = None,
    expected_selectors: Sequence[str] = H1_INCLUDED_SELECTORS,
    expected_k_values: Sequence[int] = H1_INCLUDED_K_VALUES,
    expected_classifiers: Sequence[str] = ("LR", "RF", "SVM"),
) -> pd.DataFrame:
    """Validate complete context grids (108 core 3-sampler or 144 4-sampler) and average per sampler."""
    required = {
        "dataset_id", "sampler", "selector", "k", "classifier", "Delta_AUPRC",
        "status", "experimental_unit",
    }
    missing = sorted(required.difference(context_effects.columns))
    if missing:
        raise ConfirmatoryInferenceError(f"Columnas H1 ausentes: {missing}")
    frame = context_effects.copy()
    if frame.empty:
        raise ConfirmatoryInferenceError("La tabla H1 está vacía.")
    if set(frame["status"].astype(str)) != {"SUCCESS"}:
        raise ConfirmatoryInferenceError("H1 no admite celdas fallidas ni incompletas.")
    if set(frame["experimental_unit"].astype(str)) != {"dataset"}:
        raise ConfirmatoryInferenceError("La unidad inferencial H1 debe ser dataset.")
    frame["sampler"] = frame["sampler"].astype(str).str.upper()
    frame["selector"] = frame["selector"].astype(str).str.upper()
    frame["classifier"] = frame["classifier"].astype(str).str.upper()
    frame["k"] = pd.to_numeric(frame["k"], errors="coerce")
    if frame["dataset_id"].isna().any() or frame["dataset_id"].astype(str).str.strip().eq("").any():
        raise ConfirmatoryInferenceError("dataset_id no puede estar vacío.")
    has_family = "cohort_family" in frame.columns
    if has_family:
        if (
            frame["cohort_family"].isna().any()
            or frame["cohort_family"].astype(str).str.strip().eq("").any()
        ):
            raise ConfirmatoryInferenceError("cohort_family no puede estar vacío.")
        frame["cohort_family"] = frame["cohort_family"].astype(str).str.strip()
        if frame.groupby("dataset_id")["cohort_family"].nunique().gt(1).any():
            raise ConfirmatoryInferenceError(
                "Cada dataset_id debe pertenecer a una única cohort_family."
            )
    if expected_samplers is None:
        observed_samplers = set(frame["sampler"])
        target_samplers = (
            tuple(H1_CORE_SAMPLERS)
            if observed_samplers == set(H1_CORE_SAMPLERS)
            else tuple(H1_SAMPLERS)
        )
    else:
        target_samplers = tuple(str(s).upper() for s in expected_samplers)
    if not set(frame["sampler"]).issubset(target_samplers):
        raise ConfirmatoryInferenceError("H1 contiene un sampler no prespecificado.")
    frame["Delta_AUPRC"] = pd.to_numeric(frame["Delta_AUPRC"], errors="coerce")
    values = frame["Delta_AUPRC"].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < -1.0) | (values > 1.0)):
        raise ConfirmatoryInferenceError("Delta_AUPRC debe ser finito y pertenecer a [-1, 1].")
    context_key = ["dataset_id", "sampler", "selector", "k", "classifier"]
    if frame.duplicated(context_key).any():
        raise ConfirmatoryInferenceError("La grilla H1 contiene contextos duplicados.")
    sel_tuple = tuple(str(s).upper() for s in expected_selectors)
    k_tuple = tuple(int(v) for v in expected_k_values)
    clf_tuple = tuple(str(c).upper() for c in expected_classifiers)
    expected_contexts = {
        (sampler, selector, k, classifier)
        for sampler in target_samplers
        for selector in sel_tuple
        for k in k_tuple
        for classifier in clf_tuple
    }
    expected_count = len(expected_contexts)
    subcontexts_per_sampler = len(sel_tuple) * len(k_tuple) * len(clf_tuple)
    for dataset_id, group in frame.groupby("dataset_id", sort=False):
        observed = set(
            group[["sampler", "selector", "k", "classifier"]]
            .itertuples(index=False, name=None)
        )
        if observed != expected_contexts:
            raise ConfirmatoryInferenceError(
                f"{dataset_id}: se requieren exactamente los {expected_count} contextos H1."
            )
    group_cols = ["dataset_id", "cohort_family", "sampler"] if has_family else ["dataset_id", "sampler"]
    aggregated = (
        frame.groupby(group_cols, sort=False, as_index=False)["Delta_AUPRC"]
        .mean()
    )
    aggregated["status"] = "SUCCESS"
    aggregated["experimental_unit"] = "dataset"
    aggregated["contexts_averaged"] = int(subcontexts_per_sampler)
    return aggregated


def aggregate_decoupled_benchmark_effects(
    context_effects: pd.DataFrame,
    *,
    core_samplers: Sequence[str] = H1_CORE_SAMPLERS,
    secondary_samplers: Sequence[str] = H1_SECONDARY_SAMPLERS,
    selectors: Optional[Sequence[str]] = None,
    k_values: Optional[Sequence[int]] = None,
    classifiers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Aggregate benchmark effects isolating failures per (dataset_id, sampler)."""
    required = {
        "dataset_id",
        "sampler",
        "selector",
        "k",
        "classifier",
        "Delta_AUPRC",
        "status",
        "experimental_unit",
    }
    missing = sorted(required.difference(context_effects.columns))
    if missing:
        raise ConfirmatoryInferenceError(f"Columnas desacopladas ausentes: {missing}")
    if context_effects.empty:
        raise ConfirmatoryInferenceError("La tabla de efectos contextuales está vacía.")

    frame = context_effects.copy()
    if frame["dataset_id"].isna().any() or frame["dataset_id"].astype(str).str.strip().eq("").any():
        raise ConfirmatoryInferenceError("dataset_id no puede estar vacío.")
    frame["dataset_id"] = frame["dataset_id"].astype(str).str.strip()
    frame["sampler"] = frame["sampler"].astype(str).str.upper()
    frame["selector"] = frame["selector"].astype(str).str.upper()
    frame["classifier"] = frame["classifier"].astype(str).str.upper()
    frame["k"] = pd.to_numeric(frame["k"], errors="coerce").astype("Int64")
    if frame["k"].isna().any():
        raise ConfirmatoryInferenceError("La columna k contiene valores inválidos.")
    frame["k"] = frame["k"].astype(int)
    if set(frame["experimental_unit"].astype(str)) != {"dataset"}:
        raise ConfirmatoryInferenceError("La unidad inferencial debe ser dataset.")

    has_family = "cohort_family" in frame.columns
    if has_family:
        if (
            frame["cohort_family"].isna().any()
            or frame["cohort_family"].astype(str).str.strip().eq("").any()
        ):
            raise ConfirmatoryInferenceError("cohort_family no puede estar vacío.")
        frame["cohort_family"] = frame["cohort_family"].astype(str).str.strip()
        if frame.groupby("dataset_id")["cohort_family"].nunique().gt(1).any():
            raise ConfirmatoryInferenceError(
                "Cada dataset_id debe pertenecer a una única cohort_family."
            )

    core_tup = tuple(str(s).upper() for s in core_samplers)
    sec_tup = tuple(str(s).upper() for s in secondary_samplers if str(s).upper() not in core_tup)
    sel_tup = (
        tuple(str(s).upper() for s in selectors)
        if selectors is not None
        else tuple(sorted(frame["selector"].unique().tolist()))
    )
    k_tup = (
        tuple(int(v) for v in k_values)
        if k_values is not None
        else tuple(sorted(int(v) for v in frame["k"].unique().tolist()))
    )
    clf_tup = (
        tuple(str(c).upper() for c in classifiers)
        if classifiers is not None
        else tuple(sorted(frame["classifier"].unique().tolist()))
    )
    expected_subgrid = {
        (sel, k_val, clf)
        for sel in sel_tup
        for k_val in k_tup
        for clf in clf_tup
    }
    if not expected_subgrid:
        raise ConfirmatoryInferenceError("La subgrilla (selector, k, classifier) está vacía.")

    context_key = ["dataset_id", "sampler", "selector", "k", "classifier"]
    if frame.duplicated(context_key).any():
        raise ConfirmatoryInferenceError("La tabla de efectos contiene contextos duplicados.")

    all_dataset_ids = sorted(frame["dataset_id"].unique().tolist())
    status_str = frame["status"].astype(str)
    success_df = frame.loc[status_str == "SUCCESS"].copy()
    failure_records = frame.loc[status_str != "SUCCESS"].copy().reset_index(drop=True)

    if not success_df.empty:
        success_df["Delta_AUPRC"] = pd.to_numeric(success_df["Delta_AUPRC"], errors="coerce")
        vals = success_df["Delta_AUPRC"].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or np.any((vals < -1.0) | (vals > 1.0)):
            raise ConfirmatoryInferenceError(
                "Las filas SUCCESS contienen Delta_AUPRC no finitos o fuera de [-1, 1]."
            )

    sampler_completed: Dict[str, List[str]] = {s: [] for s in (*core_tup, *sec_tup)}
    sampler_failed: Dict[str, List[str]] = {s: [] for s in (*core_tup, *sec_tup)}
    for ds_id in all_dataset_ids:
        ds_succ = success_df.loc[success_df["dataset_id"] == ds_id]
        for s_name in (*core_tup, *sec_tup):
            sub = ds_succ.loc[ds_succ["sampler"] == s_name]
            observed_sub = set(sub[["selector", "k", "classifier"]].itertuples(index=False, name=None))
            if observed_sub == expected_subgrid and len(sub) == len(expected_subgrid):
                sampler_completed[s_name].append(ds_id)
            else:
                sampler_failed[s_name].append(ds_id)

    core_completed_ids = sorted(
        ds_id
        for ds_id in all_dataset_ids
        if core_tup and all(ds_id in sampler_completed[s] for s in core_tup)
    )
    core_failed_ids = [ds_id for ds_id in all_dataset_ids if ds_id not in set(core_completed_ids)]

    core_context_effects = success_df.loc[
        success_df["dataset_id"].isin(core_completed_ids) & success_df["sampler"].isin(core_tup)
    ].copy().reset_index(drop=True)
    group_cols = ["dataset_id", "cohort_family", "sampler"] if has_family else ["dataset_id", "sampler"]
    if core_context_effects.empty:
        core_sampler_effects = pd.DataFrame(
            columns=[*group_cols, "Delta_AUPRC", "status", "experimental_unit", "contexts_averaged"]
        )
    else:
        core_sampler_effects = (
            core_context_effects.groupby(group_cols, sort=True, as_index=False)["Delta_AUPRC"].mean()
        )
        core_sampler_effects["status"] = "SUCCESS"
        core_sampler_effects["experimental_unit"] = "dataset"
        core_sampler_effects["contexts_averaged"] = int(len(expected_subgrid))

    secondary_context_effects: Dict[str, pd.DataFrame] = {}
    secondary_sampler_effects: Dict[str, pd.DataFrame] = {}
    for s_name in sec_tup:
        comp_ids = sampler_completed[s_name]
        sec_ctx = success_df.loc[
            success_df["dataset_id"].isin(comp_ids) & (success_df["sampler"] == s_name)
        ].copy().reset_index(drop=True)
        secondary_context_effects[s_name] = sec_ctx
        if sec_ctx.empty:
            secondary_sampler_effects[s_name] = pd.DataFrame(
                columns=[*group_cols, "Delta_AUPRC", "status", "experimental_unit", "contexts_averaged"]
            )
        else:
            sec_agg = sec_ctx.groupby(group_cols, sort=True, as_index=False)["Delta_AUPRC"].mean()
            sec_agg["status"] = "SUCCESS"
            sec_agg["experimental_unit"] = "dataset"
            sec_agg["contexts_averaged"] = int(len(expected_subgrid))
            secondary_sampler_effects[s_name] = sec_agg

    all_samplers_complete_ids = sorted(
        ds_id
        for ds_id in all_dataset_ids
        if all(ds_id in sampler_completed[s] for s in (*core_tup, *sec_tup))
    )
    four_ctx = success_df.loc[
        success_df["dataset_id"].isin(all_samplers_complete_ids)
        & success_df["sampler"].isin((*core_tup, *sec_tup))
    ].copy()
    if four_ctx.empty:
        four_sampler_complete_effects = pd.DataFrame(
            columns=[*group_cols, "Delta_AUPRC", "status", "experimental_unit", "contexts_averaged"]
        )
    else:
        four_sampler_complete_effects = (
            four_ctx.groupby(group_cols, sort=True, as_index=False)["Delta_AUPRC"].mean()
        )
        four_sampler_complete_effects["status"] = "SUCCESS"
        four_sampler_complete_effects["experimental_unit"] = "dataset"
        four_sampler_complete_effects["contexts_averaged"] = int(len(expected_subgrid))

    return {
        "core_samplers": list(core_tup),
        "secondary_samplers": list(sec_tup),
        "subgrid_contexts_per_sampler": int(len(expected_subgrid)),
        "all_dataset_ids": all_dataset_ids,
        "core_completed_dataset_ids": core_completed_ids,
        "core_failed_dataset_ids": core_failed_ids,
        "secondary_completed_dataset_ids": {s: sampler_completed[s] for s in sec_tup},
        "secondary_failed_dataset_ids": {s: sampler_failed[s] for s in sec_tup},
        "all_samplers_completed_dataset_ids": all_samplers_complete_ids,
        "core_context_effects": core_context_effects,
        "secondary_context_effects": secondary_context_effects,
        "core_sampler_effects": core_sampler_effects,
        "secondary_sampler_effects": secondary_sampler_effects,
        "four_sampler_complete_effects": four_sampler_complete_effects,
        "failure_records": failure_records,
    }


def _prepare_sampler_matrix(
    sampler_effects: pd.DataFrame,
    *,
    expected_samplers: Sequence[str],
    design_size: Optional[int],
    cluster_by_cohort_family: bool,
    cluster_weighting: str,
) -> tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray], str, int]:
    required = {"dataset_id", "sampler", "Delta_AUPRC", "status", "experimental_unit"}
    missing = sorted(required.difference(sampler_effects.columns))
    if missing:
        raise ConfirmatoryInferenceError(f"Columnas agregadas H1 ausentes: {missing}")
    if cluster_weighting not in VALID_CLUSTER_WEIGHTINGS:
        raise ConfirmatoryInferenceError(
            f"cluster_weighting inválido: {cluster_weighting!r}; use {sorted(VALID_CLUSTER_WEIGHTINGS)}."
        )
    frame = sampler_effects.copy()
    if frame.empty:
        raise ConfirmatoryInferenceError("La tabla de efectos por sampler está vacía.")
    if frame["dataset_id"].isna().any() or frame["dataset_id"].astype(str).str.strip().eq("").any():
        raise ConfirmatoryInferenceError("dataset_id no puede estar vacío.")
    if set(frame["status"].astype(str)) != {"SUCCESS"}:
        raise ConfirmatoryInferenceError("Los fallos H1 deben resolverse mediante la lista congelada.")
    if set(frame["experimental_unit"].astype(str)) != {"dataset"}:
        raise ConfirmatoryInferenceError("La unidad inferencial H1 debe ser dataset.")
    frame["sampler"] = frame["sampler"].astype(str).str.upper()
    if not set(frame["sampler"]).issubset(expected_samplers):
        raise ConfirmatoryInferenceError(
            f"Se recibieron samplers fuera del diseño esperado {list(expected_samplers)}."
        )
    if frame.duplicated(["dataset_id", "sampler"]).any():
        raise ConfirmatoryInferenceError("Se recibió más de un efecto por dataset y sampler.")
    if cluster_by_cohort_family and "cohort_family" not in frame.columns:
        raise ConfirmatoryInferenceError(
            "cluster_by_cohort_family=True requiere la columna 'cohort_family' en sampler_effects."
        )

    matrix = frame.pivot(index="dataset_id", columns="sampler", values="Delta_AUPRC")
    if design_size is not None and len(matrix) != design_size:
        raise ConfirmatoryInferenceError(
            f"H1 requiere exactamente {design_size} datasets completos; recibió {len(matrix)}."
        )
    if len(matrix) < 2 or set(matrix.columns) != set(expected_samplers):
        raise ConfirmatoryInferenceError(
            f"Se requieren al menos 2 datasets completos con los samplers {list(expected_samplers)}."
        )
    matrix = matrix.loc[:, list(expected_samplers)].sort_index()
    dataset_values = matrix.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(dataset_values)) or np.any(
        (dataset_values < -1.0) | (dataset_values > 1.0)
    ):
        raise ConfirmatoryInferenceError("Los efectos H1 deben ser finitos y pertenecer a [-1, 1].")

    n_datasets = len(dataset_values)
    clustering_mode = "INDEPENDENT_DATASETS"
    n_families = n_datasets
    values = dataset_values
    cluster_sizes: Optional[np.ndarray] = None

    if "cohort_family" in frame.columns:
        if (
            frame["cohort_family"].isna().any()
            or frame["cohort_family"].astype(str).str.strip().eq("").any()
        ):
            raise ConfirmatoryInferenceError("cohort_family no puede estar vacío.")
        if frame.groupby("dataset_id")["cohort_family"].nunique().gt(1).any():
            raise ConfirmatoryInferenceError(
                "Cada dataset_id debe pertenecer a una única cohort_family."
            )
        family_series = (
            frame.drop_duplicates("dataset_id")
            .set_index("dataset_id")["cohort_family"]
            .loc[matrix.index]
            .astype(str)
            .str.strip()
        )
        n_families = int(family_series.nunique())
        if n_families < n_datasets:
            if not cluster_by_cohort_family:
                raise ConfirmatoryInferenceError(
                    "H1 i.i.d. requiere familias independientes; pase cluster_by_cohort_family=True "
                    "o resuelva el solapamiento antes de inferir."
                )
            if n_families < 2:
                raise ConfirmatoryInferenceError(
                    "La inferencia agrupada por cohort_family requiere al menos 2 familias."
                )
            clustering_mode = "COHORT_FAMILY_CLUSTER"
            if cluster_weighting == "EQUAL_FAMILY":
                family_matrix = matrix.groupby(family_series, sort=True).mean()
                values = family_matrix.to_numpy(dtype=float)
            else:
                grouped = matrix.groupby(family_series, sort=True)
                values = grouped.sum().to_numpy(dtype=float)
                cluster_sizes = grouped.size().to_numpy(dtype=float)

    return matrix, values, cluster_sizes, clustering_mode, n_families


def _run_paired_bootstrap_inference(
    *,
    matrix: pd.DataFrame,
    values: np.ndarray,
    cluster_sizes: Optional[np.ndarray],
    clustering_mode: str,
    cluster_weighting: str,
    n_families: int,
    samplers: Sequence[str],
    contrasts: Mapping[str, np.ndarray],
    alpha: float,
    bootstrap_draws: int,
    seed: int,
    multiplicity_policy: str = "NONE_SINGLE_PRIMARY",
) -> Dict[str, Any]:
    if multiplicity_policy not in VALID_H1_MULTIPLICITY_POLICIES:
        raise ConfirmatoryInferenceError(
            f"multiplicity_policy inválido: {multiplicity_policy!r}; "
            f"use {sorted(VALID_H1_MULTIPLICITY_POLICIES)}."
        )
    n_datasets = len(matrix)
    n_clusters = len(values)

    def _mean_and_se(vector: np.ndarray) -> tuple[float, float, np.ndarray]:
        if cluster_sizes is None:
            mean_val = float(vector.mean())
            se_val = float(vector.std(ddof=1) / np.sqrt(n_clusters))
            residuals = vector - mean_val
        else:
            total_weight = float(np.sum(cluster_sizes))
            mean_val = float(np.sum(vector) / total_weight)
            residuals = vector - cluster_sizes * mean_val
            se_val = float(
                np.sqrt((n_clusters / (n_clusters - 1)) * np.sum(residuals**2) / (total_weight**2))
            )
        return mean_val, se_val, residuals

    global_series = values.mean(axis=1)
    global_mean, global_se, _ = _mean_and_se(global_series)
    if global_se <= 0.0:
        raise ConfirmatoryInferenceError("La varianza global H1 es degenerada.")
    global_t = global_mean / global_se
    global_raw_p = float(2 * stats.t.sf(abs(global_t), n_clusters - 1))
    t_critical = float(stats.t.ppf(1 - alpha / 2, n_clusters - 1))
    confidence_level = float(1.0 - alpha)
    is_alpha_05 = bool(np.isclose(alpha, 0.05))
    global_ci = [global_mean - t_critical * global_se, global_mean + t_critical * global_se]

    per_sampler_results: Dict[str, Dict[str, Any]] = {}
    for idx, sampler_name in enumerate(samplers):
        s_mean, s_se, _ = _mean_and_se(values[:, idx])
        ds_vals = matrix.iloc[:, idx].to_numpy(dtype=float)
        q25, q75 = np.quantile(ds_vals, [0.25, 0.75])
        s_t = float(s_mean / s_se) if s_se > 0.0 else None
        s_p = float(2 * stats.t.sf(abs(s_t), n_clusters - 1)) if s_t is not None else 1.0
        s_ci = [float(s_mean - t_critical * s_se), float(s_mean + t_critical * s_se)]
        s_entry: Dict[str, Any] = {
            "estimate": float(s_mean),
            "standard_error": float(s_se),
            "std": float(np.std(ds_vals, ddof=1)),
            "median": float(np.median(ds_vals)),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min": float(np.min(ds_vals)),
            "max": float(np.max(ds_vals)),
            "n_positive": int(np.sum(ds_vals > 0.0)),
            "n_negative": int(np.sum(ds_vals < 0.0)),
            "n_zero": int(np.sum(ds_vals == 0.0)),
            "t_statistic": s_t,
            "degrees_of_freedom": n_clusters - 1,
            "raw_p": s_p,
            "confidence_level": confidence_level,
            "marginal_ci": s_ci,
            "n_datasets": n_datasets,
            "n_clusters": n_clusters,
            "role": "DESCRIPTIVE_SEPARATE_SAMPLER_DISTRIBUTION",
        }
        if is_alpha_05:
            s_entry["marginal_ci95"] = s_ci
        per_sampler_results[sampler_name] = s_entry

    sampler_raw_ps = np.array([per_sampler_results[s]["raw_p"] for s in samplers], dtype=float)
    sampler_holm_ps, _ = _holm_adjust(sampler_raw_ps)
    sampler_mult_family = f"PER_SAMPLER_MARGINAL_HOLM_{len(samplers)}"
    for idx, sampler_name in enumerate(samplers):
        hp = float(sampler_holm_ps[idx])
        per_sampler_results[sampler_name]["holm_p"] = hp
        per_sampler_results[sampler_name]["reject_holm"] = bool(hp <= alpha)
        per_sampler_results[sampler_name]["multiplicity_family"] = sampler_mult_family

    np_unit_values = (
        global_series
        if cluster_sizes is None
        else (global_series / cluster_sizes)
    )
    sensitivity_unit = (
        "cohort_family" if clustering_mode == "COHORT_FAMILY_CLUSTER" else "dataset"
    )
    positives = int(np.sum(np_unit_values > 0))
    negatives = int(np.sum(np_unit_values < 0))
    sign_n = positives + negatives
    sign_p = float(stats.binomtest(positives, sign_n, 0.5).pvalue) if sign_n else 1.0
    try:
        wilcoxon_p = float(stats.wilcoxon(np_unit_values, zero_method="wilcox").pvalue)
    except ValueError:
        wilcoxon_p = 1.0

    if multiplicity_policy == "NONE_SINGLE_PRIMARY":
        rng = np.random.default_rng(seed)
        q_low = alpha / 2.0
        q_high = 1.0 - alpha / 2.0
        chunk_size = 20_000
        boot_global_chunks: List[np.ndarray] = []
        boot_sampler_chunks: List[np.ndarray] = []
        remaining = int(bootstrap_draws)
        while remaining > 0:
            batch = min(chunk_size, remaining)
            counts = rng.multinomial(
                n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=batch
            )
            if cluster_sizes is None:
                boot_samplers = (counts @ values) / n_clusters
                boot_global = boot_samplers.mean(axis=1)
            else:
                boot_weights = counts @ cluster_sizes
                boot_samplers = (counts @ values) / boot_weights[:, None]
                boot_global = (counts @ global_series) / boot_weights
            boot_global_chunks.append(boot_global)
            boot_sampler_chunks.append(boot_samplers)
            remaining -= batch

        boot_global_all = np.concatenate(boot_global_chunks)
        boot_samplers_all = np.vstack(boot_sampler_chunks)
        global_boot_ci = [
            float(v) for v in np.quantile(boot_global_all, [q_low, q_high])
        ]
        for idx, sampler_name in enumerate(samplers):
            s_boot_ci = [
                float(v) for v in np.quantile(boot_samplers_all[:, idx], [q_low, q_high])
            ]
            per_sampler_results[sampler_name]["bootstrap_ci"] = s_boot_ci
            if is_alpha_05:
                per_sampler_results[sampler_name]["bootstrap_ci95"] = s_boot_ci

        global_result: Dict[str, Any] = {
            "estimate": global_mean,
            "standard_error": global_se,
            "t_statistic": float(global_t),
            "degrees_of_freedom": n_clusters - 1,
            "confidence_level": confidence_level,
            "marginal_ci": global_ci,
            "bootstrap_ci": global_boot_ci,
            "raw_p": global_raw_p,
            "reject": bool(global_raw_p <= alpha),
        }
        if is_alpha_05:
            global_result["marginal_ci95"] = global_ci
            global_result["bootstrap_ci95"] = global_boot_ci
        return {
            "status": "CANDIDATE_INFERENCE_NOT_SCIENTIFIC_APPROVAL",
            "experimental_unit": "dataset",
            "clustering_mode": clustering_mode,
            "cluster_weighting": cluster_weighting,
            "n_datasets": n_datasets,
            "n_clusters": n_clusters,
            "n_cohort_families": n_families,
            "sampler_order": list(samplers),
            "alpha_familywise": alpha,
            "multiplicity_policy": "NONE_SINGLE_PRIMARY",
            "bootstrap_method": "PAIRED_CLUSTER_PERCENTILE_BOOTSTRAP",
            "bootstrap_draws": int(bootstrap_draws),
            "valid_bootstrap_draws": int(bootstrap_draws),
            "degenerate_bootstrap_draws": 0,
            "bootstrap_seed": seed,
            "global": global_result,
            "per_sampler": per_sampler_results,
            "contrasts": {},
            "sampler_heterogeneity_confirmed": None,
            "max_t_complementary": None,
            "sensitivity": {
                "global_wilcoxon_p": wilcoxon_p,
                "global_exact_sign_p": sign_p,
                "unit": sensitivity_unit,
                "n_units": int(len(np_unit_values)),
                "role": "SENSITIVITY_ONLY_CANNOT_OVERRIDE_PRIMARY",
            },
            "practical_relevance": {
                "status": "NOT_ASSESSABLE",
                "threshold": None,
            },
            "dataset_ids": matrix.index.astype(str).tolist(),
        }

    contrast_matrix = np.vstack(list(contrasts.values()))
    contrast_values = values @ contrast_matrix.T
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=bootstrap_draws)

    if cluster_sizes is None:
        estimates = contrast_values.mean(axis=0)
        standard_errors = contrast_values.std(axis=0, ddof=1) / np.sqrt(n_clusters)
        if np.any(standard_errors <= 0):
            raise ConfirmatoryInferenceError("La varianza de un contraste H1 es degenerada.")
        centered = contrast_values - estimates
        bootstrap_means = counts @ centered / n_clusters
        bootstrap_second = counts @ (centered ** 2)
        bootstrap_variances = (bootstrap_second - n_clusters * bootstrap_means ** 2) / (
            n_clusters - 1
        )
        bootstrap_se = np.sqrt(np.maximum(bootstrap_variances, 0.0) / n_clusters)
    else:
        total_weight = float(np.sum(cluster_sizes))
        estimates = contrast_values.sum(axis=0) / total_weight
        residuals = contrast_values - cluster_sizes[:, None] * estimates[None, :]
        standard_errors = np.sqrt(
            (n_clusters / (n_clusters - 1))
            * np.sum(residuals ** 2, axis=0)
            / (total_weight ** 2)
        )
        if np.any(standard_errors <= 0):
            raise ConfirmatoryInferenceError("La varianza de un contraste H1 es degenerada.")
        boot_weights = counts @ cluster_sizes
        bootstrap_means = (counts @ residuals) / boot_weights[:, None]
        sum_r2 = counts @ (residuals ** 2)
        sum_mr = counts @ (cluster_sizes[:, None] * residuals)
        sum_m2 = (counts @ (cluster_sizes ** 2))[:, None]
        sse_b = np.maximum(
            0.0,
            sum_r2 - 2.0 * bootstrap_means * sum_mr + (bootstrap_means ** 2) * sum_m2,
        )
        bootstrap_se = np.sqrt(
            (n_clusters / (n_clusters - 1)) * sse_b / (boot_weights[:, None] ** 2)
        )

    observed_t = estimates / standard_errors
    # Sorteos con varianza degenerada (e.g. todos los pesos en un único clúster)
    # producen bootstrap_se cercano a cero por cancelación IEEE-754.
    degenerate_draw = bootstrap_se <= (1e-12 * standard_errors[None, :])
    if np.any(np.mean(degenerate_draw, axis=0) > 0.05):
        raise ConfirmatoryInferenceError(
            "Más del 5% de los sorteos bootstrap H1 tuvieron varianza cero por empates o pocos clústeres."
        )
    valid_mask = ~np.any(degenerate_draw, axis=1)
    n_valid_draws = int(np.sum(valid_mask))
    if n_valid_draws < 1:
        raise ConfirmatoryInferenceError("El bootstrap H1 no produjo sorteos no degenerados.")
    pivots = bootstrap_means[valid_mask] / bootstrap_se[valid_mask]
    if not np.isfinite(pivots).all():
        raise ConfirmatoryInferenceError("El bootstrap H1 produjo pivotes no finitos.")

    raw_contrast_p = (
        1 + (np.abs(pivots) >= np.abs(observed_t)[None, :]).sum(axis=0)
    ) / (n_valid_draws + 1)
    max_pivots = np.max(np.abs(pivots), axis=1)
    omnibus_p = float(
        (1 + np.sum(max_pivots >= np.max(np.abs(observed_t)))) / (n_valid_draws + 1)
    )
    max_critical = float(np.quantile(max_pivots, 1 - alpha, method="higher"))
    marginal_critical = np.quantile(
        np.abs(pivots), 1 - alpha, axis=0, method="higher"
    )

    raw_pvalues = np.concatenate([[global_raw_p], raw_contrast_p])
    adjusted_pvalues, _ = _holm_adjust(raw_pvalues)
    hypothesis_names = ["GLOBAL_ORDER_EFFECT", *contrasts]
    decisions = {
        name: {
            "raw_p": float(raw_pvalues[index]),
            "holm_p": float(adjusted_pvalues[index]),
            "reject": bool(adjusted_pvalues[index] <= alpha),
        }
        for index, name in enumerate(hypothesis_names)
    }
    contrast_results = {}
    for index, name in enumerate(contrasts):
        marginal_ci = [
            float(estimates[index] - marginal_critical[index] * standard_errors[index]),
            float(estimates[index] + marginal_critical[index] * standard_errors[index]),
        ]
        simultaneous_ci = [
            float(estimates[index] - max_critical * standard_errors[index]),
            float(estimates[index] + max_critical * standard_errors[index]),
        ]
        entry_dict: Dict[str, Any] = {
            "estimate": float(estimates[index]),
            "standard_error": float(standard_errors[index]),
            "confidence_level": confidence_level,
            "marginal_ci": marginal_ci,
            "max_t_simultaneous_ci": simultaneous_ci,
            **decisions[name],
        }
        if is_alpha_05:
            entry_dict["marginal_ci95"] = marginal_ci
            entry_dict["max_t_simultaneous_ci95"] = simultaneous_ci
        contrast_results[name] = entry_dict

    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0
    if cluster_sizes is None:
        boot_samplers_all = (counts @ values) / float(n_clusters)
        boot_global_all = boot_samplers_all.mean(axis=1)
    else:
        boot_samplers_all = (counts @ values) / boot_weights[:, None]
        boot_global_all = (counts @ global_series) / boot_weights
    global_boot_ci = [float(v) for v in np.quantile(boot_global_all, [q_low, q_high])]
    for idx, sampler_name in enumerate(samplers):
        s_boot_ci = [
            float(v) for v in np.quantile(boot_samplers_all[:, idx], [q_low, q_high])
        ]
        per_sampler_results[sampler_name]["bootstrap_ci"] = s_boot_ci
        if is_alpha_05:
            per_sampler_results[sampler_name]["bootstrap_ci95"] = s_boot_ci

    global_result = {
        "estimate": global_mean,
        "standard_error": global_se,
        "t_statistic": float(global_t),
        "degrees_of_freedom": n_clusters - 1,
        "confidence_level": confidence_level,
        "marginal_ci": global_ci,
        "bootstrap_ci": global_boot_ci,
        **decisions["GLOBAL_ORDER_EFFECT"],
    }
    if is_alpha_05:
        global_result["marginal_ci95"] = global_ci
        global_result["bootstrap_ci95"] = global_boot_ci
    return {
        "status": "CANDIDATE_INFERENCE_NOT_SCIENTIFIC_APPROVAL",
        "experimental_unit": "dataset",
        "clustering_mode": clustering_mode,
        "cluster_weighting": cluster_weighting,
        "n_datasets": n_datasets,
        "n_clusters": n_clusters,
        "n_cohort_families": n_families,
        "sampler_order": list(samplers),
        "alpha_familywise": alpha,
        "multiplicity_policy": "HOLM_FOUR_RAW_PVALUES",
        "bootstrap_method": "PAIRED_CLUSTER_PERCENTILE_BOOTSTRAP",
        "bootstrap_draws": bootstrap_draws,
        "valid_bootstrap_draws": n_valid_draws,
        "degenerate_bootstrap_draws": int(bootstrap_draws - n_valid_draws),
        "bootstrap_seed": seed,
        "global": global_result,
        "per_sampler": per_sampler_results,
        "contrasts": contrast_results,
        "sampler_heterogeneity_confirmed": any(
            result["reject"] for result in contrast_results.values()
        ),
        "max_t_complementary": {
            "role": "SECONDARY_COHERENCE_NOT_A_GATE",
            "omnibus_p": omnibus_p,
            "critical_value": max_critical,
        },
        "sensitivity": {
            "global_wilcoxon_p": wilcoxon_p,
            "global_exact_sign_p": sign_p,
            "unit": sensitivity_unit,
            "n_units": int(len(np_unit_values)),
            "role": "SENSITIVITY_ONLY_CANNOT_OVERRIDE_PRIMARY",
        },
        "practical_relevance": {
            "status": "NOT_ASSESSABLE",
            "threshold": None,
        },
        "dataset_ids": matrix.index.astype(str).tolist(),
    }


def run_h1_dataset_level_inference(
    sampler_effects: pd.DataFrame,
    *,
    alpha: float = 0.05,
    design_size: Optional[int] = None,
    samplers: Optional[Sequence[str]] = None,
    bootstrap_draws: int = 99_999,
    seed: int = 20_260_914,
    cluster_by_cohort_family: bool = False,
    cluster_weighting: str = "EQUAL_FAMILY",
    multiplicity_policy: str = "NONE_SINGLE_PRIMARY",
) -> Dict[str, Any]:
    """Run H1 dataset-level (or cohort-family-clustered) inference for flexible N >= 2.

    Supports both the Plan A three-sampler zero-attrition core (SMOTE, ROS, RUS)
    and the full four-sampler matrix (SMOTE, ADASYN, ROS, RUS). When ``design_size``
    is ``None`` (default), accepts any ``N >= H1_MIN_COMPLETE_DATASETS`` (2); pass
    an explicit integer ``design_size`` to enforce an exact dataset count.
    """
    if design_size is not None and (
        isinstance(design_size, bool)
        or not isinstance(design_size, int)
        or design_size < H1_MIN_COMPLETE_DATASETS
    ):
        raise ConfirmatoryInferenceError(
            f"design_size debe ser None o un entero >= {H1_MIN_COMPLETE_DATASETS}."
        )
    if not 0 < alpha < 0.5:
        raise ConfirmatoryInferenceError("alpha debe cumplir 0 < alpha < 0.5.")
    if bootstrap_draws < 999 or seed < 0:
        raise ConfirmatoryInferenceError("Bootstrap o semilla H1 inválidos.")

    if samplers is None:
        observed_samplers = (
            set(sampler_effects["sampler"].astype(str).str.upper())
            if "sampler" in sampler_effects.columns and not sampler_effects.empty
            else set()
        )
        expected_samplers: Sequence[str] = (
            H1_CORE_SAMPLERS if observed_samplers == set(H1_CORE_SAMPLERS) else H1_SAMPLERS
        )
    else:
        expected_samplers = tuple(str(s).upper() for s in samplers)

    contrasts_map = _build_sampler_contrasts(expected_samplers)

    matrix, values, cluster_sizes, clustering_mode, n_families = _prepare_sampler_matrix(
        sampler_effects,
        expected_samplers=expected_samplers,
        design_size=design_size,
        cluster_by_cohort_family=cluster_by_cohort_family,
        cluster_weighting=cluster_weighting,
    )
    report = _run_paired_bootstrap_inference(
        matrix=matrix,
        values=values,
        cluster_sizes=cluster_sizes,
        clustering_mode=clustering_mode,
        cluster_weighting=cluster_weighting,
        n_families=n_families,
        samplers=expected_samplers,
        contrasts=contrasts_map,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
        seed=seed,
        multiplicity_policy=multiplicity_policy,
    )
    if multiplicity_policy == "HOLM_FOUR_RAW_PVALUES":
        n_hyp = 1 + len(contrasts_map)
        if set(expected_samplers) == set(H1_CORE_SAMPLERS) and n_hyp == 3:
            report["multiplicity_policy"] = "HOLM_THREE_RAW_PVALUES"
        elif n_hyp == 4 and set(expected_samplers) == set(H1_SAMPLERS):
            report["multiplicity_policy"] = "HOLM_FOUR_RAW_PVALUES"
        else:
            report["multiplicity_policy"] = f"HOLM_{n_hyp}_RAW_PVALUES"
    if set(expected_samplers) == set(H1_CORE_SAMPLERS):
        report["analysis_samplers_scope"] = "CORE_ZERO_ATTRITION_THREE_SAMPLERS"
    elif set(expected_samplers) == set(H1_SAMPLERS):
        report["analysis_samplers_scope"] = "FULL_FOUR_SAMPLER_COMPLETE_CASE"
    else:
        report["analysis_samplers_scope"] = "CUSTOM_SAMPLER_SUBSET"
    return report


def run_conditional_adasyn_analysis(
    adasyn_effects: pd.DataFrame,
    *,
    total_eligible_datasets: Optional[int] = None,
    alpha: float = 0.05,
    bootstrap_draws: int = 9_999,
    seed: int = 20_260_914,
    cluster_by_cohort_family: bool = False,
    cluster_weighting: str = "EQUAL_FAMILY",
) -> Dict[str, Any]:
    """Evaluate ADASYN dataset-level order effects strictly on the geometrically applicable subset."""
    if not 0 < alpha < 0.5:
        raise ConfirmatoryInferenceError("alpha debe cumplir 0 < alpha < 0.5.")
    if bootstrap_draws < 999 or seed < 0:
        raise ConfirmatoryInferenceError("Bootstrap o semilla inválidos para análisis ADASYN.")
    if cluster_weighting not in VALID_CLUSTER_WEIGHTINGS:
        raise ConfirmatoryInferenceError(
            f"cluster_weighting inválido: {cluster_weighting!r}; use {sorted(VALID_CLUSTER_WEIGHTINGS)}."
        )
    if adasyn_effects is None or adasyn_effects.empty:
        return {
            "role": "CONDITIONAL_APPLICABLE_SUBSET_ONLY",
            "sampler": "ADASYN",
            "status": "INSUFFICIENT_APPLICABLE_DATASETS",
            "n_completed_adasyn": 0,
            "n_total_eligible": int(total_eligible_datasets) if total_eligible_datasets is not None else 0,
            "applicability_rate": (
                0.0 if total_eligible_datasets and total_eligible_datasets > 0 else None
            ),
        }
    required = {"dataset_id", "sampler", "Delta_AUPRC", "status", "experimental_unit"}
    missing = sorted(required.difference(adasyn_effects.columns))
    if missing:
        raise ConfirmatoryInferenceError(f"Columnas ADASYN ausentes: {missing}")

    frame = adasyn_effects.copy()
    frame["sampler"] = frame["sampler"].astype(str).str.upper()
    if set(frame["sampler"]) != {"ADASYN"}:
        raise ConfirmatoryInferenceError("run_conditional_adasyn_analysis sólo admite filas ADASYN.")
    if set(frame["status"].astype(str)) != {"SUCCESS"}:
        raise ConfirmatoryInferenceError("El análisis condicional ADASYN sólo admite datasets SUCCESS.")
    if set(frame["experimental_unit"].astype(str)) != {"dataset"}:
        raise ConfirmatoryInferenceError("La unidad inferencial ADASYN debe ser dataset.")
    if frame["dataset_id"].duplicated().any():
        raise ConfirmatoryInferenceError("Efectos ADASYN duplicados por dataset_id.")
    frame["dataset_id"] = frame["dataset_id"].astype(str).str.strip()
    frame = frame.sort_values("dataset_id").reset_index(drop=True)
    frame["Delta_AUPRC"] = pd.to_numeric(frame["Delta_AUPRC"], errors="coerce")
    vals = frame["Delta_AUPRC"].to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)) or np.any((vals < -1.0) | (vals > 1.0)):
        raise ConfirmatoryInferenceError("Delta_AUPRC ADASYN debe ser finito y pertenecer a [-1, 1].")

    n_completed = int(len(frame))
    n_total = int(total_eligible_datasets) if total_eligible_datasets is not None else n_completed
    app_rate = float(n_completed / n_total) if n_total > 0 else None
    if n_completed < H1_MIN_COMPLETE_DATASETS:
        return {
            "role": "CONDITIONAL_APPLICABLE_SUBSET_ONLY",
            "sampler": "ADASYN",
            "status": "INSUFFICIENT_APPLICABLE_DATASETS",
            "n_completed_adasyn": n_completed,
            "n_total_eligible": n_total,
            "applicability_rate": app_rate,
            "dataset_ids": frame["dataset_id"].tolist(),
        }

    clustering_mode = "INDEPENDENT_DATASETS"
    n_families = n_completed
    cluster_sizes: Optional[np.ndarray] = None
    unit_vals = vals
    if "cohort_family" in frame.columns:
        if (
            frame["cohort_family"].isna().any()
            or frame["cohort_family"].astype(str).str.strip().eq("").any()
        ):
            raise ConfirmatoryInferenceError("cohort_family no puede estar vacío en ADASYN.")
        frame["cohort_family"] = frame["cohort_family"].astype(str).str.strip()
        n_families = int(frame["cohort_family"].nunique())
        if n_families < n_completed and cluster_by_cohort_family:
            if n_families < 2:
                return {
                    "role": "CONDITIONAL_APPLICABLE_SUBSET_ONLY",
                    "sampler": "ADASYN",
                    "status": "INSUFFICIENT_APPLICABLE_DATASETS",
                    "n_completed_adasyn": n_completed,
                    "n_families": n_families,
                    "n_total_eligible": n_total,
                    "applicability_rate": app_rate,
                    "dataset_ids": frame["dataset_id"].tolist(),
                }
            clustering_mode = "COHORT_FAMILY_CLUSTER"
            grouped = frame.groupby("cohort_family", sort=True)["Delta_AUPRC"]
            if cluster_weighting == "EQUAL_FAMILY":
                unit_vals = grouped.mean().to_numpy(dtype=float)
            else:
                unit_vals = grouped.sum().to_numpy(dtype=float)
                cluster_sizes = grouped.size().to_numpy(dtype=float)

    n_clusters = len(unit_vals)
    if cluster_sizes is None:
        mean_val = float(np.mean(unit_vals))
        se_val = float(np.std(unit_vals, ddof=1) / np.sqrt(n_clusters))
    else:
        total_w = float(np.sum(cluster_sizes))
        mean_val = float(np.sum(unit_vals) / total_w)
        resid = unit_vals - cluster_sizes * mean_val
        se_val = float(np.sqrt((n_clusters / (n_clusters - 1)) * np.sum(resid**2) / (total_w**2)))

    t_stat = float(mean_val / se_val) if se_val > 0.0 else None
    raw_p = float(2.0 * stats.t.sf(abs(t_stat), n_clusters - 1)) if t_stat is not None else 1.0
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n_clusters - 1))
    marginal_ci = [float(mean_val - t_crit * se_val), float(mean_val + t_crit * se_val)]

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=int(bootstrap_draws))
    if cluster_sizes is None:
        boot_vals = (counts @ unit_vals) / float(n_clusters)
    else:
        boot_vals = (counts @ unit_vals) / (counts @ cluster_sizes)
    boot_ci = [float(v) for v in np.quantile(boot_vals, [alpha / 2.0, 1.0 - alpha / 2.0])]

    np_vals = unit_vals if cluster_sizes is None else (unit_vals / cluster_sizes)
    pos = int(np.sum(np_vals > 0.0))
    neg = int(np.sum(np_vals < 0.0))
    sign_p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
    nonzero_vals = np_vals[np.abs(np_vals) > 0.0]
    if len(nonzero_vals) == 0:
        wilcoxon_p: Optional[float] = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                w_res = stats.wilcoxon(nonzero_vals, zero_method="wilcox")
            p_raw = float(w_res.pvalue)
            wilcoxon_p = p_raw if np.isfinite(p_raw) else None
        except ValueError:
            wilcoxon_p = 1.0

    return {
        "role": "CONDITIONAL_APPLICABLE_SUBSET_ONLY",
        "sampler": "ADASYN",
        "status": "EVALUATED",
        "clustering_mode": clustering_mode,
        "cluster_weighting": cluster_weighting,
        "n_completed_adasyn": n_completed,
        "n_clusters": int(n_clusters),
        "n_cohort_families": int(n_families),
        "n_total_eligible": n_total,
        "applicability_rate": app_rate,
        "estimate": mean_val,
        "standard_error": se_val,
        "median": float(np.median(vals)),
        "iqr": float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)),
        "t_statistic": t_stat,
        "degrees_of_freedom": int(n_clusters - 1),
        "raw_p": raw_p,
        "alpha": float(alpha),
        "marginal_ci": marginal_ci,
        "marginal_ci95": marginal_ci if np.isclose(alpha, 0.05) else None,
        "bootstrap_ci": boot_ci,
        "bootstrap_ci95": boot_ci if np.isclose(alpha, 0.05) else None,
        "wilcoxon_p": wilcoxon_p,
        "exact_sign_p": sign_p,
        "dataset_ids": frame["dataset_id"].tolist(),
    }


def run_h1_three_sampler_sensitivity(
    sampler_effects: pd.DataFrame,
    *,
    alpha: float = 0.05,
    design_size: Optional[int] = None,
    bootstrap_draws: int = 99_999,
    seed: int = 20_260_914,
    cluster_by_cohort_family: bool = False,
    cluster_weighting: str = "EQUAL_FAMILY",
    multiplicity_policy: str = "NONE_SINGLE_PRIMARY",
) -> Dict[str, Any]:
    """Labeled three-sampler (SMOTE, ROS, RUS) sensitivity mode without ADASYN."""
    if not 0 < alpha < 0.5:
        raise ConfirmatoryInferenceError("alpha debe cumplir 0 < alpha < 0.5.")
    if bootstrap_draws < 999 or seed < 0:
        raise ConfirmatoryInferenceError("Bootstrap o semilla H1 inválidos.")
    filtered = sampler_effects.copy()
    if "sampler" in filtered.columns:
        filtered = filtered.loc[
            filtered["sampler"].astype(str).str.upper().isin(H1_SENSITIVITY_THREE_SAMPLERS)
        ].copy()
    matrix, values, cluster_sizes, clustering_mode, n_families = _prepare_sampler_matrix(
        filtered,
        expected_samplers=H1_SENSITIVITY_THREE_SAMPLERS,
        design_size=design_size,
        cluster_by_cohort_family=cluster_by_cohort_family,
        cluster_weighting=cluster_weighting,
    )
    report = _run_paired_bootstrap_inference(
        matrix=matrix,
        values=values,
        cluster_sizes=cluster_sizes,
        clustering_mode=clustering_mode,
        cluster_weighting=cluster_weighting,
        n_families=n_families,
        samplers=H1_SENSITIVITY_THREE_SAMPLERS,
        contrasts=H1_SENSITIVITY_THREE_SAMPLER_CONTRASTS,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
        seed=seed,
        multiplicity_policy=multiplicity_policy,
    )
    report["status"] = "SENSITIVITY_ONLY_THREE_SAMPLERS_NON_CONFIRMATORY"
    report["role"] = "LABELED_SENSITIVITY_ONLY_CANNOT_OVERRIDE_PRIMARY_H1"
    report["multiplicity_policy"] = (
        "HOLM_THREE_RAW_PVALUES"
        if multiplicity_policy == "HOLM_FOUR_RAW_PVALUES"
        else "NONE_SINGLE_PRIMARY"
    )
    return report


def load_dataset_effects_from_summaries(summary_paths: Sequence[str]) -> pd.DataFrame:
    """Deprecated compatibility loader: emit H1 144-context schema rows from summaries."""
    warnings.warn(
        "load_dataset_effects_from_summaries está deprecada; use load_h1_provenance() "
        "para efectos autenticados de 144 contextos.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not summary_paths:
        raise ConfirmatoryInferenceError("No se proporcionaron resúmenes de datasets.")
    rows = []
    shared_signature: Dict[str, Any] = {}
    signature_fields = (
        "configuration_sha256",
        "manifest_sha256",
        "design",
        "source_revision",
    )
    for raw_path in summary_paths:
        path = Path(raw_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfirmatoryInferenceError(f"Resumen ilegible: {path}") from exc
        required = {
            "dataset_id", "study_phase", "cohort_family", "sampler", "selector", "k",
            "classifier", "Delta_AUPRC", "run_status", *signature_fields,
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise ConfirmatoryInferenceError(f"{path}: campos de resumen ausentes: {missing}")
        if payload["run_status"] != "SUCCESS":
            raise ConfirmatoryInferenceError(f"{path}: no representa un dataset exitoso.")
        cal_sig = payload.get("calibration_mode", payload.get("calibrator"))
        if not isinstance(cal_sig, str) or not cal_sig.strip():
            raise ConfirmatoryInferenceError(
                f"{path}: campos de resumen ausentes: ['calibration_mode']"
            )
        config_id = payload.get("config_id")
        if not isinstance(config_id, str) or not config_id:
            raise ConfirmatoryInferenceError(f"{path}: config_id ausente.")
        success_marker = path.parent.parent / "logs" / f"status_{config_id}.SUCCESS.json"
        try:
            marker = json.loads(success_marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfirmatoryInferenceError(
                f"{path}: falta marcador SUCCESS terminal y legible."
            ) from exc
        actual_summary_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            marker.get("run_status") != "SUCCESS"
            or marker.get("summary_sha256") != actual_summary_hash
            or Path(str(marker.get("summary_path", ""))).resolve() != path.resolve()
        ):
            raise ConfirmatoryInferenceError(
                f"{path}: el marcador SUCCESS no autentica exactamente el resumen."
            )
        signature = {
            **{field: payload[field] for field in signature_fields},
            "calibration": str(cal_sig),
        }
        if not shared_signature:
            shared_signature = signature
        elif signature != shared_signature:
            raise ConfirmatoryInferenceError(
                f"{path}: mezcla una definición experimental incompatible."
            )
        rows.append(
            {
                "dataset_id": str(payload["dataset_id"]),
                "phase": str(payload["study_phase"]),
                "cohort_family": str(payload["cohort_family"]),
                "sampler": str(payload["sampler"]).upper(),
                "selector": str(payload["selector"]).upper(),
                "k": int(payload["k"]),
                "classifier": str(payload["classifier"]).upper(),
                "Delta_AUPRC": payload["Delta_AUPRC"],
                "status": "SUCCESS",
                "experimental_unit": "dataset",
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["experiment_signature"] = shared_signature
    return frame


def run_dataset_level_tost(
    effects: pd.DataFrame,
    margin: float,
    alpha: float,
    design_size: Optional[int] = None,
    failed_dataset_policy: str = "FAIL_ANALYSIS",
) -> Dict[str, Any]:
    """Run t-TOST on one independent Delta_AUPRC per eligible dataset (flexible N >= 2)."""
    required = {"dataset_id", "phase", "cohort_family", "Delta_AUPRC", "status"}
    missing = sorted(required.difference(effects.columns))
    if missing:
        raise ConfirmatoryInferenceError(f"Columnas de efectos ausentes: {missing}")
    if design_size is not None and (
        isinstance(design_size, bool)
        or not isinstance(design_size, int)
        or design_size < H1_MIN_COMPLETE_DATASETS
    ):
        raise ConfirmatoryInferenceError(
            f"design_size debe ser None o un entero >= {H1_MIN_COMPLETE_DATASETS}."
        )
    if effects["dataset_id"].duplicated().any():
        duplicated = sorted(effects.loc[effects["dataset_id"].duplicated(False), "dataset_id"].unique())
        raise ConfirmatoryInferenceError(
            f"Pseudorreplicación: se recibió más de un efecto para datasets {duplicated}."
        )
    failed = effects.loc[effects["status"] != "SUCCESS", "dataset_id"].tolist()
    if failed and failed_dataset_policy == "FAIL_ANALYSIS":
        raise ConfirmatoryInferenceError(f"Datasets fallidos impiden TOST: {failed}")
    if failed_dataset_policy != "FAIL_ANALYSIS":
        raise ConfirmatoryInferenceError("La política de datasets fallidos no está autorizada.")
    valid = effects.loc[effects["status"] == "SUCCESS"].copy()
    if valid["dataset_id"].astype(str).str.strip().eq("").any():
        raise ConfirmatoryInferenceError("dataset_id no puede estar vacío.")
    if valid["cohort_family"].astype(str).str.strip().eq("").any():
        raise ConfirmatoryInferenceError("cohort_family no puede estar vacío.")
    if valid["cohort_family"].astype(str).str.strip().nunique() < len(valid):
        raise ConfirmatoryInferenceError(
            "TOST i.i.d. requiere cohort_family únicas por dataset; hay familias repetidas."
        )
    if "experimental_unit" in valid.columns and set(valid["experimental_unit"]) != {"dataset"}:
        raise ConfirmatoryInferenceError("La tabla contiene unidades distintas de dataset.")
    if design_size is not None and len(valid) != design_size:
        raise ConfirmatoryInferenceError(
            f"TOST requiere exactamente {design_size} efectos independientes; recibió {len(valid)}."
        )
    if len(valid) < H1_MIN_COMPLETE_DATASETS:
        raise ConfirmatoryInferenceError(
            f"TOST requiere al menos {H1_MIN_COMPLETE_DATASETS} efectos independientes; recibió {len(valid)}."
        )
    phase_counts = valid["phase"].value_counts().to_dict()
    if not set(phase_counts).issubset({"confirmatory", "pilot_rerun"}):
        raise ConfirmatoryInferenceError(
            f"TOST requiere datasets confirmatorios/reusables elegibles; recibió {sorted(phase_counts)}."
        )
    deltas = pd.to_numeric(valid["Delta_AUPRC"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(deltas)):
        raise ConfirmatoryInferenceError("Delta_AUPRC contiene valores no finitos.")
    if np.any((deltas < -1.0) | (deltas > 1.0)):
        raise ConfirmatoryInferenceError("Delta_AUPRC debe pertenecer a [-1, 1].")
    result = perform_tost_equivalence(deltas.tolist(), margin=margin, alpha=alpha)
    result.update(
        {
            "experimental_unit": "dataset",
            "dataset_ids": valid["dataset_id"].tolist(),
            "phase_counts": phase_counts,
            "descriptive_only_fields": ["std_delta"],
            "failed_datasets": failed,
            "exclusion_policy": failed_dataset_policy,
        }
    )
    return result


def fit_prespecified_mixed_model(
    effects: pd.DataFrame,
    specification: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit only an approved model and fail closed on dependency or diagnostics."""
    if specification.get("scientific_approval") != "APPROVED":
        raise MixedModelFitError("La especificación del modelo mixto no tiene aprobación científica.")
    for field in ("convergence_failure_policy", "singularity_policy", "warning_policy"):
        if specification.get(field) != "FAIL_ANALYSIS":
            raise MixedModelFitError(f"{field} debe ser FAIL_ANALYSIS.")
    if specification.get("estimation_method") != "REML_LBFGS":
        raise MixedModelFitError("estimation_method debe ser REML_LBFGS.")
    variance_threshold = specification.get("variance_threshold")
    if (
        isinstance(variance_threshold, bool)
        or not isinstance(variance_threshold, (int, float))
        or float(variance_threshold) <= 0
    ):
        raise MixedModelFitError("variance_threshold debe ser positivo y prespecificado.")
    variance_threshold = float(variance_threshold)
    formula = specification.get("formula")
    group_column = specification.get("group_column")
    dataset_column = specification.get("dataset_id_column")
    dataset_random_effect_policy = specification.get("dataset_random_effect_policy")
    if not all(isinstance(value, str) and value for value in (formula, group_column, dataset_column)):
        raise MixedModelFitError("Faltan fórmula o columnas prespecificadas.")
    if dataset_random_effect_policy not in {"NONE", "VARIANCE_COMPONENT"}:
        raise MixedModelFitError("dataset_random_effect_policy no está aprobado.")
    if dataset_random_effect_policy == "VARIANCE_COMPONENT":
        justification = specification.get("dataset_variance_component_justification")
        if not isinstance(justification, str) or not justification.strip() or justification == "PENDING":
            raise MixedModelFitError("El componente de dataset carece de justificación aprobada.")
    if not re.match(r"^\s*Delta_AUPRC\s*~", formula):
        raise MixedModelFitError("El modelo pareado debe tener Delta_AUPRC como respuesta.")
    if re.search(r"\broute\b", formula, flags=re.IGNORECASE):
        raise MixedModelFitError("El modelo de Delta no puede incluir route.")
    required_columns = {
        group_column, dataset_column, "Delta_AUPRC", "status", "phase", "experimental_unit"
    }
    missing = sorted(required_columns.difference(effects.columns))
    if missing:
        raise MixedModelFitError(f"Columnas requeridas por el modelo ausentes: {missing}")
    failed = effects.loc[effects["status"] != "SUCCESS"]
    if not failed.empty:
        raise MixedModelFitError(
            f"El modelo no admite filas fallidas/excluidas: {failed.index.tolist()}."
        )
    model_data = effects.copy()
    if set(model_data["experimental_unit"].astype(str)) != {"dataset"}:
        raise MixedModelFitError("El modelo mixto sólo admite efectos con unidad dataset.")
    invalid_phases = sorted(
        set(model_data["phase"].astype(str)).difference({"confirmatory", "pilot_rerun"})
    )
    if invalid_phases:
        raise MixedModelFitError(
            f"El modelo mixto no admite smoke/synthetic phases: {invalid_phases}."
        )
    model_data["Delta_AUPRC"] = pd.to_numeric(
        model_data["Delta_AUPRC"], errors="coerce"
    )
    if (
        model_data[list(required_columns)].isna().any().any()
        or not np.all(np.isfinite(model_data["Delta_AUPRC"].to_numpy(dtype=float)))
    ):
        raise MixedModelFitError("El modelo contiene valores ausentes o no finitos.")
    if model_data[group_column].nunique() < 2 or model_data[dataset_column].nunique() < 2:
        raise MixedModelFitError("Se requieren al menos dos familias y dos datasets.")
    if dataset_random_effect_policy == "VARIANCE_COMPONENT":
        datasets_per_family = model_data.groupby(group_column)[dataset_column].nunique()
        if int(datasets_per_family.max()) < 2:
            raise MixedModelFitError(
                "dataset_random_effect_policy='VARIANCE_COMPONENT' no es identificable "
                "cuando cada cohort_family contiene un único dataset_id."
            )
    if (
        dataset_random_effect_policy == "VARIANCE_COMPONENT"
        and int(model_data.groupby(dataset_column).size().max()) < 2
    ):
        raise MixedModelFitError(
            "El componente aleatorio de dataset requiere mediciones repetidas por dataset."
        )
    try:
        import statsmodels.formula.api as smf
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
    except ImportError as exc:
        raise MixedModelFitError(
            "statsmodels no está instalado; no se sustituirá el modelo mixto por otro análisis."
        ) from exc
    variance_components = (
        {"dataset": f"0 + C({dataset_column})"}
        if dataset_random_effect_policy == "VARIANCE_COMPONENT"
        else None
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = smf.mixedlm(
                formula, model_data, groups=model_data[group_column], re_formula="1",
                vc_formula=variance_components,
            )
            design_matrix = np.asarray(model.exog, dtype=float)
            if np.linalg.matrix_rank(design_matrix) < design_matrix.shape[1]:
                raise MixedModelFitError("La matriz de efectos fijos no tiene rango completo.")
            result = model.fit(reml=True, method="lbfgs")
        except MixedModelFitError:
            raise
        except Exception as exc:
            raise MixedModelFitError("El ajuste del modelo mixto falló.") from exc
    unscaled_boundary_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, ConvergenceWarning)
        and str(w.message).strip() == _STATSMODELS_UNSCALED_BOUNDARY_WARNING
    ]
    blocking_warnings = [
        w
        for w in caught
        if not (
            issubclass(w.category, ConvergenceWarning)
            and str(w.message).strip() == _STATSMODELS_UNSCALED_BOUNDARY_WARNING
        )
    ]
    blocking_convergence_warnings = [
        str(w.message)
        for w in blocking_warnings
        if issubclass(w.category, ConvergenceWarning)
    ]
    if not bool(getattr(result, "converged", False)) or blocking_convergence_warnings:
        raise MixedModelFitError(
            f"Modelo mixto no convergente: {blocking_convergence_warnings or ['converged=False']}"
        )
    if blocking_warnings:
        raise MixedModelFitError(
            f"El modelo mixto emitió warnings bajo warning_policy=FAIL_ANALYSIS: "
            f"{[str(w.message) for w in blocking_warnings]}"
        )
    covariance = np.atleast_2d(np.asarray(result.cov_re, dtype=float))
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.all(np.isfinite(eigenvalues)) or float(np.min(eigenvalues)) <= variance_threshold:
        raise MixedModelFitError("Modelo mixto singular o con covarianza aleatoria degenerada.")
    variance_components_result = np.asarray(getattr(result, "vcomp", []), dtype=float)
    if dataset_random_effect_policy == "VARIANCE_COMPONENT" and not variance_components_result.size:
        raise MixedModelFitError("El modelo no devolvió el componente de varianza de dataset requerido.")
    if variance_components_result.size and (
        not np.all(np.isfinite(variance_components_result))
        or np.any(variance_components_result <= variance_threshold)
    ):
        raise MixedModelFitError("Modelo mixto singular en el componente de dataset.")
    confidence = result.conf_int()
    parameter_values = np.asarray(result.params, dtype=float)
    if not np.all(np.isfinite(parameter_values)) or not np.all(
        np.isfinite(np.asarray(confidence, dtype=float))
    ):
        raise MixedModelFitError("El modelo produjo parámetros o intervalos no finitos.")
    return {
        "formula": formula,
        "group_column": group_column,
        "dataset_id_column": dataset_column,
        "dataset_random_effect_policy": dataset_random_effect_policy,
        "dataset_variance_component_justification": specification.get(
            "dataset_variance_component_justification"
        ),
        "converged": True,
        "singular": False,
        "n_observations": int(result.nobs),
        "n_cohort_families": int(model_data[group_column].nunique()),
        "n_datasets": int(model_data[dataset_column].nunique()),
        "fit_method": "REML-LBFGS",
        "convergence_failure_policy": "FAIL_ANALYSIS",
        "singularity_policy": "FAIL_ANALYSIS",
        "warning_policy": "FAIL_ANALYSIS",
        "variance_threshold": variance_threshold,
        "random_effect_covariance_eigenvalues": [float(value) for value in eigenvalues],
        "dataset_variance_components": [float(value) for value in variance_components_result],
        "parameters": {str(k): float(v) for k, v in result.params.items()},
        "confidence_intervals": {
            str(index): [float(row.iloc[0]), float(row.iloc[1])]
            for index, row in confidence.iterrows()
        },
        "warnings": [str(w.message) for w in blocking_warnings],
        "boundary_warnings_verified_above_threshold": unscaled_boundary_warnings,
    }


def evaluate_completion_bias(
    observed_estimate: float,
    reference_estimate: float,
    empirical_se: float,
    *,
    scenario: str = "regular",
    regular_maximum: float = 0.10,
    adverse_maximum: float = 0.20,
    strict: bool = False,
) -> Dict[str, Any]:
    """Evaluate completion bias against |bias| / empirical_se policy limits."""
    obs = float(observed_estimate)
    ref = float(reference_estimate)
    se = float(empirical_se)
    if not (np.isfinite(obs) and np.isfinite(ref) and np.isfinite(se)) or se <= 0.0:
        raise ConfirmatoryInferenceError(
            "observed_estimate y reference_estimate deben ser finitos y empirical_se > 0."
        )
    scenario_norm = str(scenario).strip().lower()
    if scenario_norm not in {"regular", "adverse"}:
        raise ConfirmatoryInferenceError("scenario debe ser 'regular' o 'adverse'.")
    if not (np.isfinite(regular_maximum) and regular_maximum > 0.0) or not (
        np.isfinite(adverse_maximum) and adverse_maximum >= regular_maximum
    ):
        raise ConfirmatoryInferenceError("Límites de completion_bias_policy inválidos.")
    limit = float(regular_maximum if scenario_norm == "regular" else adverse_maximum)
    abs_bias = abs(obs - ref)
    ratio = abs_bias / se
    compliant = bool(ratio <= limit)
    action = "PASS" if compliant else "BLOCK_AND_REDESIGN_BEFORE_FREEZE"
    if strict and not compliant:
        raise ConfirmatoryInferenceError(
            f"Completion bias {ratio:.4f} excede el límite {scenario_norm} ({limit:.4f}): {action}."
        )
    return {
        "metric": "ABSOLUTE_BIAS_OVER_EMPIRICAL_STANDARD_ERROR",
        "scenario": scenario_norm,
        "observed_estimate": obs,
        "reference_estimate": ref,
        "absolute_bias": abs_bias,
        "empirical_se": se,
        "bias_over_se": ratio,
        "maximum_allowed": limit,
        "compliant": compliant,
        "action": action,
    }


def _compute_group_smd(
    completed_vals: np.ndarray,
    excluded_vals: np.ndarray,
) -> Dict[str, Any]:
    comp_mean = float(np.mean(completed_vals))
    excl_mean = float(np.mean(excluded_vals))
    comp_sd = float(np.std(completed_vals, ddof=1)) if len(completed_vals) >= 2 else 0.0
    excl_sd = float(np.std(excluded_vals, ddof=1)) if len(excluded_vals) >= 2 else 0.0
    if len(completed_vals) >= 2 and len(excluded_vals) >= 2:
        pooled_sd = float(np.sqrt((comp_sd**2 + excl_sd**2) / 2.0))
    elif len(completed_vals) >= 2:
        pooled_sd = comp_sd
    elif len(excluded_vals) >= 2:
        pooled_sd = excl_sd
    else:
        pooled_sd = 0.0
    diff = excl_mean - comp_mean
    if pooled_sd > 0.0:
        smd = float(abs(diff) / pooled_sd)
    elif abs(diff) <= 1e-15:
        smd = 0.0
    else:
        smd = float("inf")
    return {
        "n_completed": int(len(completed_vals)),
        "n_excluded": int(len(excluded_vals)),
        "completed_mean": comp_mean,
        "completed_sd": comp_sd,
        "excluded_mean": excl_mean,
        "excluded_sd": excl_sd,
        "smd": smd,
    }


def audit_observed_dataset_attrition(
    dataset_metadata: pd.DataFrame,
    completed_dataset_ids: Sequence[str],
    excluded_dataset_ids: Sequence[str],
    *,
    failure_records: Optional[pd.DataFrame] = None,
    baseline_auprc: Optional[Mapping[str, float]] = None,
    covariates: Sequence[str] = ("n_samples", "p_over_n", "imbalance_ratio"),
    smd_alert_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Audit observed covariate and baseline-AUPRC SMD between completed and excluded datasets."""
    if "dataset_id" not in dataset_metadata.columns:
        raise ConfirmatoryInferenceError("dataset_metadata requiere la columna 'dataset_id'.")
    if dataset_metadata["dataset_id"].duplicated().any():
        raise ConfirmatoryInferenceError("dataset_metadata contiene dataset_id duplicados.")
    comp_ids = [str(ds).strip() for ds in completed_dataset_ids]
    excl_ids = [str(ds).strip() for ds in excluded_dataset_ids]
    if not comp_ids:
        raise ConfirmatoryInferenceError("completed_dataset_ids no puede estar vacío.")
    if len(set(comp_ids)) != len(comp_ids) or len(set(excl_ids)) != len(excl_ids):
        raise ConfirmatoryInferenceError("Los listados de datasets completados/excluidos contienen duplicados.")
    overlap = set(comp_ids).intersection(excl_ids)
    if overlap:
        raise ConfirmatoryInferenceError(f"Datasets presentes simultáneamente en completados y excluidos: {sorted(overlap)}")
    if isinstance(smd_alert_threshold, bool) or not np.isfinite(float(smd_alert_threshold)) or float(smd_alert_threshold) <= 0.0:
        raise ConfirmatoryInferenceError("smd_alert_threshold debe ser positivo y finito.")

    indexed = dataset_metadata.copy()
    indexed["dataset_id"] = indexed["dataset_id"].astype(str).str.strip()
    indexed = indexed.set_index("dataset_id")
    missing_ids = sorted(set(comp_ids + excl_ids).difference(indexed.index))
    if missing_ids:
        raise ConfirmatoryInferenceError(f"Datasets ausentes en dataset_metadata: {missing_ids}")

    failure_summary: Dict[str, Dict[str, int]] = {}
    if failure_records is not None and not failure_records.empty:
        for col in ("sampler", "k", "route", "failure_stage", "failure_type"):
            if col in failure_records.columns:
                counts = failure_records[col].astype(str).value_counts().to_dict()
                failure_summary[col] = {str(k_v): int(v) for k_v, v in sorted(counts.items())}

    sampler_failures = failure_summary.get("sampler", {})
    total_sampler_failures = int(sum(sampler_failures.values()))
    adasyn_failures = int(
        sum(
            cnt
            for name, cnt in sampler_failures.items()
            if str(name).strip().upper() == "ADASYN"
        )
    )
    adasyn_share = (
        float(adasyn_failures / total_sampler_failures)
        if total_sampler_failures > 0
        else None
    )

    if not excl_ids:
        return {
            "role": "DIAGNOSTIC_ATTRITION_AUDIT_NO_IMPUTATION",
            "status": "NO_ATTRITION_OBSERVED",
            "n_completed": len(comp_ids),
            "n_excluded": 0,
            "smd_alert_threshold": float(smd_alert_threshold),
            "covariate_smd": {},
            "baseline_auprc_smd": None,
            "failure_breakdown": failure_summary,
            "mnar_risk_flagged": False,
            "adasyn_contingency": {
                "role": "PRE_SPECIFIED_CONTINGENCY_TRIGGER_NON_CONFIRMATORY",
                "triggered": False,
                "recommended_action": "NO_CONTINGENCY_REQUIRED",
                "adasyn_failure_count": adasyn_failures,
                "total_sampler_failures": total_sampler_failures,
                "adasyn_failure_share": adasyn_share,
            },
        }

    covariate_smd: Dict[str, Dict[str, Any]] = {}
    flagged = False
    for cov in covariates:
        col_name = cov
        if col_name not in indexed.columns and col_name == "p_over_n" and "p_over_n_ratio" in indexed.columns:
            col_name = "p_over_n_ratio"
        if col_name not in indexed.columns:
            raise ConfirmatoryInferenceError(f"Covariable de atrición ausente en metadata: {cov}")
        comp_series = pd.to_numeric(indexed.loc[comp_ids, col_name], errors="coerce")
        excl_series = pd.to_numeric(indexed.loc[excl_ids, col_name], errors="coerce")
        if comp_series.isna().any() or excl_series.isna().any():
            raise ConfirmatoryInferenceError(f"La covariable {col_name} contiene valores no numéricos.")
        stats_dict = _compute_group_smd(
            comp_series.to_numpy(dtype=float), excl_series.to_numpy(dtype=float)
        )
        smd_val = stats_dict["smd"]
        exceeds = bool(math.isinf(smd_val) or abs(smd_val) >= float(smd_alert_threshold))
        stats_dict["exceeds_threshold"] = exceeds
        flagged = flagged or exceeds
        covariate_smd[str(cov)] = stats_dict

    baseline_smd: Optional[Dict[str, Any]] = None
    if baseline_auprc is not None:
        comp_base = [
            float(baseline_auprc[ds])
            for ds in comp_ids
            if ds in baseline_auprc and np.isfinite(float(baseline_auprc[ds]))
        ]
        excl_base = [
            float(baseline_auprc[ds])
            for ds in excl_ids
            if ds in baseline_auprc and np.isfinite(float(baseline_auprc[ds]))
        ]
        if comp_base and excl_base:
            baseline_smd = _compute_group_smd(
                np.asarray(comp_base, dtype=float), np.asarray(excl_base, dtype=float)
            )
            exceeds = bool(
                math.isinf(baseline_smd["smd"])
                or abs(baseline_smd["smd"]) >= float(smd_alert_threshold)
            )
            baseline_smd["exceeds_threshold"] = exceeds
            flagged = flagged or exceeds

    adasyn_triggered = bool(flagged and adasyn_failures > 0)
    recommended_action = (
        "RUN_H1_THREE_SAMPLER_SENSITIVITY_WITHOUT_ADASYN"
        if adasyn_triggered
        else (
            "INSPECT_NON_ADASYN_MNAR_ATTRITION"
            if flagged
            else "NO_CONTINGENCY_REQUIRED"
        )
    )

    return {
        "role": "DIAGNOSTIC_ATTRITION_AUDIT_NO_IMPUTATION",
        "status": "MNAR_ATTRITION_RISK_DETECTED" if flagged else "ATTRITION_WITHIN_THRESHOLD",
        "n_completed": len(comp_ids),
        "n_excluded": len(excl_ids),
        "completed_dataset_ids": comp_ids,
        "excluded_dataset_ids": excl_ids,
        "smd_alert_threshold": float(smd_alert_threshold),
        "covariate_smd": covariate_smd,
        "baseline_auprc_smd": baseline_smd,
        "failure_breakdown": failure_summary,
        "mnar_risk_flagged": bool(flagged),
        "adasyn_contingency": {
            "role": "PRE_SPECIFIED_CONTINGENCY_TRIGGER_NON_CONFIRMATORY",
            "triggered": adasyn_triggered,
            "recommended_action": recommended_action,
            "adasyn_failure_count": adasyn_failures,
            "total_sampler_failures": total_sampler_failures,
            "adasyn_failure_share": adasyn_share,
        },
    }


def audit_effective_k_asymmetry(
    traces_df: pd.DataFrame,
    *,
    max_allowed_abs_mean_delta: float = 0.0,
) -> Dict[str, Any]:
    """Audit E2 vs E1 effective selected feature count asymmetry and penalized convergence."""
    if (
        isinstance(max_allowed_abs_mean_delta, bool)
        or not isinstance(max_allowed_abs_mean_delta, (int, float))
        or not math.isfinite(float(max_allowed_abs_mean_delta))
        or float(max_allowed_abs_mean_delta) < 0.0
    ):
        raise ConfirmatoryInferenceError(
            "max_allowed_abs_mean_delta debe ser un número finito >= 0."
        )
    max_allowed = float(max_allowed_abs_mean_delta)
    required = {"selector", "sampler", "k", "effective_k_e1", "effective_k_e2"}
    missing = sorted(required.difference(traces_df.columns))
    if missing:
        raise ConfirmatoryInferenceError(
            f"Faltan columnas requeridas para auditar effective_k: {missing}"
        )
    frame = traces_df.copy()
    if "bundle_status" in frame.columns:
        frame = frame.loc[frame["bundle_status"].astype(str) == "SUCCESS"].copy()
    if frame.empty:
        return {
            "status": "NO_SUCCESSFUL_TRACES",
            "n_folds": 0,
            "by_cell": [],
            "by_selector_sampler": [],
            "max_abs_mean_delta_effective_k": 0.0,
            "max_abs_fold_delta_effective_k": 0.0,
            "overall_truncation_rate_e1": 0.0,
            "overall_truncation_rate_e2": 0.0,
            "max_allowed_abs_mean_delta": max_allowed,
            "asymmetry_violation_detected": False,
            "parity_pass": True,
        }

    frame["selector"] = frame["selector"].astype(str).str.upper()
    frame["sampler"] = frame["sampler"].astype(str).str.upper()
    frame["k"] = pd.to_numeric(frame["k"], errors="coerce")
    frame["effective_k_e1"] = pd.to_numeric(frame["effective_k_e1"], errors="coerce")
    frame["effective_k_e2"] = pd.to_numeric(frame["effective_k_e2"], errors="coerce")
    if (
        frame[["k", "effective_k_e1", "effective_k_e2"]].isna().any().any()
        or not np.all(
            np.isfinite(frame[["k", "effective_k_e1", "effective_k_e2"]].to_numpy(dtype=float))
        )
    ):
        raise ConfirmatoryInferenceError(
            "traces_df contiene valores inválidos en k / effective_k_e1 / effective_k_e2."
        )
    frame["delta_effective_k"] = frame["effective_k_e2"] - frame["effective_k_e1"]
    frame["truncated_e1"] = frame["effective_k_e1"] < frame["k"]
    frame["truncated_e2"] = frame["effective_k_e2"] < frame["k"]

    has_lasso_conv_e1 = "lasso_converged_e1" in frame.columns
    has_lasso_conv_e2 = "lasso_converged_e2" in frame.columns
    has_pen_conv_e1 = "penalized_converged_e1" in frame.columns
    has_pen_conv_e2 = "penalized_converged_e2" in frame.columns

    def _count_non_converged(series: pd.Series) -> int:
        return int(
            series.map(
                lambda v: (
                    False
                    if pd.isna(v)
                    else (not bool(v) if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() == "false")
                )
            ).sum()
        )

    by_cell: List[Dict[str, Any]] = []
    for (selector, sampler, k_val), grp in frame.groupby(["selector", "sampler", "k"], sort=True):
        deltas = grp["delta_effective_k"].to_numpy(dtype=float)
        entry: Dict[str, Any] = {
            "selector": str(selector),
            "sampler": str(sampler),
            "k": int(k_val),
            "n_folds": int(len(grp)),
            "mean_effective_k_e1": float(grp["effective_k_e1"].mean()),
            "mean_effective_k_e2": float(grp["effective_k_e2"].mean()),
            "mean_delta_effective_k": float(np.mean(deltas)),
            "min_delta_effective_k": float(np.min(deltas)),
            "max_delta_effective_k": float(np.max(deltas)),
            "truncation_rate_e1": float(grp["truncated_e1"].mean()),
            "truncation_rate_e2": float(grp["truncated_e2"].mean()),
        }
        if has_lasso_conv_e1:
            entry["lasso_non_convergence_count_e1"] = _count_non_converged(grp["lasso_converged_e1"])
        if has_lasso_conv_e2:
            entry["lasso_non_convergence_count_e2"] = _count_non_converged(grp["lasso_converged_e2"])
        if has_pen_conv_e1:
            entry["penalized_non_convergence_count_e1"] = _count_non_converged(grp["penalized_converged_e1"])
        elif has_lasso_conv_e1:
            entry["penalized_non_convergence_count_e1"] = entry["lasso_non_convergence_count_e1"]
        if has_pen_conv_e2:
            entry["penalized_non_convergence_count_e2"] = _count_non_converged(grp["penalized_converged_e2"])
        elif has_lasso_conv_e2:
            entry["penalized_non_convergence_count_e2"] = entry["lasso_non_convergence_count_e2"]
        by_cell.append(entry)

    by_selector_sampler: List[Dict[str, Any]] = []
    for (selector, sampler), grp in frame.groupby(["selector", "sampler"], sort=True):
        by_selector_sampler.append(
            {
                "selector": str(selector),
                "sampler": str(sampler),
                "n_folds": int(len(grp)),
                "mean_delta_effective_k": float(grp["delta_effective_k"].mean()),
                "truncation_rate_e1": float(grp["truncated_e1"].mean()),
                "truncation_rate_e2": float(grp["truncated_e2"].mean()),
            }
        )

    max_abs_mean = max(
        (abs(row["mean_delta_effective_k"]) for row in by_cell), default=0.0
    )
    max_abs_fold = float(np.max(np.abs(frame["delta_effective_k"].to_numpy(dtype=float))))
    asymmetry_violation = bool(max_abs_mean > max_allowed)
    return {
        "status": "EVALUATED",
        "n_folds": int(len(frame)),
        "by_cell": by_cell,
        "by_selector_sampler": by_selector_sampler,
        "max_abs_mean_delta_effective_k": max_abs_mean,
        "max_abs_fold_delta_effective_k": max_abs_fold,
        "overall_truncation_rate_e1": float(frame["truncated_e1"].mean()),
        "overall_truncation_rate_e2": float(frame["truncated_e2"].mean()),
        "max_allowed_abs_mean_delta": max_allowed,
        "asymmetry_violation_detected": asymmetry_violation,
        "parity_pass": not asymmetry_violation,
    }


def summarize_dataset_level_effects(
    df: pd.DataFrame,
    value_col: str,
    *,
    alpha: float = 0.05,
    bootstrap_draws: int = 4999,
    seed: int = 42,
    cluster_by_cohort_family: bool = False,
    cluster_weighting: str = "EQUAL_FAMILY",
) -> Dict[str, Any]:
    """Summarize an arbitrary dataset-level effect column using dataset (or family) as inferential unit."""
    if df is None or df.empty or value_col not in df.columns or "dataset_id" not in df.columns:
        return {
            "status": "INSUFFICIENT_DATASETS",
            "n_datasets": 0,
            "n_clusters": 0,
            "estimate": None,
            "standard_error": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
            "n_positive": 0,
            "n_negative": 0,
            "n_zero": 0,
            "t_statistic": None,
            "degrees_of_freedom": None,
            "raw_p": None,
            "marginal_ci": None,
            "bootstrap_ci": None,
            "wilcoxon_p": None,
            "exact_sign_p": None,
        }

    if cluster_weighting not in VALID_CLUSTER_WEIGHTINGS:
        raise ConfirmatoryInferenceError(
            f"cluster_weighting inválido: {cluster_weighting!r}; use {sorted(VALID_CLUSTER_WEIGHTINGS)}."
        )
    sub = df.copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.loc[np.isfinite(sub[value_col].to_numpy(dtype=float))].copy()
    if sub.empty:
        return summarize_dataset_level_effects(pd.DataFrame(), value_col)

    sub["dataset_id"] = sub["dataset_id"].astype(str).str.strip()
    has_family = "cohort_family" in sub.columns
    if has_family:
        sub["cohort_family"] = sub["cohort_family"].astype(str).str.strip()
        ds_df = (
            sub.groupby(["dataset_id", "cohort_family"], sort=True, as_index=False)[value_col]
            .mean()
        )
    else:
        ds_df = sub.groupby("dataset_id", sort=True, as_index=False)[value_col].mean()

    ds_vals = ds_df[value_col].to_numpy(dtype=float)
    n_datasets = int(len(ds_vals))
    q25, q75 = np.quantile(ds_vals, [0.25, 0.75])
    if n_datasets < 2:
        est_single = float(ds_vals[0])
        return {
            "status": "INSUFFICIENT_DATASETS",
            "n_datasets": n_datasets,
            "n_clusters": n_datasets,
            "clustering_mode": "INDEPENDENT_DATASETS",
            "estimate": est_single,
            "standard_error": None,
            "std": None,
            "median": est_single,
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min": est_single,
            "max": est_single,
            "n_positive": int(est_single > 0.0),
            "n_negative": int(est_single < 0.0),
            "n_zero": int(est_single == 0.0),
            "t_statistic": None,
            "degrees_of_freedom": 0,
            "raw_p": None,
            "marginal_ci": None,
            "bootstrap_ci": None,
            "wilcoxon_p": None,
            "exact_sign_p": None,
        }

    clustering_mode = "INDEPENDENT_DATASETS"
    cluster_sizes: Optional[np.ndarray] = None
    unit_vals = ds_vals
    n_families = n_datasets
    if has_family and cluster_by_cohort_family:
        n_families = int(ds_df["cohort_family"].nunique())
        if n_families < n_datasets and n_families >= 2:
            clustering_mode = "COHORT_FAMILY_CLUSTER"
            grouped = ds_df.groupby("cohort_family", sort=True)[value_col]
            if cluster_weighting == "EQUAL_FAMILY":
                unit_vals = grouped.mean().to_numpy(dtype=float)
            else:
                unit_vals = grouped.sum().to_numpy(dtype=float)
                cluster_sizes = grouped.size().to_numpy(dtype=float)

    n_clusters = int(len(unit_vals))
    if cluster_sizes is None:
        mean_val = float(np.mean(unit_vals))
        se_val = float(np.std(unit_vals, ddof=1) / np.sqrt(n_clusters))
    else:
        total_w = float(np.sum(cluster_sizes))
        mean_val = float(np.sum(unit_vals) / total_w)
        resid = unit_vals - cluster_sizes * mean_val
        se_val = float(
            np.sqrt((n_clusters / (n_clusters - 1)) * np.sum(resid**2) / (total_w**2))
        )

    if se_val > 1e-15:
        t_stat: Optional[float] = float(mean_val / se_val)
        raw_p = float(2.0 * stats.t.sf(abs(t_stat), n_clusters - 1))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n_clusters - 1))
        marginal_ci = [float(mean_val - t_crit * se_val), float(mean_val + t_crit * se_val)]
        status_out = "EVALUATED"
    else:
        t_stat = None
        raw_p = 1.0
        marginal_ci = [mean_val, mean_val]
        status_out = "DEGENERATE_ZERO_VARIANCE"

    rng = np.random.default_rng(int(seed))
    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0
    boot_chunks: List[np.ndarray] = []
    remaining = int(max(100, bootstrap_draws))
    while remaining > 0:
        batch = min(20_000, remaining)
        counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=batch)
        if cluster_sizes is None:
            boot_chunks.append((counts @ unit_vals) / float(n_clusters))
        else:
            boot_chunks.append((counts @ unit_vals) / (counts @ cluster_sizes))
        remaining -= batch
    boot_all = np.concatenate(boot_chunks)
    boot_ci = [float(v) for v in np.quantile(boot_all, [q_low, q_high])]

    np_vals = unit_vals if cluster_sizes is None else (unit_vals / cluster_sizes)
    pos = int(np.sum(ds_vals > 0.0))
    neg = int(np.sum(ds_vals < 0.0))
    zero_cnt = int(np.sum(ds_vals == 0.0))
    unit_pos = int(np.sum(np_vals > 0.0))
    unit_neg = int(np.sum(np_vals < 0.0))
    sign_p = (
        float(stats.binomtest(unit_pos, unit_pos + unit_neg, 0.5).pvalue)
        if (unit_pos + unit_neg) > 0
        else 1.0
    )
    nonzero_vals = np_vals[np.abs(np_vals) > 0.0]
    if len(nonzero_vals) == 0:
        wilcoxon_p: Optional[float] = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                w_res = stats.wilcoxon(nonzero_vals, zero_method="wilcox")
            p_raw = float(w_res.pvalue)
            wilcoxon_p = p_raw if np.isfinite(p_raw) else None
        except ValueError:
            wilcoxon_p = 1.0

    return {
        "status": status_out,
        "clustering_mode": clustering_mode,
        "n_datasets": n_datasets,
        "n_clusters": n_clusters,
        "n_cohort_families": n_families,
        "estimate": mean_val,
        "standard_error": se_val,
        "std": float(np.std(ds_vals, ddof=1)),
        "median": float(np.median(ds_vals)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(ds_vals)),
        "max": float(np.max(ds_vals)),
        "n_positive": pos,
        "n_negative": neg,
        "n_zero": zero_cnt,
        "t_statistic": t_stat,
        "degrees_of_freedom": int(n_clusters - 1),
        "raw_p": raw_p,
        "marginal_ci": marginal_ci,
        "bootstrap_ci": boot_ci,
        "wilcoxon_p": wilcoxon_p,
        "exact_sign_p": sign_p,
    }


def apply_holm_to_summary_dict(
    summary_map: Mapping[Any, Dict[str, Any]],
    *,
    alpha: float = 0.05,
    family_name: str = "SECONDARY_HOLM_FAMILY",
) -> Dict[Any, Dict[str, Any]]:
    """Apply Holm step-down adjustment across evaluable entries in a summary dictionary."""
    out: Dict[Any, Dict[str, Any]] = {k: dict(v) for k, v in summary_map.items()}
    valid_keys = [
        k
        for k, row in out.items()
        if row.get("raw_p") is not None and np.isfinite(float(row["raw_p"]))
    ]
    if not valid_keys:
        for row in out.values():
            row.setdefault("holm_p", None)
            row.setdefault("reject_holm", False)
            row.setdefault("multiplicity_family", family_name)
        return out
    raw_ps = np.array([float(out[k]["raw_p"]) for k in valid_keys], dtype=float)
    holm_ps, _ = _holm_adjust(raw_ps)
    for k, hp in zip(valid_keys, holm_ps):
        hp_f = float(hp)
        out[k]["holm_p"] = hp_f
        out[k]["reject_holm"] = bool(hp_f <= alpha)
        out[k]["multiplicity_family"] = family_name
    for row in out.values():
        row.setdefault("holm_p", None)
        row.setdefault("reject_holm", False)
        row.setdefault("multiplicity_family", family_name)
    return out


def compute_between_dataset_heterogeneity(
    repeat_df: Optional[pd.DataFrame],
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Decompose between-dataset heterogeneity (tau^2, MS_within_CV, I^2_CV) and prediction interval."""
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not 0.0 < float(alpha) < 0.5
    ):
        raise ConfirmatoryInferenceError("alpha debe cumplir 0 < alpha < 0.5.")
    alpha_f = float(alpha)

    def _empty_payload(n_ds: int = 0) -> Dict[str, Any]:
        return {
            "status": "INSUFFICIENT_DATASETS",
            "n_datasets": int(n_ds),
            "n_repeats_mean": None,
            "is_balanced_repeats": None,
            "grand_mean": None,
            "se_mean": None,
            "s_between_sq": None,
            "std_between_observed": None,
            "ms_within_cv": None,
            "cv_repeat_noise_var": None,
            "tau_squared": None,
            "tau": None,
            "i2_cv_fraction": None,
            "prediction_interval": None,
            "prediction_interval_95": None,
            "median": None,
            "q10": None,
            "q25": None,
            "q75": None,
            "q90": None,
            "iqr": None,
            "min": None,
            "max": None,
            "range": None,
            "n_positive": 0,
            "n_negative": 0,
            "n_zero": 0,
            "prop_positive": None,
            "prop_negative": None,
            "note": None,
            "per_dataset": [],
        }

    if repeat_df is None or repeat_df.empty:
        return _empty_payload(0)

    required = {"dataset_id", "repeat", "Delta_AUPRC"}
    missing = sorted(required.difference(repeat_df.columns))
    if missing:
        raise ConfirmatoryInferenceError(
            f"repeat_df requiere columnas {sorted(required)}; faltan {missing}."
        )

    sub = repeat_df[["dataset_id", "repeat", "Delta_AUPRC"]].copy()
    sub["dataset_id"] = sub["dataset_id"].astype(str).str.strip()
    sub["repeat"] = pd.to_numeric(sub["repeat"], errors="coerce")
    sub["Delta_AUPRC"] = pd.to_numeric(sub["Delta_AUPRC"], errors="coerce")
    sub = sub.loc[
        sub["dataset_id"].ne("")
        & sub["repeat"].notna()
        & np.isfinite(sub["Delta_AUPRC"].to_numpy(dtype=float))
    ].copy()
    if sub.empty:
        return _empty_payload(0)
    sub["repeat"] = sub["repeat"].astype(int)

    cell_df = (
        sub.groupby(["dataset_id", "repeat"], sort=True, as_index=False)["Delta_AUPRC"]
        .mean()
    )

    per_ds_rows: List[Dict[str, Any]] = []
    ss_within_total = 0.0
    df_within_total = 0
    for ds_id, grp in cell_df.groupby("dataset_id", sort=True):
        vals = grp["Delta_AUPRC"].to_numpy(dtype=float)
        r_cnt = int(len(vals))
        ds_mean = float(np.mean(vals))
        ds_sd = float(np.std(vals, ddof=1)) if r_cnt >= 2 else None
        if r_cnt >= 2:
            ss_within_total += float(np.sum((vals - ds_mean) ** 2))
            df_within_total += r_cnt - 1
        per_ds_rows.append(
            {
                "dataset_id": str(ds_id),
                "mean_delta": ds_mean,
                "repeat_sd": ds_sd,
                "n_repeats": r_cnt,
            }
        )

    n_ds = len(per_ds_rows)
    if n_ds < 2:
        out_single = _empty_payload(n_ds)
        out_single["per_dataset"] = per_ds_rows
        return out_single

    per_ds_sorted = sorted(
        per_ds_rows, key=lambda row: (float(row["mean_delta"]), str(row["dataset_id"]))
    )
    ds_means = np.array([row["mean_delta"] for row in per_ds_rows], dtype=float)
    r_counts = [int(row["n_repeats"]) for row in per_ds_rows]
    r_mean = float(np.mean(r_counts))
    is_balanced = len(set(r_counts)) == 1

    grand_mean = float(np.mean(ds_means))
    s_between_sq = float(np.var(ds_means, ddof=1))
    std_between = float(math.sqrt(max(0.0, s_between_sq)))
    se_mean = float(math.sqrt(max(0.0, s_between_sq) / float(n_ds)))

    note: Optional[str] = None
    if df_within_total > 0:
        ms_within_cv: Optional[float] = float(ss_within_total / float(df_within_total))
        cv_repeat_noise_var: Optional[float] = float(ms_within_cv / r_mean)
        tau_sq = float(max(0.0, s_between_sq - cv_repeat_noise_var))
        tau = float(math.sqrt(tau_sq))
        i2_cv: Optional[float] = float(tau_sq / s_between_sq) if s_between_sq > 1e-18 else 0.0
    else:
        ms_within_cv = None
        cv_repeat_noise_var = None
        tau_sq = s_between_sq
        tau = std_between
        i2_cv = None
        note = "SINGLE_REPEAT_OBSERVED_BETWEEN_DATASET_VARIANCE_ONLY"

    pred_interval: Optional[List[float]] = None
    if n_ds >= 3:
        t_crit = float(stats.t.ppf(1.0 - alpha_f / 2.0, n_ds - 2))
        half_w = float(t_crit * math.sqrt(tau_sq + se_mean ** 2))
        pred_interval = [float(grand_mean - half_w), float(grand_mean + half_w)]

    q10, q25, med, q75, q90 = [
        float(v) for v in np.quantile(ds_means, [0.10, 0.25, 0.50, 0.75, 0.90])
    ]
    d_min = float(np.min(ds_means))
    d_max = float(np.max(ds_means))
    n_pos = int(np.sum(ds_means > 0.0))
    n_neg = int(np.sum(ds_means < 0.0))
    n_zero = int(np.sum(ds_means == 0.0))

    return {
        "status": "EVALUATED",
        "n_datasets": int(n_ds),
        "n_repeats_mean": r_mean,
        "is_balanced_repeats": is_balanced,
        "grand_mean": grand_mean,
        "se_mean": se_mean,
        "s_between_sq": s_between_sq,
        "std_between_observed": std_between,
        "ms_within_cv": ms_within_cv,
        "cv_repeat_noise_var": cv_repeat_noise_var,
        "tau_squared": tau_sq,
        "tau": tau,
        "i2_cv_fraction": i2_cv,
        "prediction_interval": pred_interval,
        "prediction_interval_95": pred_interval if np.isclose(alpha_f, 0.05) else None,
        "median": med,
        "q10": q10,
        "q25": q25,
        "q75": q75,
        "q90": q90,
        "iqr": float(q75 - q25),
        "min": d_min,
        "max": d_max,
        "range": float(d_max - d_min),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "prop_positive": float(n_pos / n_ds),
        "prop_negative": float(n_neg / n_ds),
        "note": note,
        "per_dataset": per_ds_sorted,
    }
