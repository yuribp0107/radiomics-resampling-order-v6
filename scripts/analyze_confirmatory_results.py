"""Fail-closed H1 v6.0 confirmatory consolidator, heterogeneity analyzer, and report generator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    H1_CORE_SAMPLERS,
    H1_SECONDARY_SAMPLERS,
    apply_holm_to_summary_dict,
    audit_effective_k_asymmetry,
    audit_observed_dataset_attrition,
    compute_between_dataset_heterogeneity,
    run_conditional_adasyn_analysis,
    run_h1_dataset_level_inference,
    summarize_dataset_level_effects,
)
from radiomics_resampling.analysis.h1_provenance import load_decoupled_h1_provenance
from radiomics_resampling.utils import compute_sha256
from scripts.run_confirmatory_experiment import (
    ROUTES,
    _atomic_write_json,
    _atomic_write_text,
    _atomic_write_tsv,
    build_execution_index,
    run_preflight_gates,
)


class ConfirmatoryAnalysisError(RuntimeError):
    """Raised when authenticated confirmatory artifacts are inconsistent or unanalyzable."""


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _float_or_nan(val: Any) -> float:
    f = _safe_float(val)
    return float(f) if f is not None else np.nan


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and map NaN/Inf floats to None for strict allow_nan=False."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return str(obj)


def _fmt_num(val: Any, digits: int = 6) -> str:
    f = _safe_float(val)
    return "n/a" if f is None else f"{f:.{digits}f}"


def _fmt_p(val: Any) -> str:
    f = _safe_float(val)
    return "n/a" if f is None else f"{f:.4g}"


def _fmt_ci(ci: Any, digits: int = 6) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{_fmt_num(ci[0], digits)}, {_fmt_num(ci[1], digits)}]"


def _verify_and_read_json(path: Path, expected_sha: Optional[str], label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ConfirmatoryAnalysisError(f"Artefacto autenticado ausente ({label}): {path}")
    if expected_sha is not None and compute_sha256(str(path)) != str(expected_sha).lower():
        raise ConfirmatoryAnalysisError(f"SHA-256 inconsistente en artefacto ({label}): {path}")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda bad: (_ for _ in ()).throw(
                ConfirmatoryAnalysisError(f"Valor JSON no finito ({bad}) en {path}")
            ),
        )
    except (OSError, ValueError) as exc:
        raise ConfirmatoryAnalysisError(f"JSON ilegible en {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfirmatoryAnalysisError(f"Se esperaba objeto JSON en {path}")
    return payload


def _verify_and_read_tsv(path: Path, expected_sha: Optional[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise ConfirmatoryAnalysisError(f"Tabla autenticada ausente ({label}): {path}")
    if expected_sha is not None and compute_sha256(str(path)) != str(expected_sha).lower():
        raise ConfirmatoryAnalysisError(f"SHA-256 inconsistente en tabla ({label}): {path}")
    try:
        return pd.read_csv(path, sep="\t", keep_default_na=True)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _extract_rich_row_and_repeat_records(
    *,
    entry: Mapping[str, Any],
    summary: Mapping[str, Any],
    cohort_family: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Flatten one authenticated summary_*.json into context row + per-repeat heterogeneity rows."""
    ds_id = str(entry["dataset_id"])
    ctx = entry["context"]
    sampler = str(ctx["sampler"]).upper()
    selector = str(ctx["selector"]).upper()
    k_val = int(ctx["k"])
    classifier = str(ctx["classifier"]).upper()

    rm = summary.get("route_metrics") or {}
    dc = summary.get("descriptive_contrasts") or {}
    stab = summary.get("feature_selection_stability") or {}
    stab_by_route = stab.get("by_route") or {}
    stab_cross = stab.get("cross_route_e1_e2") or {}
    rt = summary.get("pipeline_runtime") or {}
    rt_by_route = rt.get("by_route") or {}
    gap_map = summary.get("train_val_auprc_gap_by_route") or {}
    sec_cal = summary.get("secondary_calibration") or {}
    cal_app = bool(sec_cal.get("applicable", False))
    cal_routes = sec_cal.get("routes") or {}
    cal_contrasts = sec_cal.get("contrasts") or {}

    r0_none_auprc = _safe_float((rm.get("R0_NONE") or {}).get("auprc_precal"))
    r0_cw_auprc = _safe_float((rm.get("R0_CW") or {}).get("auprc_precal"))
    e1_auprc = _safe_float((rm.get("E1") or {}).get("auprc_precal"))
    e2_auprc = _safe_float((rm.get("E2") or {}).get("auprc_precal"))

    r0_none_norm = _safe_float((rm.get("R0_NONE") or {}).get("auprc_precal_norm"))
    r0_cw_norm = _safe_float((rm.get("R0_CW") or {}).get("auprc_precal_norm"))
    e1_norm = _safe_float((rm.get("E1") or {}).get("auprc_precal_norm"))
    e2_norm = _safe_float((rm.get("E2") or {}).get("auprc_precal_norm"))

    r0_none_roc = _safe_float((rm.get("R0_NONE") or {}).get("rocauc_precal"))
    r0_cw_roc = _safe_float((rm.get("R0_CW") or {}).get("rocauc_precal"))
    e1_roc = _safe_float((rm.get("E1") or {}).get("rocauc_precal"))
    e2_roc = _safe_float((rm.get("E2") or {}).get("rocauc_precal"))

    delta_auprc = _safe_float(summary.get("Delta_AUPRC"))
    delta_auprc_norm = (
        float(e2_norm - e1_norm) if (e2_norm is not None and e1_norm is not None) else np.nan
    )
    delta_roc = _safe_float(summary.get("mean_delta_rocauc"))
    if delta_roc is None and e2_roc is not None and e1_roc is not None:
        delta_roc = float(e2_roc - e1_roc)

    row: Dict[str, Any] = {
        "dataset_id": ds_id,
        "cohort_family": cohort_family,
        "sampler": sampler,
        "selector": selector,
        "k": k_val,
        "classifier": classifier,
        "status": "SUCCESS",
        "experimental_unit": "dataset",
        "Delta_AUPRC": float(delta_auprc) if delta_auprc is not None else np.nan,
        "Delta_AUPRC_norm": delta_auprc_norm,
        "Delta_ROC_AUC": float(delta_roc) if delta_roc is not None else np.nan,
        "r0_none_auprc_precal": r0_none_auprc if r0_none_auprc is not None else np.nan,
        "r0_cw_auprc_precal": r0_cw_auprc if r0_cw_auprc is not None else np.nan,
        "e1_auprc_precal": e1_auprc if e1_auprc is not None else np.nan,
        "e2_auprc_precal": e2_auprc if e2_auprc is not None else np.nan,
        "r0_none_auprc_precal_norm": r0_none_norm if r0_none_norm is not None else np.nan,
        "r0_cw_auprc_precal_norm": r0_cw_norm if r0_cw_norm is not None else np.nan,
        "e1_auprc_precal_norm": e1_norm if e1_norm is not None else np.nan,
        "e2_auprc_precal_norm": e2_norm if e2_norm is not None else np.nan,
        "r0_none_rocauc_precal": r0_none_roc if r0_none_roc is not None else np.nan,
        "r0_cw_rocauc_precal": r0_cw_roc if r0_cw_roc is not None else np.nan,
        "e1_rocauc_precal": e1_roc if e1_roc is not None else np.nan,
        "e2_rocauc_precal": e2_roc if e2_roc is not None else np.nan,
        "baseline_digest_sha256": summary.get("baseline_digest_sha256"),
        "jaccard_e1_e2_mean": _float_or_nan(stab_cross.get("mean_jaccard")),
        "delta_nogueira_e2_minus_e1": _float_or_nan(stab.get("delta_nogueira_e2_minus_e1")),
        "runtime_delta_ms_e2_minus_e1": _float_or_nan(rt.get("delta_total_ms_e2_minus_e1")),
        "runtime_ratio_e2_over_e1": _float_or_nan(rt.get("ratio_total_ms_e2_over_e1")),
        "calibration_applicable": cal_app,
        "calibration_exclusion_reason": sec_cal.get("reason") if not cal_app else None,
    }

    contrast_pairs = (
        ("E1-NONE", "e1_minus_r0_none", "E1", "R0_NONE"),
        ("E2-NONE", "e2_minus_r0_none", "E2", "R0_NONE"),
        ("CW-NONE", "r0_cw_minus_r0_none", "R0_CW", "R0_NONE"),
        ("E1-CW", "e1_minus_r0_cw", "E1", "R0_CW"),
        ("E2-CW", "e2_minus_r0_cw", "E2", "R0_CW"),
    )
    for label, col_prefix, r_int, r_ref in contrast_pairs:
        dc_mean = (dc.get(label) or {}).get("mean") or {}
        ap_diff = _safe_float(dc_mean.get("auprc_precal"))
        if ap_diff is None:
            v_i, v_r = _safe_float((rm.get(r_int) or {}).get("auprc_precal")), _safe_float(
                (rm.get(r_ref) or {}).get("auprc_precal")
            )
            ap_diff = float(v_i - v_r) if (v_i is not None and v_r is not None) else None
        norm_i, norm_r = _safe_float((rm.get(r_int) or {}).get("auprc_precal_norm")), _safe_float(
            (rm.get(r_ref) or {}).get("auprc_precal_norm")
        )
        norm_diff = float(norm_i - norm_r) if (norm_i is not None and norm_r is not None) else None
        roc_diff = _safe_float(dc_mean.get("rocauc_precal"))
        if roc_diff is None:
            v_i, v_r = _safe_float((rm.get(r_int) or {}).get("rocauc_precal")), _safe_float(
                (rm.get(r_ref) or {}).get("rocauc_precal")
            )
            roc_diff = float(v_i - v_r) if (v_i is not None and v_r is not None) else None
        row[f"{col_prefix}_auprc"] = float(ap_diff) if ap_diff is not None else np.nan
        row[f"{col_prefix}_auprc_norm"] = float(norm_diff) if norm_diff is not None else np.nan
        row[f"{col_prefix}_rocauc"] = float(roc_diff) if roc_diff is not None else np.nan

    for route in ROUTES:
        pfx = route.lower()
        sr = stab_by_route.get(route) or {}
        rr = rt_by_route.get(route) or {}
        row[f"{pfx}_nogueira"] = _float_or_nan(sr.get("nogueira_stability"))
        row[f"{pfx}_pairwise_jaccard"] = _float_or_nan(sr.get("mean_pairwise_jaccard"))
        row[f"{pfx}_train_val_auprc_gap"] = _float_or_nan(gap_map.get(route))
        row[f"{pfx}_total_ms"] = _float_or_nan(rr.get("total_ms"))
        row[f"{pfx}_mean_fold_ms"] = _float_or_nan(rr.get("mean_fold_ms"))
        row[f"{pfx}_resample_ms"] = _float_or_nan(rr.get("mean_outer_resample_ms"))

        c_r = cal_routes.get(route) or {}
        for mode_src, mode_col in (("raw", "raw"), ("prior_shift", "ps")):
            cm = c_r.get(mode_src) or {}
            row[f"{pfx}_{mode_col}_brier"] = _float_or_nan(cm.get("brier")) if cal_app else np.nan
            row[f"{pfx}_{mode_col}_bss"] = _float_or_nan(cm.get("bss")) if cal_app else np.nan
            row[f"{pfx}_{mode_col}_logloss"] = (
                _float_or_nan(cm.get("logloss")) if cal_app else np.nan
            )
            row[f"{pfx}_{mode_col}_ece_q"] = (
                _float_or_nan(cm.get("ece_quantile")) if cal_app else np.nan
            )
            row[f"{pfx}_{mode_col}_citl"] = _float_or_nan(cm.get("citl")) if cal_app else np.nan
            row[f"{pfx}_{mode_col}_cal_slope"] = (
                _float_or_nan(cm.get("cal_slope")) if cal_app else np.nan
            )
            row[f"{pfx}_{mode_col}_cal_slope_stratos"] = (
                _float_or_nan(cm.get("cal_slope_stratos")) if cal_app else np.nan
            )
            row[f"{pfx}_{mode_col}_cal_slope_stratos_ridge_rate"] = (
                _float_or_nan(cm.get("cal_slope_stratos_ridge_rate")) if cal_app else np.nan
            )
        row[f"{pfx}_ps_gain_bss"] = (
            _float_or_nan(c_r.get("recalibration_gain_bss")) if cal_app else np.nan
        )
        row[f"{pfx}_ps_gain_brier"] = (
            _float_or_nan(c_r.get("recalibration_gain_brier")) if cal_app else np.nan
        )

    for c_key, col_prefix in (
        ("E2-E1", "e2_minus_e1"),
        ("E1-NONE", "e1_minus_r0_none"),
        ("E2-NONE", "e2_minus_r0_none"),
        ("CW-NONE", "r0_cw_minus_r0_none"),
        ("E1-CW", "e1_minus_r0_cw"),
        ("E2-CW", "e2_minus_r0_cw"),
    ):
        cc = cal_contrasts.get(c_key) or {}
        for mode_src, mode_col in (("raw", "raw"), ("prior_shift", "ps")):
            cm = cc.get(mode_src) or {}
            row[f"{col_prefix}_{mode_col}_bss"] = (
                _float_or_nan(cm.get("delta_bss")) if cal_app else np.nan
            )
            row[f"{col_prefix}_{mode_col}_brier_diff"] = (
                _float_or_nan(cm.get("delta_brier_diff")) if cal_app else np.nan
            )

    rep_deltas = summary.get("deltas_auprc_per_repeat") or []
    repeat_rows: List[Dict[str, Any]] = []
    for rep_idx, rep_val in enumerate(rep_deltas):
        f_rep = _safe_float(rep_val)
        if f_rep is not None:
            repeat_rows.append(
                {
                    "dataset_id": ds_id,
                    "cohort_family": cohort_family,
                    "sampler": sampler,
                    "selector": selector,
                    "k": k_val,
                    "classifier": classifier,
                    "repeat": int(rep_idx),
                    "Delta_AUPRC": float(f_rep),
                }
            )
    return row, repeat_rows


def _summarize_cal_route_frame(sub_df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    """Aggregate dataset-level raw and prior-shift calibration metrics (including STRATOS L2 slope)."""
    if sub_df.empty:
        return {"n_datasets": 0, "raw": None, "prior_shift": None}
    out: Dict[str, Any] = {"n_datasets": int(sub_df["dataset_id"].nunique())}
    for mode in ("raw", "ps"):
        mode_key = "prior_shift" if mode == "ps" else "raw"
        ds_means = sub_df.groupby("dataset_id", sort=True)[
            [
                f"{prefix}_{mode}_brier",
                f"{prefix}_{mode}_bss",
                f"{prefix}_{mode}_logloss",
                f"{prefix}_{mode}_ece_q",
                f"{prefix}_{mode}_cal_slope_stratos_ridge_rate",
            ]
        ].mean()
        ds_medians = sub_df.groupby("dataset_id", sort=True)[
            [
                f"{prefix}_{mode}_citl",
                f"{prefix}_{mode}_cal_slope",
                f"{prefix}_{mode}_cal_slope_stratos",
            ]
        ].median()
        citl_vals = ds_medians[f"{prefix}_{mode}_citl"].dropna().to_numpy(dtype=float)
        slope_vals = ds_medians[f"{prefix}_{mode}_cal_slope"].dropna().to_numpy(dtype=float)
        stratos_vals = ds_medians[f"{prefix}_{mode}_cal_slope_stratos"].dropna().to_numpy(dtype=float)
        out[mode_key] = {
            "brier": _safe_float(ds_means[f"{prefix}_{mode}_brier"].mean()),
            "bss": _safe_float(ds_means[f"{prefix}_{mode}_bss"].mean()),
            "logloss": _safe_float(ds_means[f"{prefix}_{mode}_logloss"].mean()),
            "ece_quantile": _safe_float(ds_means[f"{prefix}_{mode}_ece_q"].mean()),
            "citl_median": _safe_float(np.median(citl_vals)) if len(citl_vals) else None,
            "citl_valid_datasets": int(len(citl_vals)),
            "cal_slope_median": _safe_float(np.median(slope_vals)) if len(slope_vals) else None,
            "cal_slope_valid_datasets": int(len(slope_vals)),
            "cal_slope_stratos_median": (
                _safe_float(np.median(stratos_vals)) if len(stratos_vals) else None
            ),
            "cal_slope_stratos_valid_datasets": int(len(stratos_vals)),
            "cal_slope_stratos_ridge_rate": _safe_float(
                ds_means[f"{prefix}_{mode}_cal_slope_stratos_ridge_rate"].mean()
            ),
        }
    out["recalibration_gain_bss_mean"] = _safe_float(
        sub_df.groupby("dataset_id", sort=True)[f"{prefix}_ps_gain_bss"].mean().mean()
    )
    out["recalibration_gain_brier_mean"] = _safe_float(
        sub_df.groupby("dataset_id", sort=True)[f"{prefix}_ps_gain_brier"].mean().mean()
    )
    return out


def _compute_secondary_block(
    *,
    core_ctx: pd.DataFrame,
    adasyn_ctx: Optional[pd.DataFrame],
    core_in_run: Sequence[str],
    selectors: Sequence[str],
    k_values: Sequence[int],
    classifiers: Sequence[str],
    dataset_diagnostics_by_id: Mapping[str, Mapping[str, Any]],
    bootstrap_draws: int,
    master_seed: int,
    cluster_by_cohort_family: bool,
    alpha: float,
) -> Dict[str, Any]:
    """Compute Route-0 contrasts, stratifications, stability, runtime, calibration, and diagnostics."""
    def _sum(df_in: pd.DataFrame, col: str) -> Dict[str, Any]:
        return summarize_dataset_level_effects(
            df_in,
            col,
            alpha=alpha,
            bootstrap_draws=bootstrap_draws,
            seed=master_seed,
            cluster_by_cohort_family=cluster_by_cohort_family,
        )

    contrast_specs = (
        ("E1_MINUS_R0_NONE", "e1_minus_r0_none"),
        ("E2_MINUS_R0_NONE", "e2_minus_r0_none"),
        ("E1_MINUS_R0_CW", "e1_minus_r0_cw"),
        ("E2_MINUS_R0_CW", "e2_minus_r0_cw"),
    )

    # 1. Route-0 contrasts
    route0_contrasts: Dict[str, Any] = {"core": {}, "r0_cw_vs_r0_none": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"]).copy()
        route0_contrasts["r0_baselines"] = {
            "r0_none_auprc": _sum(core_dedup, "r0_none_auprc_precal"),
            "r0_none_auprc_norm": _sum(core_dedup, "r0_none_auprc_precal_norm"),
            "r0_none_rocauc": _sum(core_dedup, "r0_none_rocauc_precal"),
            "r0_cw_auprc": _sum(core_dedup, "r0_cw_auprc_precal"),
            "r0_cw_auprc_norm": _sum(core_dedup, "r0_cw_auprc_precal_norm"),
            "r0_cw_rocauc": _sum(core_dedup, "r0_cw_rocauc_precal"),
        }
        route0_contrasts["r0_cw_vs_r0_none"] = {
            "auprc": _sum(core_dedup, "r0_cw_minus_r0_none_auprc"),
            "auprc_norm": _sum(core_dedup, "r0_cw_minus_r0_none_auprc_norm"),
            "rocauc": _sum(core_dedup, "r0_cw_minus_r0_none_rocauc"),
            "deduplicated_contexts_per_dataset": int(
                core_dedup.groupby("dataset_id").size().median()
            ),
        }
        for c_name, col_prefix in contrast_specs:
            by_sampler_raw = {
                s_name: _sum(core_ctx.loc[core_ctx["sampler"] == s_name], f"{col_prefix}_auprc")
                for s_name in core_in_run
            }
            route0_contrasts["core"][c_name] = {
                "overall": {
                    "auprc": _sum(core_ctx, f"{col_prefix}_auprc"),
                    "auprc_norm": _sum(core_ctx, f"{col_prefix}_auprc_norm"),
                    "rocauc": _sum(core_ctx, f"{col_prefix}_rocauc"),
                },
                "by_sampler_auprc": apply_holm_to_summary_dict(
                    by_sampler_raw, alpha=alpha, family_name=f"CORE_{c_name}_AUPRC_HOLM_{len(core_in_run)}"
                ),
                "by_sampler_auprc_norm": apply_holm_to_summary_dict(
                    {
                        s_name: _sum(core_ctx.loc[core_ctx["sampler"] == s_name], f"{col_prefix}_auprc_norm")
                        for s_name in core_in_run
                    },
                    alpha=alpha,
                    family_name=f"CORE_{c_name}_AUPRC_NORM_HOLM_{len(core_in_run)}",
                ),
                "by_sampler_rocauc": apply_holm_to_summary_dict(
                    {
                        s_name: _sum(core_ctx.loc[core_ctx["sampler"] == s_name], f"{col_prefix}_rocauc")
                        for s_name in core_in_run
                    },
                    alpha=alpha,
                    family_name=f"CORE_{c_name}_ROCAUC_HOLM_{len(core_in_run)}",
                ),
            }

    if adasyn_ctx is not None and not adasyn_ctx.empty:
        route0_contrasts["conditional_adasyn"] = {
            "n_datasets": int(adasyn_ctx["dataset_id"].nunique()),
            "auprc": apply_holm_to_summary_dict(
                {c_name: _sum(adasyn_ctx, f"{col_prefix}_auprc") for c_name, col_prefix in contrast_specs},
                alpha=alpha,
                family_name="CONDITIONAL_ADASYN_VS_R0_AUPRC_HOLM_4",
            ),
            "auprc_norm": apply_holm_to_summary_dict(
                {c_name: _sum(adasyn_ctx, f"{col_prefix}_auprc_norm") for c_name, col_prefix in contrast_specs},
                alpha=alpha,
                family_name="CONDITIONAL_ADASYN_VS_R0_AUPRC_NORM_HOLM_4",
            ),
            "rocauc": apply_holm_to_summary_dict(
                {c_name: _sum(adasyn_ctx, f"{col_prefix}_rocauc") for c_name, col_prefix in contrast_specs},
                alpha=alpha,
                family_name="CONDITIONAL_ADASYN_VS_R0_ROCAUC_HOLM_4",
            ),
        }

    # 2. Stratified order effects
    def _build_modifier_block(df_in: pd.DataFrame, col: str, levels: Sequence[Any], fam: str) -> Dict[str, Any]:
        raw_map: Dict[str, Dict[str, Any]] = {}
        for lvl in levels:
            sub = df_in.loc[df_in[col] == lvl]
            entry = _sum(sub, "Delta_AUPRC")
            entry["delta_auprc_norm"] = _sum(sub, "Delta_AUPRC_norm")
            entry["delta_rocauc"] = _sum(sub, "Delta_ROC_AUC")
            entry["e1_minus_r0_none_auprc"] = _sum(sub, "e1_minus_r0_none_auprc")
            entry["e2_minus_r0_none_auprc"] = _sum(sub, "e2_minus_r0_none_auprc")
            entry["e1_minus_r0_cw_auprc"] = _sum(sub, "e1_minus_r0_cw_auprc")
            entry["e2_minus_r0_cw_auprc"] = _sum(sub, "e2_minus_r0_cw_auprc")
            raw_map[str(lvl)] = entry
        return apply_holm_to_summary_dict(raw_map, alpha=alpha, family_name=fam)

    stratified: Dict[str, Any] = {"core": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        stratified["core"]["by_selector"] = _build_modifier_block(
            core_ctx, "selector", selectors, f"CORE_STRATA_SELECTOR_HOLM_{len(selectors)}"
        )
        stratified["core"]["by_k"] = _build_modifier_block(
            core_ctx, "k", k_values, f"CORE_STRATA_K_HOLM_{len(k_values)}"
        )
        stratified["core"]["by_classifier"] = _build_modifier_block(
            core_ctx, "classifier", classifiers, f"CORE_STRATA_CLASSIFIER_HOLM_{len(classifiers)}"
        )
        for grid_label, factor_col, levels, fam_tag in (
            ("by_sampler_selector", "selector", selectors, "SELECTOR"),
            ("by_sampler_classifier", "classifier", classifiers, "CLASSIFIER"),
        ):
            raw_cells: Dict[str, Dict[str, Any]] = {}
            for s_name in core_in_run:
                for lvl in levels:
                    sub = core_ctx.loc[(core_ctx["sampler"] == s_name) & (core_ctx[factor_col] == lvl)]
                    e = _sum(sub, "Delta_AUPRC")
                    e["delta_auprc_norm"] = _sum(sub, "Delta_AUPRC_norm")
                    e["delta_rocauc"] = _sum(sub, "Delta_ROC_AUC")
                    e["e1_minus_r0_none_auprc"] = _sum(sub, "e1_minus_r0_none_auprc")
                    e["e2_minus_r0_none_auprc"] = _sum(sub, "e2_minus_r0_none_auprc")
                    raw_cells[f"{s_name}__{lvl}"] = e
            stratified["core"][grid_label] = apply_holm_to_summary_dict(
                raw_cells, alpha=alpha, family_name=f"CORE_SAMPLER_X_{fam_tag}_HOLM_{len(raw_cells)}"
            )
    if adasyn_ctx is not None and not adasyn_ctx.empty and int(adasyn_ctx["dataset_id"].nunique()) >= 2:
        stratified["conditional_adasyn"]["by_selector"] = _build_modifier_block(
            adasyn_ctx, "selector", selectors, f"ADASYN_STRATA_SELECTOR_HOLM_{len(selectors)}"
        )
        stratified["conditional_adasyn"]["by_k"] = _build_modifier_block(
            adasyn_ctx, "k", k_values, f"ADASYN_STRATA_K_HOLM_{len(k_values)}"
        )
        stratified["conditional_adasyn"]["by_classifier"] = _build_modifier_block(
            adasyn_ctx, "classifier", classifiers, f"ADASYN_STRATA_CLASSIFIER_HOLM_{len(classifiers)}"
        )

    # 3. Feature selection stability & overfitting gap
    feature_stability: Dict[str, Any] = {"core": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
        feature_stability["core"] = {
            "by_route_nogueira": {
                "R0_NONE": _sum(core_dedup, "r0_none_nogueira"),
                "R0_CW": _sum(core_dedup, "r0_cw_nogueira"),
                "E1": _sum(core_ctx, "e1_nogueira"),
                "E2": _sum(core_ctx, "e2_nogueira"),
            },
            "by_route_pairwise_jaccard": {
                "R0_NONE": _sum(core_dedup, "r0_none_pairwise_jaccard"),
                "R0_CW": _sum(core_dedup, "r0_cw_pairwise_jaccard"),
                "E1": _sum(core_ctx, "e1_pairwise_jaccard"),
                "E2": _sum(core_ctx, "e2_pairwise_jaccard"),
            },
            "delta_nogueira_e2_minus_e1": {
                "overall": _sum(core_ctx, "delta_nogueira_e2_minus_e1"),
                "by_sampler": apply_holm_to_summary_dict(
                    {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "delta_nogueira_e2_minus_e1") for s in core_in_run},
                    alpha=alpha,
                    family_name=f"CORE_DELTA_NOGUEIRA_SAMPLER_HOLM_{len(core_in_run)}",
                ),
                "by_selector": apply_holm_to_summary_dict(
                    {sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "delta_nogueira_e2_minus_e1") for sel in selectors},
                    alpha=alpha,
                    family_name=f"CORE_DELTA_NOGUEIRA_SELECTOR_HOLM_{len(selectors)}",
                ),
            },
            "cross_route_jaccard_e1_e2": {
                "overall": _sum(core_ctx, "jaccard_e1_e2_mean"),
                "by_sampler": {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "jaccard_e1_e2_mean") for s in core_in_run},
                "by_selector": {sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "jaccard_e1_e2_mean") for sel in selectors},
            },
            "train_val_auprc_gap": {
                "R0_NONE": _sum(core_dedup, "r0_none_train_val_auprc_gap"),
                "R0_CW": _sum(core_dedup, "r0_cw_train_val_auprc_gap"),
                "E1": _sum(core_ctx, "e1_train_val_auprc_gap"),
                "E2": _sum(core_ctx, "e2_train_val_auprc_gap"),
            },
        }
    if adasyn_ctx is not None and not adasyn_ctx.empty and int(adasyn_ctx["dataset_id"].nunique()) >= 2:
        feature_stability["conditional_adasyn"] = {
            "n_datasets": int(adasyn_ctx["dataset_id"].nunique()),
            "delta_nogueira_e2_minus_e1": _sum(adasyn_ctx, "delta_nogueira_e2_minus_e1"),
            "cross_route_jaccard_e1_e2": _sum(adasyn_ctx, "jaccard_e1_e2_mean"),
            "e1_train_val_auprc_gap": _sum(adasyn_ctx, "e1_train_val_auprc_gap"),
            "e2_train_val_auprc_gap": _sum(adasyn_ctx, "e2_train_val_auprc_gap"),
        }

    # 4. Computational runtime summary
    runtime_summary: Dict[str, Any] = {"core": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
        runtime_summary["core"] = {
            "by_route": {
                r: {
                    "total_ms": _sum(core_dedup if r.startswith("R0_") else core_ctx, f"{r.lower()}_total_ms"),
                    "mean_fold_ms": _sum(core_dedup if r.startswith("R0_") else core_ctx, f"{r.lower()}_mean_fold_ms"),
                    "mean_resample_ms": _sum(core_dedup if r.startswith("R0_") else core_ctx, f"{r.lower()}_resample_ms"),
                }
                for r in ROUTES
            },
            "delta_total_ms_e2_minus_e1": {
                "overall": _sum(core_ctx, "runtime_delta_ms_e2_minus_e1"),
                "by_sampler": {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "runtime_delta_ms_e2_minus_e1") for s in core_in_run},
                "by_classifier": {c: _sum(core_ctx.loc[core_ctx["classifier"] == c], "runtime_delta_ms_e2_minus_e1") for c in classifiers},
                "by_selector": {sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "runtime_delta_ms_e2_minus_e1") for sel in selectors},
            },
            "ratio_total_ms_e2_over_e1": {
                "overall": _sum(core_ctx, "runtime_ratio_e2_over_e1"),
                "by_sampler": {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "runtime_ratio_e2_over_e1") for s in core_in_run},
                "by_classifier": {c: _sum(core_ctx.loc[core_ctx["classifier"] == c], "runtime_ratio_e2_over_e1") for c in classifiers},
                "by_selector": {sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "runtime_ratio_e2_over_e1") for sel in selectors},
            },
        }
    if adasyn_ctx is not None and not adasyn_ctx.empty and int(adasyn_ctx["dataset_id"].nunique()) >= 2:
        runtime_summary["conditional_adasyn"] = {
            "n_datasets": int(adasyn_ctx["dataset_id"].nunique()),
            "delta_total_ms_e2_minus_e1": _sum(adasyn_ctx, "runtime_delta_ms_e2_minus_e1"),
            "ratio_total_ms_e2_over_e1": _sum(adasyn_ctx, "runtime_ratio_e2_over_e1"),
        }

    # 5. Secondary probabilistic calibration audit (LR/RF only; SVM excluded explicitly)
    secondary_calibration_audit: Dict[str, Any] = {
        "applicable": False,
        "exclusion_reason_non_probabilistic": "NOT_APPLICABLE_NON_PROBABILISTIC_SVC",
        "method": "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING",
        "core": {},
        "conditional_adasyn": {},
    }
    if not core_ctx.empty:
        cal_mask = core_ctx["calibration_applicable"].fillna(False).astype(bool)
        cal_core = core_ctx.loc[cal_mask].copy()
        excl_clfs = sorted(core_ctx.loc[~cal_mask, "classifier"].astype(str).unique().tolist())
        incl_clfs = sorted(cal_core["classifier"].astype(str).unique().tolist())
        secondary_calibration_audit.update(
            {
                "applicable": bool(not cal_core.empty),
                "n_total_core_tasks": int(len(core_ctx)),
                "n_calibration_applicable_tasks": int(len(cal_core)),
                "n_excluded_non_probabilistic_tasks": int(len(core_ctx) - len(cal_core)),
                "included_classifiers": incl_clfs,
                "excluded_classifiers": excl_clfs,
            }
        )
        if not cal_core.empty:
            cal_dedup = cal_core.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
            by_route = {
                "R0_NONE": _summarize_cal_route_frame(cal_dedup, "r0_none"),
                "R0_CW": _summarize_cal_route_frame(cal_dedup, "r0_cw"),
                "E1": _summarize_cal_route_frame(cal_core, "e1"),
                "E2": _summarize_cal_route_frame(cal_core, "e2"),
            }
            by_sampler_route = {
                s_name: {
                    "E1": _summarize_cal_route_frame(cal_core.loc[cal_core["sampler"] == s_name], "e1"),
                    "E2": _summarize_cal_route_frame(cal_core.loc[cal_core["sampler"] == s_name], "e2"),
                }
                for s_name in core_in_run
            }
            by_classifier_route = {
                clf: {
                    "R0_NONE": _summarize_cal_route_frame(cal_dedup.loc[cal_dedup["classifier"] == clf], "r0_none"),
                    "R0_CW": _summarize_cal_route_frame(cal_dedup.loc[cal_dedup["classifier"] == clf], "r0_cw"),
                    "E1": _summarize_cal_route_frame(cal_core.loc[cal_core["classifier"] == clf], "e1"),
                    "E2": _summarize_cal_route_frame(cal_core.loc[cal_core["classifier"] == clf], "e2"),
                }
                for clf in incl_clfs
            }
            cal_contrasts: Dict[str, Any] = {
                "R0_CW_MINUS_R0_NONE": {
                    "raw_delta_bss": _sum(cal_dedup, "r0_cw_minus_r0_none_raw_bss"),
                    "ps_delta_bss": _sum(cal_dedup, "r0_cw_minus_r0_none_ps_bss"),
                    "raw_delta_brier_diff": _sum(cal_dedup, "r0_cw_minus_r0_none_raw_brier_diff"),
                    "ps_delta_brier_diff": _sum(cal_dedup, "r0_cw_minus_r0_none_ps_brier_diff"),
                    "ps_gain_bss": _sum(cal_dedup, "r0_cw_ps_gain_bss"),
                },
                "prior_shift_gain_bss_by_sampler": {
                    s_name: {
                        "E1": _sum(cal_core.loc[cal_core["sampler"] == s_name], "e1_ps_gain_bss"),
                        "E2": _sum(cal_core.loc[cal_core["sampler"] == s_name], "e2_ps_gain_bss"),
                    }
                    for s_name in core_in_run
                },
            }
            for c_label, col_prefix in (
                ("E1_MINUS_R0_NONE", "e1_minus_r0_none"),
                ("E2_MINUS_R0_NONE", "e2_minus_r0_none"),
                ("E2_MINUS_E1", "e2_minus_e1"),
            ):
                cal_contrasts[c_label] = {
                    "raw_delta_bss_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_raw_bss") for s in core_in_run},
                        alpha=alpha,
                        family_name=f"CAL_{c_label}_RAW_BSS_HOLM_{len(core_in_run)}",
                    ),
                    "ps_delta_bss_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_ps_bss") for s in core_in_run},
                        alpha=alpha,
                        family_name=f"CAL_{c_label}_PS_BSS_HOLM_{len(core_in_run)}",
                    ),
                    "raw_delta_brier_diff_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_raw_brier_diff") for s in core_in_run},
                        alpha=alpha,
                        family_name=f"CAL_{c_label}_RAW_BRIER_HOLM_{len(core_in_run)}",
                    ),
                    "ps_delta_brier_diff_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_ps_brier_diff") for s in core_in_run},
                        alpha=alpha,
                        family_name=f"CAL_{c_label}_PS_BRIER_HOLM_{len(core_in_run)}",
                    ),
                }
            secondary_calibration_audit["core"] = {
                "by_route": by_route,
                "by_sampler_route": by_sampler_route,
                "by_classifier_route": by_classifier_route,
                "contrasts": cal_contrasts,
            }

    if adasyn_ctx is not None and not adasyn_ctx.empty:
        cal_ada = adasyn_ctx.loc[adasyn_ctx["calibration_applicable"].fillna(False).astype(bool)]
        if not cal_ada.empty and int(cal_ada["dataset_id"].nunique()) >= 2:
            secondary_calibration_audit["conditional_adasyn"] = {
                "n_datasets": int(cal_ada["dataset_id"].nunique()),
                "E1": _summarize_cal_route_frame(cal_ada, "e1"),
                "E2": _summarize_cal_route_frame(cal_ada, "e2"),
                "e1_minus_r0_none_raw_bss": _sum(cal_ada, "e1_minus_r0_none_raw_bss"),
                "e1_minus_r0_none_ps_bss": _sum(cal_ada, "e1_minus_r0_none_ps_bss"),
            }

    # 6. Dataset diagnostics & Welch volume safeguard
    r0_by_ds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
        for ds_id, grp in core_dedup.groupby("dataset_id", sort=True):
            r0_by_ds[str(ds_id)] = (
                _safe_float(grp["r0_none_auprc_precal"].mean()),
                _safe_float(grp["r0_none_rocauc_precal"].mean()),
            )
    per_dataset_diag: List[Dict[str, Any]] = []
    n_vol_eval = 0
    n_vol_missing = 0
    for ds_id in sorted(dataset_diagnostics_by_id):
        entry = dataset_diagnostics_by_id[ds_id]
        td = entry["table_diagnostics"]
        vd = entry["volume_safeguard"]
        if vd.get("status") == "EVALUATED":
            n_vol_eval += 1
        else:
            n_vol_missing += 1
        r0_ap, r0_auc = r0_by_ds.get(ds_id, (None, None))
        per_dataset_diag.append(
            {
                "dataset_id": ds_id,
                "n_samples": td.get("n_samples"),
                "n_unique_subjects": td.get("n_unique_subjects"),
                "n_features": td.get("n_features"),
                "p_over_n": td.get("p_over_n"),
                "n_minority": td.get("n_minority"),
                "minority_prevalence": td.get("minority_prevalence"),
                "imbalance_ratio": td.get("imbalance_ratio"),
                "expected_inner_train_n_minority": td.get("expected_inner_train_n_minority"),
                "epv_by_k": td.get("epv_by_k"),
                "low_epv_k_values": td.get("low_epv_k_values"),
                "riley_min_n_5_predictors": td.get("riley_min_n_5_predictors"),
                "riley_min_n_by_k": td.get("riley_min_n_by_k"),
                "collinearity_redundant_feature_fraction_90": td.get(
                    "collinearity_redundant_feature_fraction_90"
                ),
                "upstream_global_zscore_fraction": td.get("upstream_global_zscore_fraction"),
                "e2_rus_inner_rank_deficient_k_values": td.get(
                    "e2_rus_inner_rank_deficient_k_values", []
                ),
                "volume_status": vd.get("status"),
                "primary_volume_column": vd.get("primary_volume_column"),
                "volume_baseline_auprc": vd.get("volume_baseline_auprc"),
                "volume_baseline_rocauc": vd.get("volume_baseline_rocauc"),
                "max_abs_spearman_all_features": vd.get("max_abs_spearman_all_features"),
                "n_features_corr_ge_070": vd.get("n_features_corr_ge_070"),
                "r0_none_auprc_precal_mean": r0_ap,
                "r0_none_rocauc_precal_mean": r0_auc,
            }
        )

    dataset_diagnostics_summary = {
        "n_datasets": len(per_dataset_diag),
        "n_volume_evaluated": n_vol_eval,
        "n_no_volume_column_detected": n_vol_missing,
        "n_upstream_global_zscore_ge_99": int(
            sum(
                1
                for row in per_dataset_diag
                if (_safe_float(row.get("upstream_global_zscore_fraction")) or 0.0) >= 0.99
            )
        ),
        "n_e2_rus_rank_deficient_any_k": int(
            sum(1 for row in per_dataset_diag if row.get("e2_rus_inner_rank_deficient_k_values"))
        ),
        "riley_interpretation_note": (
            "LOWER_BOUND_IN_HIGH_DIM_P_GG_N: Riley pmsampsize uses retained k rather "
            "than effective degrees of freedom consumed across all candidate features."
        ),
        "per_dataset": per_dataset_diag,
    }

    return {
        "route0_contrasts": route0_contrasts,
        "stratified_order_effects": stratified,
        "feature_stability_summary": feature_stability,
        "runtime_summary": runtime_summary,
        "secondary_calibration_audit": secondary_calibration_audit,
        "dataset_diagnostics_summary": dataset_diagnostics_summary,
    }


def _build_5d_tradeoff_matrix(
    *,
    core_ctx: pd.DataFrame,
    adasyn_ctx: Optional[pd.DataFrame],
    core_h1_inference: Optional[Mapping[str, Any]],
    conditional_adasyn: Optional[Mapping[str, Any]],
    heterogeneity_by_sampler: Mapping[str, Mapping[str, Any]],
    secondary: Mapping[str, Any],
    core_in_run: Sequence[str],
    has_adasyn: bool,
) -> Dict[str, Dict[str, Any]]:
    """Assemble the 5-dimensional operational trade-off summary per sampler."""
    matrix: Dict[str, Dict[str, Any]] = {}
    r0_core = (secondary.get("route0_contrasts") or {}).get("core") or {}
    r0_ada = (secondary.get("route0_contrasts") or {}).get("conditional_adasyn") or {}
    cal_core = ((secondary.get("secondary_calibration_audit") or {}).get("core") or {})
    cal_ada = ((secondary.get("secondary_calibration_audit") or {}).get("conditional_adasyn") or {})
    stab_core = (secondary.get("feature_stability_summary") or {}).get("core") or {}
    stab_ada = (secondary.get("feature_stability_summary") or {}).get("conditional_adasyn") or {}
    rt_core = (secondary.get("runtime_summary") or {}).get("core") or {}
    rt_ada = (secondary.get("runtime_summary") or {}).get("conditional_adasyn") or {}

    for s_name in core_in_run:
        per_s = ((core_h1_inference or {}).get("per_sampler") or {}).get(s_name, {})
        het_s = heterogeneity_by_sampler.get(s_name, {})
        e1_vs_none = ((r0_core.get("E1_MINUS_R0_NONE") or {}).get("by_sampler_auprc") or {}).get(s_name, {})
        e2_vs_none = ((r0_core.get("E2_MINUS_R0_NONE") or {}).get("by_sampler_auprc") or {}).get(s_name, {})
        cal_s = (cal_core.get("by_sampler_route") or {}).get(s_name, {})
        e1_cal_raw = ((cal_s.get("E1") or {}).get("raw") or {})
        e1_cal_ps = ((cal_s.get("E1") or {}).get("prior_shift") or {})
        e2_cal_raw = ((cal_s.get("E2") or {}).get("raw") or {})
        e2_cal_ps = ((cal_s.get("E2") or {}).get("prior_shift") or {})
        dnog = ((stab_core.get("delta_nogueira_e2_minus_e1") or {}).get("by_sampler") or {}).get(s_name, {})
        j12 = ((stab_core.get("cross_route_jaccard_e1_e2") or {}).get("by_sampler") or {}).get(s_name, {})
        rt_ratio = ((rt_core.get("ratio_total_ms_e2_over_e1") or {}).get("by_sampler") or {}).get(s_name, {})
        rt_delta = ((rt_core.get("delta_total_ms_e2_minus_e1") or {}).get("by_sampler") or {}).get(s_name, {})

        matrix[s_name] = {
            "scope": "CORE_ZERO_ATTRITION",
            "n_datasets": per_s.get("n_datasets"),
            "delta_auprc": per_s.get("estimate"),
            "delta_auprc_ci95": per_s.get("bootstrap_ci"),
            "delta_auprc_holm_p": per_s.get("holm_p"),
            "heterogeneity_tau": het_s.get("tau"),
            "prediction_interval_95": het_s.get("prediction_interval_95"),
            "e1_minus_r0_none_auprc": e1_vs_none.get("estimate"),
            "e2_minus_r0_none_auprc": e2_vs_none.get("estimate"),
            "e1_raw_bss": e1_cal_raw.get("bss"),
            "e1_ps_bss": e1_cal_ps.get("bss"),
            "e2_raw_bss": e2_cal_raw.get("bss"),
            "e2_ps_bss": e2_cal_ps.get("bss"),
            "e2_ps_cal_slope_stratos": e2_cal_ps.get("cal_slope_stratos_median"),
            "delta_nogueira_e2_minus_e1": dnog.get("estimate"),
            "cross_route_jaccard_e1_e2": j12.get("estimate"),
            "runtime_ratio_e2_over_e1": rt_ratio.get("estimate"),
            "runtime_delta_ms_e2_minus_e1": rt_delta.get("estimate"),
        }

    if has_adasyn and adasyn_ctx is not None and not adasyn_ctx.empty:
        het_a = heterogeneity_by_sampler.get("ADASYN", {})
        e1_vs_none = ((r0_ada.get("auprc") or {}).get("E1_MINUS_R0_NONE") or {})
        e2_vs_none = ((r0_ada.get("auprc") or {}).get("E2_MINUS_R0_NONE") or {})
        e1_cal_raw = ((cal_ada.get("E1") or {}).get("raw") or {})
        e1_cal_ps = ((cal_ada.get("E1") or {}).get("prior_shift") or {})
        e2_cal_raw = ((cal_ada.get("E2") or {}).get("raw") or {})
        e2_cal_ps = ((cal_ada.get("E2") or {}).get("prior_shift") or {})
        matrix["ADASYN"] = {
            "scope": "CONDITIONAL_APPLICABLE_SUBSET_ONLY",
            "n_datasets": (conditional_adasyn or {}).get("n_completed_adasyn"),
            "delta_auprc": (conditional_adasyn or {}).get("estimate"),
            "delta_auprc_ci95": (conditional_adasyn or {}).get("bootstrap_ci"),
            "delta_auprc_raw_p": (conditional_adasyn or {}).get("raw_p"),
            "heterogeneity_tau": het_a.get("tau"),
            "prediction_interval_95": het_a.get("prediction_interval_95"),
            "e1_minus_r0_none_auprc": e1_vs_none.get("estimate"),
            "e2_minus_r0_none_auprc": e2_vs_none.get("estimate"),
            "e1_raw_bss": e1_cal_raw.get("bss"),
            "e1_ps_bss": e1_cal_ps.get("bss"),
            "e2_raw_bss": e2_cal_raw.get("bss"),
            "e2_ps_bss": e2_cal_ps.get("bss"),
            "e2_ps_cal_slope_stratos": e2_cal_ps.get("cal_slope_stratos_median"),
            "delta_nogueira_e2_minus_e1": ((stab_ada.get("delta_nogueira_e2_minus_e1") or {}).get("estimate")),
            "cross_route_jaccard_e1_e2": ((stab_ada.get("cross_route_jaccard_e1_e2") or {}).get("estimate")),
            "runtime_ratio_e2_over_e1": ((rt_ada.get("ratio_total_ms_e2_over_e1") or {}).get("estimate")),
            "runtime_delta_ms_e2_minus_e1": ((rt_ada.get("delta_total_ms_e2_minus_e1") or {}).get("estimate")),
        }
    return matrix


def _compute_ir_sensitivity_stratum(
    *,
    core_eff: pd.DataFrame,
    core_in_run: Sequence[str],
    manifest_df: pd.DataFrame,
    threshold: float,
    bootstrap_draws: int,
    seed: int,
    cluster_by_cohort_family: bool,
    multiplicity_policy: str,
    alpha: float,
) -> Dict[str, Any]:
    """Evaluate pre-specified IR >= threshold stratum and exploratory Spearman trend."""
    ir_by_ds: Dict[str, float] = {
        str(ds_id): float(row["imbalance_ratio"])
        for ds_id, row in manifest_df.iterrows()
        if str(row.get("overlap_status", "")).upper() != "EXCLUDED_PRIMARY"
        and _safe_float(row.get("imbalance_ratio")) is not None
    }
    completed_ids = (
        sorted(core_eff["dataset_id"].astype(str).unique()) if not core_eff.empty else []
    )
    ge_ids = [d for d in completed_ids if ir_by_ds.get(d, 0.0) >= float(threshold)]
    mild_ids = [d for d in completed_ids if ir_by_ds.get(d, 0.0) < float(threshold)]

    sub_h1: Optional[Dict[str, Any]] = None
    status = "INSUFFICIENT_DATASETS_LT_2"
    if len(ge_ids) >= 2 and len(core_in_run) >= 2:
        sub_eff = core_eff.loc[core_eff["dataset_id"].astype(str).isin(ge_ids)].copy()
        n_clusters = (
            int(sub_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
            if cluster_by_cohort_family and "cohort_family" in sub_eff.columns
            else len(ge_ids)
        )
        if n_clusters >= 2:
            used_holm = False
            if n_clusters >= 4 and multiplicity_policy == "HOLM_FOUR_RAW_PVALUES":
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        alpha=alpha,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                    )
                    used_holm = True
                except ConfirmatoryInferenceError:
                    used_holm = False
            if not used_holm:
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        alpha=alpha,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="NONE_SINGLE_PRIMARY",
                    )
                except ConfirmatoryInferenceError:
                    sub_h1 = None
            if sub_h1 is not None:
                status = "EVALUATED"

    spearman_res: Optional[Dict[str, Any]] = None
    if len(completed_ids) >= 3 and all(d in ir_by_ds for d in completed_ids):
        ds_means = core_eff.groupby("dataset_id")["Delta_AUPRC"].mean()
        ir_vec = np.asarray([ir_by_ds[d] for d in completed_ids], dtype=float)
        delta_vec = np.asarray([float(ds_means.loc[d]) for d in completed_ids], dtype=float)
        if len(np.unique(ir_vec)) > 1 and len(np.unique(delta_vec)) > 1:
            rho, pval = spearmanr(ir_vec, delta_vec)
            if np.isfinite(rho) and np.isfinite(pval):
                spearman_res = {
                    "rho": float(rho),
                    "p_value": float(pval),
                    "n_datasets": len(completed_ids),
                }

    return {
        "threshold": float(threshold),
        "status": status,
        "n_datasets": len(ge_ids),
        "dataset_ids": ge_ids,
        "mild_imbalance_n_datasets": len(mild_ids),
        "mild_imbalance_dataset_ids": mild_ids,
        "core_h1_inference": sub_h1,
        "spearman_ir_vs_delta_auprc": spearman_res,
    }


def _run_subset_core_h1(
    *,
    core_eff: pd.DataFrame,
    dataset_ids: Sequence[str],
    core_in_run: Sequence[str],
    bootstrap_draws: int,
    seed: int,
    cluster_by_cohort_family: bool,
    multiplicity_policy: str,
    alpha: float,
) -> Dict[str, Any]:
    """Run fail-safe Core-3 H1 inference + per-sampler dataset means on a dataset subset."""
    ds_list = sorted(set(str(d) for d in dataset_ids))
    sub_eff = (
        core_eff.loc[core_eff["dataset_id"].astype(str).isin(ds_list)].copy()
        if not core_eff.empty and ds_list
        else pd.DataFrame()
    )
    per_sampler_means: Dict[str, Optional[float]] = {}
    for s_name in core_in_run:
        s_vals = sub_eff.loc[sub_eff["sampler"].astype(str) == s_name, "Delta_AUPRC"] if not sub_eff.empty else pd.Series(dtype=float)
        per_sampler_means[str(s_name)] = float(s_vals.mean()) if not s_vals.empty else None

    sub_h1: Optional[Dict[str, Any]] = None
    status = "INSUFFICIENT_DATASETS_LT_2"
    if len(ds_list) >= 2 and len(core_in_run) >= 2 and not sub_eff.empty:
        n_clusters = (
            int(sub_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
            if cluster_by_cohort_family and "cohort_family" in sub_eff.columns
            else len(ds_list)
        )
        if n_clusters >= 2:
            used_holm = False
            if n_clusters >= 4 and multiplicity_policy == "HOLM_FOUR_RAW_PVALUES":
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        alpha=alpha,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                    )
                    used_holm = True
                except ConfirmatoryInferenceError:
                    used_holm = False
            if not used_holm:
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        alpha=alpha,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="NONE_SINGLE_PRIMARY",
                    )
                except ConfirmatoryInferenceError:
                    sub_h1 = None
            if sub_h1 is not None:
                status = "EVALUATED"

    return {
        "status": status,
        "n_datasets": len(ds_list),
        "dataset_ids": ds_list,
        "per_sampler_mean_delta_auprc": per_sampler_means,
        "core_h1_inference": sub_h1,
    }


def _audit_structural_zero_resampling(
    succ_traces: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Summarize structural-zero resampling incidence across authenticated outer folds."""
    if succ_traces is None or succ_traces.empty:
        return {"status": "NO_TRACES", "total_folds": 0}
    if not {"structural_zero_resampling_e1", "structural_zero_resampling_e2"}.issubset(
        succ_traces.columns
    ):
        return {
            "status": "NOT_RECORDED_IN_TRACES",
            "total_folds": int(len(succ_traces)),
        }

    def _as_bool(series: pd.Series) -> pd.Series:
        return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})

    sz_e1 = _as_bool(succ_traces["structural_zero_resampling_e1"])
    sz_e2 = _as_bool(succ_traces["structural_zero_resampling_e2"])
    sz_any = sz_e1 | sz_e2
    total_folds = int(len(succ_traces))
    by_dataset: List[Dict[str, Any]] = []
    if "dataset" in succ_traces.columns:
        tmp = pd.DataFrame(
            {
                "dataset": succ_traces["dataset"].astype(str),
                "sz_e1": sz_e1,
                "sz_e2": sz_e2,
                "sz_any": sz_any,
            }
        )
        for ds_id, grp in tmp.groupby("dataset", sort=True):
            n_any = int(grp["sz_any"].sum())
            if n_any > 0:
                n_tot = int(len(grp))
                by_dataset.append(
                    {
                        "dataset_id": str(ds_id),
                        "n_folds": n_tot,
                        "e1_structural_zero_folds": int(grp["sz_e1"].sum()),
                        "e2_structural_zero_folds": int(grp["sz_e2"].sum()),
                        "any_structural_zero_folds": n_any,
                        "any_structural_zero_rate": round(float(n_any / max(1, n_tot)), 6),
                    }
                )
    return {
        "status": "EVALUATED",
        "total_folds": total_folds,
        "e1_structural_zero_folds": int(sz_e1.sum()),
        "e2_structural_zero_folds": int(sz_e2.sum()),
        "any_structural_zero_folds": int(sz_any.sum()),
        "any_structural_zero_rate": round(float(sz_any.sum() / max(1, total_folds)), 6),
        "datasets_with_structural_zero": by_dataset,
    }


def _compute_ir_stratified_and_overlap_audit(
    *,
    core_eff: pd.DataFrame,
    adasyn_eff: Optional[pd.DataFrame],
    core_in_run: Sequence[str],
    manifest_df: pd.DataFrame,
    min_imbalance_ratio: float = 1.15,
    sensitivity_ir_threshold: float,
    bootstrap_draws: int,
    seed: int,
    cluster_by_cohort_family: bool,
    multiplicity_policy: str,
    alpha: float,
) -> Dict[str, Any]:
    """Compute v6.0 pre-specified IR strata, per-sampler IR trend, and BraTS/UPENN overlap sensitivity."""
    ir_by_ds: Dict[str, float] = {
        str(ds_id): float(row["imbalance_ratio"])
        for ds_id, row in manifest_df.iterrows()
        if str(row.get("overlap_status", "")).upper() != "EXCLUDED_PRIMARY"
        and _safe_float(row.get("imbalance_ratio")) is not None
    }
    completed_ids = (
        sorted(core_eff["dataset_id"].astype(str).unique()) if not core_eff.empty else []
    )

    strata_defs = {
        "low_imbalance_lt_1_50": [
            d for d in completed_ids if ir_by_ds.get(d, 0.0) < 1.50
        ],
        "mild_1_50_to_1_85": [
            d
            for d in completed_ids
            if 1.50 <= ir_by_ds.get(d, 0.0) < float(sensitivity_ir_threshold)
        ],
        "moderate_severe_ge_1_85": [
            d for d in completed_ids if ir_by_ds.get(d, 0.0) >= float(sensitivity_ir_threshold)
        ],
        "v52_parity_ge_1_50": [
            d for d in completed_ids if ir_by_ds.get(d, 0.0) >= 1.50
        ],
    }

    strata_results: Dict[str, Any] = {}
    for offset, (name, ds_subset) in enumerate(strata_defs.items(), start=1):
        strata_results[name] = _run_subset_core_h1(
            core_eff=core_eff,
            dataset_ids=ds_subset,
            core_in_run=core_in_run,
            bootstrap_draws=bootstrap_draws,
            seed=seed + offset * 101,
            cluster_by_cohort_family=cluster_by_cohort_family,
            multiplicity_policy=multiplicity_policy,
            alpha=alpha,
        )

    # Spearman correlation (Delta_AUPRC vs IR) globally and per sampler
    spearman_by_sampler: Dict[str, Optional[Dict[str, Any]]] = {}

    def _calc_spearman(ds_to_delta: Mapping[str, float]) -> Optional[Dict[str, Any]]:
        valid = sorted(d for d in ds_to_delta if d in ir_by_ds and np.isfinite(ds_to_delta[d]))
        if len(valid) < 3:
            return None
        ir_vec = np.asarray([ir_by_ds[d] for d in valid], dtype=float)
        d_vec = np.asarray([ds_to_delta[d] for d in valid], dtype=float)
        if len(np.unique(ir_vec)) <= 1 or len(np.unique(d_vec)) <= 1:
            return None
        rho, pval = spearmanr(ir_vec, d_vec)
        if not (np.isfinite(rho) and np.isfinite(pval)):
            return None
        return {"rho": float(rho), "p_value": float(pval), "n_datasets": len(valid)}

    if not core_eff.empty:
        spearman_by_sampler["CORE_GLOBAL"] = _calc_spearman(
            core_eff.groupby("dataset_id")["Delta_AUPRC"].mean().to_dict()
        )
        for s_name in core_in_run:
            sub_s = core_eff.loc[core_eff["sampler"].astype(str) == s_name]
            spearman_by_sampler[str(s_name)] = _calc_spearman(
                sub_s.groupby("dataset_id")["Delta_AUPRC"].mean().to_dict()
            )
    if adasyn_eff is not None and not adasyn_eff.empty:
        spearman_by_sampler["ADASYN"] = _calc_spearman(
            adasyn_eff.groupby("dataset_id")["Delta_AUPRC"].mean().to_dict()
        )

    # Leave-one-out sensitivity for potential BraTS-2021 / UPENN-GBM overlap
    overlap_pair = ("BraTS-2021", "UPENN-GBM")
    if all(ds in set(completed_ids) for ds in overlap_pair):
        brats_upenn_sens: Dict[str, Any] = {
            "status": "EVALUATED",
            "pair": list(overlap_pair),
            "excluding_UPENN_GBM": _run_subset_core_h1(
                core_eff=core_eff,
                dataset_ids=[d for d in completed_ids if d != "UPENN-GBM"],
                core_in_run=core_in_run,
                bootstrap_draws=bootstrap_draws,
                seed=seed + 701,
                cluster_by_cohort_family=cluster_by_cohort_family,
                multiplicity_policy=multiplicity_policy,
                alpha=alpha,
            ),
            "excluding_BraTS_2021": _run_subset_core_h1(
                core_eff=core_eff,
                dataset_ids=[d for d in completed_ids if d != "BraTS-2021"],
                core_in_run=core_in_run,
                bootstrap_draws=bootstrap_draws,
                seed=seed + 702,
                cluster_by_cohort_family=cluster_by_cohort_family,
                multiplicity_policy=multiplicity_policy,
                alpha=alpha,
            ),
        }
    else:
        present_gbm = [ds for ds in overlap_pair if ds in set(completed_ids)]
        brats_upenn_sens = {
            "status": (
                "RESOLVED_PRE_MANIFEST_SINGLE_COHORT_ONLY"
                if len(present_gbm) == 1
                else "NOT_APPLICABLE_PAIR_NOT_BOTH_PRESENT"
            ),
            "pair": list(overlap_pair),
            "present_datasets": present_gbm,
        }

    return {
        "min_imbalance_ratio": float(min_imbalance_ratio),
        "strata": strata_results,
        "spearman_by_sampler": spearman_by_sampler,
        "brats_upenn_overlap_sensitivity": brats_upenn_sens,
    }


def _render_confirmatory_markdown_report(payload: Mapping[str, Any]) -> str:
    """Render comprehensive 12-section Markdown report for the v6.0 confirmatory analysis."""
    comp = payload["completion_summary"]
    core_in_run = comp["core_samplers"]
    n_elig = comp["n_eligible_datasets"]
    core_h1 = payload.get("core_h1_inference")
    small_n_fb = payload.get("small_n_fallback_contrasts")
    four_h1 = payload.get("four_sampler_complete_case_inference")
    het = payload.get("heterogeneity") or {}
    cond_adasyn = payload.get("conditional_adasyn_analysis")
    adasyn_attr = payload.get("adasyn_mnar_attrition_audit")
    eff_k = payload.get("effective_k_parity_audit")
    r0_c = payload.get("route0_contrasts") or {}
    strat = payload.get("stratified_order_effects") or {}
    stab = payload.get("feature_stability_summary") or {}
    cal_audit = payload.get("secondary_calibration_audit") or {}
    rt_sum = payload.get("runtime_summary") or {}
    tradeoff = payload.get("tradeoff_matrix_5d") or {}
    ds_diag = payload.get("dataset_diagnostics_summary") or {}
    ir_sens = payload.get("ir_sensitivity_stratum")
    ir_strat = payload.get("ir_stratified_analysis")

    lines: List[str] = [
        f"# Confirmatory Benchmark Report (v{payload.get('protocol_version', '5.2')})",
        "",
        f"- **Configuration SHA-256:** `{payload['configuration_sha256']}`",
        f"- **Manifest SHA-256:** `{payload['manifest_sha256']}` | **Execution Index SHA-256:** `{payload['execution_index_sha256']}`",
        f"- **Elapsed Analysis:** `{payload['elapsed_seconds']:.2f}s` | **Eligible Datasets:** `{n_elig}` | **Core-3 Completed:** `{comp['core_completed_datasets']}/{n_elig}` | **All-4 Complete:** `{comp['all_samplers_completed_datasets']}/{n_elig}`",
    ]
    if cond_adasyn is not None:
        lines.append(
            f"- **Conditional Secondary `ADASYN`:** `{cond_adasyn['n_completed_adasyn']}/{n_elig}` completed (MNAR isolated without disqualifying Core-3)"
        )

    # 1. Core H1
    if core_h1 is not None:
        g = core_h1["global"]
        lines.extend(
            [
                "",
                "## 1. Core Order Effect (`E2 - E1` across Core Samplers & Holm Contrasts)",
                "",
                f"- **Policy:** `{core_h1.get('multiplicity_policy')}` | **N datasets:** `{core_h1['n_datasets']}` (`clusters={core_h1['n_clusters']}`) | **Global Delta_AUPRC:** `{_fmt_num(g.get('estimate'))}` | **SE:** `{_fmt_num(g.get('standard_error'))}` | **raw_p:** `{_fmt_p(g.get('raw_p'))}` | **holm_p:** `{_fmt_p(g.get('holm_p'))}` | **95% Boot CI:** `{_fmt_ci(g.get('bootstrap_ci'))}`",
                "",
                "### 1.1 Per-Sampler Marginal Order Effects (Separate Holm Family)",
                "",
                "| Sampler | N | Estimate | SE | raw_p | holm_p | 95% Boot CI |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for s_name, s_row in (core_h1.get("per_sampler") or {}).items():
            lines.append(
                f"| `{s_name}` | {s_row.get('n_datasets', 0)} | {_fmt_num(s_row.get('estimate'))} | "
                f"{_fmt_num(s_row.get('standard_error'))} | {_fmt_p(s_row.get('raw_p'))} | "
                f"{_fmt_p(s_row.get('holm_p'))} | {_fmt_ci(s_row.get('bootstrap_ci'))} |"
            )

        contrasts = core_h1.get("contrasts") or {}
        if contrasts:
            lines.extend(
                [
                    "",
                    "### 1.2 Mechanistic Heterogeneity Contrasts (Holm-Adjusted with Global)",
                    "",
                    "| Contrast | Estimate | SE | raw_p | holm_p | 95% Marginal CI | 95% Simultaneous max-|t| CI |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for c_name, c_row in contrasts.items():
                lines.append(
                    f"| `{c_name}` | {_fmt_num(c_row.get('estimate'))} | {_fmt_num(c_row.get('standard_error'))} | "
                    f"{_fmt_p(c_row.get('raw_p'))} | {_fmt_p(c_row.get('holm_p'))} | "
                    f"{_fmt_ci(c_row.get('marginal_ci'))} | {_fmt_ci(c_row.get('max_t_simultaneous_ci'))} |"
                )
        elif small_n_fb:
            lines.extend(
                [
                    "",
                    "### 1.2 Small-N Fallback Heterogeneity Contrasts (`N < 4`)",
                    "",
                    "| Contrast | N | Estimate | SE | raw_p | holm_p | 95% Boot CI |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for c_name, c_row in small_n_fb.items():
                lines.append(
                    f"| `{c_name}` | {c_row.get('n_datasets', 0)} | {_fmt_num(c_row.get('estimate'))} | "
                    f"{_fmt_num(c_row.get('standard_error'))} | {_fmt_p(c_row.get('raw_p'))} | "
                    f"{_fmt_p(c_row.get('holm_p'))} | {_fmt_ci(c_row.get('bootstrap_ci'))} |"
                )

    if four_h1 is not None:
        fg = four_h1["global"]
        lines.extend(
            [
                "",
                "### 1.3 Full 4-Sampler Complete-Case Reference (`SMOTE, ADASYN, ROS, RUS`)",
                "",
                f"- **N complete-case datasets:** `{four_h1['n_datasets']}` | **Policy:** `{four_h1.get('multiplicity_policy')}` | **Global Delta_AUPRC:** `{_fmt_num(fg.get('estimate'))}` | **raw_p:** `{_fmt_p(fg.get('raw_p'))}` | **holm_p:** `{_fmt_p(fg.get('holm_p'))}` | **95% Boot CI:** `{_fmt_ci(fg.get('bootstrap_ci'))}`",
            ]
        )

    # 2. Between-dataset heterogeneity
    lines.extend(
        [
            "",
            "## 2. Between-Dataset Heterogeneity Decomposition ($\\hat{\\tau}^2$, $\\text{MS}_{\\text{dentro}}$, $I^2_{\\text{CV}}$, $\\text{IP}_{95\\%}$)",
            "",
            "| Scope | N | Mean | $\\hat{\\tau}$ | $\\text{MS}_{\\text{dentro}}$ | $I^2_{\\text{CV}}$ | 95% Prediction Interval | Median [IQR] | Min / Max | Pos/Neg |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    het_rows: List[Tuple[str, Mapping[str, Any]]] = []
    if het.get("core_global"):
        het_rows.append(("CORE_GLOBAL", het["core_global"]))
    for s_name, h_row in (het.get("by_sampler") or {}).items():
        het_rows.append((s_name, h_row))
    for lbl, h_row in het_rows:
        if h_row.get("status") != "EVALUATED":
            lines.append(f"| `{lbl}` | {h_row.get('n_datasets', 0)} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        i2_pct = f"{100.0 * float(h_row['i2_cv_fraction']):.1f}%" if h_row.get("i2_cv_fraction") is not None else "n/a"
        med_iqr = f"{_fmt_num(h_row.get('median'), 4)} [{_fmt_num(h_row.get('iqr'), 4)}]"
        min_max = f"{_fmt_num(h_row.get('min'), 4)} / {_fmt_num(h_row.get('max'), 4)}"
        pos_neg = f"{h_row.get('n_positive', 0)}/{h_row.get('n_negative', 0)}"
        lines.append(
            f"| `{lbl}` | {h_row['n_datasets']} | {_fmt_num(h_row.get('grand_mean'), 5)} | "
            f"{_fmt_num(h_row.get('tau'), 5)} | {_fmt_num(h_row.get('ms_within_cv'), 6)} | "
            f"{i2_pct} | {_fmt_ci(h_row.get('prediction_interval_95'), 5)} | {med_iqr} | {min_max} | {pos_neg} |"
        )

    # 3. Conditional ADASYN
    if cond_adasyn is not None:
        lines.extend(["", "## 3. Conditional `ADASYN` Applicable Subset", ""])
        if cond_adasyn.get("status") == "EVALUATED":
            lines.append(
                f"- **Applicable:** `{cond_adasyn['n_completed_adasyn']}/{n_elig}` | **Estimate:** `{_fmt_num(cond_adasyn.get('estimate'))}` | **raw_p:** `{_fmt_p(cond_adasyn.get('raw_p'))}` | **95% Boot CI:** `{_fmt_ci(cond_adasyn.get('bootstrap_ci'))}`"
            )
        else:
            lines.append(
                f"- **Status:** `{cond_adasyn.get('status')}` (`{cond_adasyn.get('n_completed_adasyn', 0)}/{n_elig}` completed)"
            )

    # 4. ADASYN MNAR Attrition Audit
    if adasyn_attr is not None:
        lines.extend(
            [
                "",
                "## 4. `ADASYN` MNAR Attrition Audit",
                "",
                f"- **Status:** `{adasyn_attr.get('status')}` | **MNAR risk flagged:** `{adasyn_attr.get('mnar_risk_flagged')}`",
            ]
        )
        b_smd = adasyn_attr.get("baseline_auprc_smd")
        if isinstance(b_smd, Mapping):
            lines.append(
                f"- **`R0_NONE` Baseline AUPRC SMD (completed vs failed):** `{_fmt_num(b_smd.get('smd'), 3)}` "
                f"(completed=`{_fmt_num(b_smd.get('completed_mean'), 4)}`, failed=`{_fmt_num(b_smd.get('excluded_mean'), 4)}`)"
            )

    # 5. effective_k Parity Audit
    if eff_k is not None:
        lines.extend(
            [
                "",
                "## 5. `effective_k` Parity Audit",
                "",
                f"- **Parity pass:** `{eff_k.get('parity_pass')}` | **Max |mean delta|:** `{_fmt_num(eff_k.get('max_abs_mean_delta_effective_k'), 6)}` | "
                f"**Truncation E1/E2:** `{_fmt_num(eff_k.get('overall_truncation_rate_e1'), 4)}` / `{_fmt_num(eff_k.get('overall_truncation_rate_e2'), 4)}`",
            ]
        )

    # 6. Route-0 Contrasts
    core_r0 = r0_c.get("core") or {}
    cw_none = r0_c.get("r0_cw_vs_r0_none") or {}
    r0_bases = r0_c.get("r0_baselines") or {}
    if core_r0 or cw_none:
        lines.extend(["", "## 6. Exploratory Baseline Contrasts (`R0_NONE` & `R0_CW`)", ""])
        if r0_bases:
            b_n = r0_bases.get("r0_none_auprc", {})
            b_cw = r0_bases.get("r0_cw_auprc", {})
            b_nr = r0_bases.get("r0_none_rocauc", {})
            lines.append(
                f"- **Deduplicated Baselines:** `R0_NONE` AUPRC=`{_fmt_num(b_n.get('estimate'), 4)}` (ROC-AUC=`{_fmt_num(b_nr.get('estimate'), 4)}`) | `R0_CW` AUPRC=`{_fmt_num(b_cw.get('estimate'), 4)}`"
            )
        if cw_none:
            cw_a = cw_none.get("auprc", {})
            cw_an = cw_none.get("auprc_norm", {})
            cw_r = cw_none.get("rocauc", {})
            lines.append(
                f"- **Deduplicated `R0_CW - R0_NONE`** (`n_ds={cw_a.get('n_datasets', 0)}`, `contexts/ds={cw_none.get('deduplicated_contexts_per_dataset', 0)}`): "
                f"Delta_AUPRC=`{_fmt_num(cw_a.get('estimate'))}` (p=`{_fmt_p(cw_a.get('raw_p'))}`, CI=`{_fmt_ci(cw_a.get('bootstrap_ci'))}`) | "
                f"Delta_AUPRC_norm=`{_fmt_num(cw_an.get('estimate'))}` | Delta_ROC_AUC=`{_fmt_num(cw_r.get('estimate'))}`"
            )
        lines.extend(
            [
                "",
                "| Contrast | Sampler | N | Delta_AUPRC | raw_p | holm_p | 95% Boot CI | Delta_AUPRC_norm | Delta_ROC_AUC |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for c_name, c_obj in core_r0.items():
            ov = c_obj.get("overall", {})
            ov_a, ov_an, ov_r = ov.get("auprc", {}), ov.get("auprc_norm", {}), ov.get("rocauc", {})
            lines.append(
                f"| `{c_name}` | `CORE_MEAN` | {ov_a.get('n_datasets', 0)} | {_fmt_num(ov_a.get('estimate'))} | "
                f"{_fmt_p(ov_a.get('raw_p'))} | — | {_fmt_ci(ov_a.get('bootstrap_ci'))} | "
                f"{_fmt_num(ov_an.get('estimate'))} | {_fmt_num(ov_r.get('estimate'))} |"
            )
            for s_name, s_a in (c_obj.get("by_sampler_auprc") or {}).items():
                s_an = (c_obj.get("by_sampler_auprc_norm") or {}).get(s_name, {})
                s_r = (c_obj.get("by_sampler_rocauc") or {}).get(s_name, {})
                lines.append(
                    f"| `{c_name}` | `{s_name}` | {s_a.get('n_datasets', 0)} | {_fmt_num(s_a.get('estimate'))} | "
                    f"{_fmt_p(s_a.get('raw_p'))} | {_fmt_p(s_a.get('holm_p'))} | {_fmt_ci(s_a.get('bootstrap_ci'))} | "
                    f"{_fmt_num(s_an.get('estimate'))} | {_fmt_num(s_r.get('estimate'))} |"
                )

    # 7. Stratified order effects
    core_strat = strat.get("core") or {}
    if core_strat:
        lines.extend(
            [
                "",
                "## 7. Stratified Order Effects (`E2 - E1` across Core-3) by Selector, `k`, and Classifier",
                "",
                "| Factor | Level | N | Delta_AUPRC | raw_p | holm_p | 95% Boot CI | Delta_AUPRC_norm | Delta_ROC_AUC | E1-R0_NONE | E2-R0_NONE |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for factor, key in (("Selector", "by_selector"), ("k", "by_k"), ("Classifier", "by_classifier")):
            for lvl, row in (core_strat.get(key) or {}).items():
                lines.append(
                    f"| `{factor}` | `{lvl}` | {row.get('n_datasets', 0)} | {_fmt_num(row.get('estimate'))} | "
                    f"{_fmt_p(row.get('raw_p'))} | {_fmt_p(row.get('holm_p'))} | {_fmt_ci(row.get('bootstrap_ci'))} | "
                    f"{_fmt_num((row.get('delta_auprc_norm') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('delta_rocauc') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('e1_minus_r0_none_auprc') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('e2_minus_r0_none_auprc') or {}).get('estimate'))} |"
                )

    # 8. Feature selection stability
    core_stab = stab.get("core") or {}
    if core_stab:
        lines.extend(
            [
                "",
                "## 8. Feature Selection Stability (Nogueira $\\hat{\\Phi}$ & Jaccard `E1-E2`)",
                "",
                "| Route | N | Nogueira Phi | Pairwise Jaccard | Train-Val AUPRC Gap |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r_name in ROUTES:
            rn = (core_stab.get("by_route_nogueira") or {}).get(r_name, {})
            rj = (core_stab.get("by_route_pairwise_jaccard") or {}).get(r_name, {})
            rg = (core_stab.get("train_val_auprc_gap") or {}).get(r_name, {})
            lines.append(
                f"| `{r_name}` | {rn.get('n_datasets', 0)} | {_fmt_num(rn.get('estimate'), 4)} | "
                f"{_fmt_num(rj.get('estimate'), 4)} | {_fmt_num(rg.get('estimate'), 4)} |"
            )
        dnog = (core_stab.get("delta_nogueira_e2_minus_e1") or {}).get("overall", {})
        j12 = (core_stab.get("cross_route_jaccard_e1_e2") or {}).get("overall", {})
        lines.extend(
            [
                "",
                f"- **Core-3 Cross-Route `Jaccard(E1, E2)`:** mean=`{_fmt_num(j12.get('estimate'), 4)}` (median=`{_fmt_num(j12.get('median'), 4)}`) | **`Delta Nogueira (E2 - E1)`:** `{_fmt_num(dnog.get('estimate'), 4)}` (raw_p=`{_fmt_p(dnog.get('raw_p'))}`, CI=`{_fmt_ci(dnog.get('bootstrap_ci'), 4)}`)",
            ]
        )

    # 9. Secondary calibration audit (Sections 8.1 & 8.2 in BENCHMARK_REPORT naming preserved as subsections)
    if cal_audit:
        lines.extend(
            [
                "",
                "## 9. Secondary Probabilistic Calibration Audit (`LR` & `RF` Raw vs. Fold-Local Analytic Prior-Shift)",
                "",
            ]
        )
        if cal_audit.get("applicable"):
            lines.append(
                f"- **Scope:** `{cal_audit.get('n_calibration_applicable_tasks')}/{cal_audit.get('n_total_core_tasks')}` Core-3 tasks "
                f"(`included={cal_audit.get('included_classifiers')}`, `excluded={cal_audit.get('excluded_classifiers')}` via `{cal_audit.get('exclusion_reason_non_probabilistic')}`)."
            )
            cal_core = cal_audit.get("core") or {}
            lines.extend(
                [
                    "",
                    "### 9.1 Route Calibration Summary (Raw vs. Prior-Shift, with STRATOS L2 Slope)",
                    "",
                    "| Group | Route | Mode | Brier | BSS | CITL (med) | Cal Slope MLE (med) | STRATOS Slope (med) | Ridge Rate | ECE(q) |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for r_name in ROUTES:
                re_entry = (cal_core.get("by_route") or {}).get(r_name, {})
                for mode_k in ("raw", "prior_shift"):
                    m = re_entry.get(mode_k) or {}
                    lines.append(
                        f"| `CORE` | `{r_name}` | `{mode_k}` | {_fmt_num(m.get('brier'), 4)} | "
                        f"{_fmt_num(m.get('bss'), 4)} | {_fmt_num(m.get('citl_median'), 4)} | "
                        f"{_fmt_num(m.get('cal_slope_median'), 4)} | {_fmt_num(m.get('cal_slope_stratos_median'), 4)} | "
                        f"{_fmt_num(m.get('cal_slope_stratos_ridge_rate'), 2)} | {_fmt_num(m.get('ece_quantile'), 4)} |"
                    )
            by_clf = cal_core.get("by_classifier_route") or {}
            if by_clf:
                lines.extend(
                    [
                        "",
                        "### 9.2 Classifier Calibration Breakdown (`LR` vs. `RF`, Raw vs. Prior-Shift)",
                        "",
                        "| Classifier | Route | Mode | Brier | BSS | CITL (med) | Cal Slope MLE (med) | STRATOS Slope (med) | ECE(q) | PS Gain BSS |",
                        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                    ]
                )
                for clf_k, r_map in by_clf.items():
                    for r_name in ROUTES:
                        re_entry = (r_map or {}).get(r_name, {})
                        gain_ps = re_entry.get("recalibration_gain_bss_mean")
                        for mode_k in ("raw", "prior_shift"):
                            m = re_entry.get(mode_k) or {}
                            gain_str = (
                                _fmt_num(gain_ps, 4)
                                if (mode_k == "prior_shift" and r_name != "R0_NONE")
                                else "—"
                            )
                            lines.append(
                                f"| `{clf_k}` | `{r_name}` | `{mode_k}` | {_fmt_num(m.get('brier'), 4)} | "
                                f"{_fmt_num(m.get('bss'), 4)} | {_fmt_num(m.get('citl_median'), 4)} | "
                                f"{_fmt_num(m.get('cal_slope_median'), 4)} | {_fmt_num(m.get('cal_slope_stratos_median'), 4)} | "
                                f"{_fmt_num(m.get('ece_quantile'), 4)} | {gain_str} |"
                            )
        else:
            lines.append(
                f"- **Status:** Not applicable (`{cal_audit.get('exclusion_reason_non_probabilistic')}`)"
            )

    # 10. Runtime summary
    rt_core = rt_sum.get("core") or {}
    if rt_core:
        lines.extend(
            [
                "",
                "## 10. Computational Runtime Audit",
                "",
                "| Route | Mean Total (ms) | Median Total (ms) | Mean Fold (ms) | Mean Resample (ms) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r_name in ROUTES:
            rr = (rt_core.get("by_route") or {}).get(r_name, {})
            tot = rr.get("total_ms") or {}
            fld = rr.get("mean_fold_ms") or {}
            rsm = rr.get("mean_resample_ms") or {}
            lines.append(
                f"| `{r_name}` | {_fmt_num(tot.get('estimate'), 2)} | {_fmt_num(tot.get('median'), 2)} | "
                f"{_fmt_num(fld.get('estimate'), 2)} | {_fmt_num(rsm.get('estimate'), 2)} |"
            )
        ratio_ov = (rt_core.get("ratio_total_ms_e2_over_e1") or {}).get("overall", {})
        delta_ov = (rt_core.get("delta_total_ms_e2_minus_e1") or {}).get("overall", {})
        lines.append(
            f"- **Core-3 Paired `E2 - E1` Runtime:** `Delta={_fmt_num(delta_ov.get('estimate'), 2)} ms` | **`E2 / E1` Ratio:** mean=`{_fmt_num(ratio_ov.get('estimate'), 3)}` (median=`{_fmt_num(ratio_ov.get('median'), 3)}`)"
        )

    # 11. 5D Operational Trade-off Matrix
    if tradeoff:
        lines.extend(
            [
                "",
                "## 11. Five-Dimensional Operational Trade-off Matrix by Sampler",
                "",
                "| Sampler | Scope | N | Delta_AUPRC (Order) | Tau | E2 - R0_NONE | E2 PS BSS (`LR`/`RF`) | Delta Nogueira | Jaccard(`E1`,`E2`) | Runtime `E2/E1` |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s_name, row in tradeoff.items():
            lines.append(
                f"| `{s_name}` | `{row.get('scope')}` | {row.get('n_datasets', 0)} | "
                f"{_fmt_num(row.get('delta_auprc'), 5)} | {_fmt_num(row.get('heterogeneity_tau'), 5)} | "
                f"{_fmt_num(row.get('e2_minus_r0_none_auprc'), 5)} | {_fmt_num(row.get('e2_ps_bss'), 4)} | "
                f"{_fmt_num(row.get('delta_nogueira_e2_minus_e1'), 4)} | "
                f"{_fmt_num(row.get('cross_route_jaccard_e1_e2'), 4)} | "
                f"{_fmt_num(row.get('runtime_ratio_e2_over_e1'), 3)} |"
            )

    # 12. Cohort diagnostics & IR sensitivity stratum
    per_ds = ds_diag.get("per_dataset") or []
    if per_ds:
        lines.extend(
            [
                "",
                "## 12. Cohort Diagnostics, Welch Volume Safeguard & `IR` Sensitivity Stratum",
                "",
                f"- **Volume baseline evaluated:** `{ds_diag.get('n_volume_evaluated', 0)}/{ds_diag.get('n_datasets', 0)}` datasets | **E2+RUS rank-deficient (any k):** `{ds_diag.get('n_e2_rus_rank_deficient_any_k', 0)}/{ds_diag.get('n_datasets', 0)}` datasets",
                "",
                "| Dataset | n | p | p/n | n_min | Min EPV | Riley (k=8) | Redundant |r|>0.90 | Vol Status | Vol AUPRC | R0_NONE AUPRC |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in per_ds:
            epv_vals = list((row.get("epv_by_k") or {}).values())
            min_epv = min(epv_vals) if epv_vals else None
            riley_ref = (row.get("riley_min_n_by_k") or {}).get("8", row.get("riley_min_n_5_predictors"))
            lines.append(
                f"| `{row['dataset_id']}` | {row['n_samples']} | {row['n_features']} | "
                f"{_fmt_num(row.get('p_over_n'), 2)} | {row['n_minority']} | {_fmt_num(min_epv, 2)} | "
                f"{riley_ref if riley_ref is not None else 'n/a'} | "
                f"{_fmt_num(row.get('collinearity_redundant_feature_fraction_90'), 2)} | "
                f"`{row.get('volume_status')}` | {_fmt_num(row.get('volume_baseline_auprc'), 4)} | "
                f"{_fmt_num(row.get('r0_none_auprc_precal_mean'), 4)} |"
            )

    if isinstance(ir_sens, Mapping):
        thresh = float(ir_sens.get("threshold", 1.85))
        lines.extend(
            [
                "",
                f"### 12.1 Pre-Specified Imbalance Sensitivity Stratum (`IR >= {thresh:.2f}`)",
                "",
                f"- **Status:** `{ir_sens.get('status')}` | **`IR >= {thresh:.2f}` datasets:** `{ir_sens.get('n_datasets', 0)}` | **Mild (`IR < {thresh:.2f}`):** `{ir_sens.get('mild_imbalance_n_datasets', 0)}`",
            ]
        )
        sub_h1 = ir_sens.get("core_h1_inference")
        if ir_sens.get("status") == "EVALUATED" and isinstance(sub_h1, Mapping):
            sg = sub_h1.get("global") or {}
            lines.append(
                f"- **Stratum Global `Delta_AUPRC`:** `{_fmt_num(sg.get('estimate'))}` (raw_p=`{_fmt_p(sg.get('raw_p'))}`, holm_p=`{_fmt_p(sg.get('holm_p'))}`, 95% Boot CI=`{_fmt_ci(sg.get('bootstrap_ci'))}`)"
            )
        sp = ir_sens.get("spearman_ir_vs_delta_auprc")
        if isinstance(sp, Mapping):
            lines.append(
                f"- **Exploratory Spearman (`Delta_AUPRC` vs `IR`, N={sp.get('n_datasets')}):** `rho={_fmt_num(sp.get('rho'), 4)}` (`p={_fmt_p(sp.get('p_value'))}`)"
            )

    if isinstance(ir_strat, Mapping):
        strata = ir_strat.get("strata") or {}
        min_ir_val = float(ir_strat.get("min_imbalance_ratio", 1.15))
        if strata:
            lines.extend(
                [
                    "",
                    "### 12.2 Pre-Specified IR Stratified Analysis, Structural-Zero & GBM Overlap Audit (`v6.0`)",
                    "",
                    "| IR Stratum | Datasets | Status | Core-3 Global `Delta_AUPRC` | Raw p | Holm p | 95% Boot CI | SMOTE | ROS | RUS |",
                    "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
                ]
            )
            labels = [
                ("low_imbalance_lt_1_50", f"`{min_ir_val:.2f} <= IR < 1.50` (Low Imbalance)"),
                ("mild_1_50_to_1_85", "`1.50 <= IR < 1.85` (Mild)"),
                ("moderate_severe_ge_1_85", "`IR >= 1.85` (Moderate/Severe)"),
                ("v52_parity_ge_1_50", "`IR >= 1.50` (`v5.2` Parity)"),
            ]
            for key, label in labels:
                entry = strata.get(key)
                if not isinstance(entry, Mapping):
                    continue
                sh1 = entry.get("core_h1_inference") or {}
                sg = sh1.get("global") or {}
                pm = entry.get("per_sampler_mean_delta_auprc") or {}
                lines.append(
                    f"| {label} | {entry.get('n_datasets', 0)} | `{entry.get('status')}` | "
                    f"{_fmt_num(sg.get('estimate'))} | {_fmt_p(sg.get('raw_p'))} | {_fmt_p(sg.get('holm_p'))} | "
                    f"{_fmt_ci(sg.get('bootstrap_ci'))} | {_fmt_num(pm.get('SMOTE'))} | "
                    f"{_fmt_num(pm.get('ROS'))} | {_fmt_num(pm.get('RUS'))} |"
                )
        sp_map = ir_strat.get("spearman_by_sampler") or {}
        if sp_map:
            sp_parts = []
            for s_key in ("CORE_GLOBAL", "SMOTE", "ROS", "RUS", "ADASYN"):
                s_val = sp_map.get(s_key)
                if isinstance(s_val, Mapping):
                    sp_parts.append(
                        f"`{s_key}`: `rho={_fmt_num(s_val.get('rho'), 4)}` (`p={_fmt_p(s_val.get('p_value'))}`, N={s_val.get('n_datasets')})"
                    )
            if sp_parts:
                lines.append("")
                lines.append("- **Spearman `Delta_AUPRC` vs `IR` by Sampler:** " + " | ".join(sp_parts))
        ov = ir_strat.get("brats_upenn_overlap_sensitivity") or {}
        if ov.get("status") == "EVALUATED":
            lines.append("")
            for sub_key, sub_lbl in (
                ("excluding_UPENN_GBM", "Excl. `UPENN-GBM`"),
                ("excluding_BraTS_2021", "Excl. `BraTS-2021`"),
            ):
                sub_e = ov.get(sub_key) or {}
                sub_g = ((sub_e.get("core_h1_inference") or {}).get("global")) or {}
                lines.append(
                    f"- **GBM Overlap Sensitivity ({sub_lbl}, N={sub_e.get('n_datasets', 0)}):** "
                    f"Core-3 Global `Delta_AUPRC={_fmt_num(sub_g.get('estimate'))}` "
                    f"(raw_p=`{_fmt_p(sub_g.get('raw_p'))}`, holm_p=`{_fmt_p(sub_g.get('holm_p'))}`, "
                    f"95% Boot CI=`{_fmt_ci(sub_g.get('bootstrap_ci'))}`)"
                )
        elif ov.get("status") == "RESOLVED_PRE_MANIFEST_SINGLE_COHORT_ONLY":
            present_str = ", ".join(f"`{x}`" for x in (ov.get("present_datasets") or []))
            lines.append("")
            lines.append(
                f"- **GBM Overlap Audit (`BraTS-2021`/`UPENN-GBM`):** `RESOLVED_PRE_MANIFEST_SINGLE_COHORT_ONLY` "
                f"(only {present_str} present under `IR >= {min_ir_val:.2f}`; zero subject overlap)."
            )

    sz_audit = payload.get("structural_zero_resampling_audit")
    if isinstance(sz_audit, Mapping) and sz_audit.get("status") == "EVALUATED":
        lines.append("")
        lines.append(
            f"- **Structural-Zero Resampling Audit (Outer Folds):** "
            f"`{sz_audit.get('any_structural_zero_folds', 0)}/{sz_audit.get('total_folds', 0)}` folds "
            f"(`{100.0 * float(sz_audit.get('any_structural_zero_rate', 0.0)):.3f}%`, "
            f"E1=`{sz_audit.get('e1_structural_zero_folds', 0)}`, E2=`{sz_audit.get('e2_structural_zero_folds', 0)}`)"
        )
        ds_sz = sz_audit.get("datasets_with_structural_zero") or []
        if ds_sz:
            parts = [
                f"`{r['dataset_id']}` ({r['any_structural_zero_folds']}/{r['n_folds']})"
                for r in ds_sz
            ]
            lines.append("  - Datasets with structural-zero outer folds: " + ", ".join(parts))

    return "\n".join(lines) + "\n"


def analyze_authenticated_confirmatory_run(
    *,
    config: Mapping[str, Any],
    manifest_path: Path,
    cache_dir: Path,
    frozen_candidates_path: Path,
    execution_index_path: Path,
    artifacts_root: Path,
    project_root: Path,
    output_dir: Path,
    bootstrap_draws: int = 99_999,
    seed: int = 20_260_914,
    strict_release: bool = False,
    sensitivity_ir_threshold: float = 1.85,
    source_artifacts_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Authenticate completed H1 Slurm artifacts and run complete v6.0 confirmatory statistical analysis."""
    t0 = time.perf_counter()
    art_root = Path(artifacts_root).resolve()
    proj_root = Path(project_root).resolve()
    man_path = Path(manifest_path).resolve()
    c_dir = Path(cache_dir).resolve()
    froz_path = Path(frozen_candidates_path).resolve()
    idx_path = Path(execution_index_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    inf_cfg = config.get("inference", {})
    alpha = float(inf_cfg.get("alpha", 0.05) or 0.05)
    core_samplers = tuple(str(s).upper() for s in inf_cfg.get("core_samplers", H1_CORE_SAMPLERS))
    sec_samplers = tuple(
        str(s).upper() for s in inf_cfg.get("conditional_secondary_samplers", H1_SECONDARY_SAMPLERS)
    )
    min_ds = int(inf_cfg.get("min_complete_datasets", 2))
    mult_policy = str(inf_cfg.get("multiplicity_policy", "HOLM_FOUR_RAW_PVALUES"))
    cluster_by_fam = (
        str(config.get("eligibility", {}).get("dataset_family_definition", "")).strip()
        != "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP"
    )

    # Step A: Fail-closed provenance validation (hashes, pairing, OOF parity, baseline digest parity)
    prov = load_decoupled_h1_provenance(
        froz_path,
        idx_path,
        config=config,
        manifest_path=man_path,
        cache_dir=c_dir,
        project_root=proj_root,
        expected_source_revision=None,
        core_samplers=core_samplers,
        secondary_samplers=sec_samplers,
        min_datasets=min_ds,
        require_strict_governance=strict_release,
        source_artifacts_root=source_artifacts_root,
    )

    # Step B: Extract authenticated summary_*.json and traces_*.tsv referenced ONLY by execution_index.json
    idx_payload = _verify_and_read_json(idx_path, None, "execution_index")
    manifest_df = pd.read_csv(man_path, dtype=str, keep_default_na=False).set_index("dataset_id")
    eligible_ids = [
        str(ds)
        for ds in manifest_df.index
        if str(manifest_df.loc[ds, "overlap_status"]).strip().upper() != "EXCLUDED_PRIMARY"
    ]

    rich_rows: List[Dict[str, Any]] = []
    repeat_rows: List[Dict[str, Any]] = []
    trace_frames_success: List[pd.DataFrame] = []
    trace_frames_failed: List[pd.DataFrame] = []
    baseline_r0_by_dataset: Dict[str, List[float]] = {}
    dataset_diagnostics_by_id: Dict[str, Dict[str, Any]] = {}

    for entry in idx_payload["executions"]:
        ds_id = str(entry["dataset_id"])
        cohort_fam = str(manifest_df.loc[ds_id, "cohort_family"]).strip()
        ctx = entry["context"]
        status = entry["terminal_status"]
        term_rel = entry["terminal"]["path"]
        term_path = (art_root / term_rel).resolve()
        if art_root not in term_path.parents:
            raise ConfirmatoryAnalysisError(f"Ruta terminal fuera de artifacts_root: {term_rel}")
        marker = _verify_and_read_json(term_path, entry["terminal"]["sha256"], "terminal_marker")

        if status == "FAILED":
            partial = entry.get("partial_artifacts") or {}
            if "traces" in partial:
                p_traces = (art_root / partial["traces"]["path"]).resolve()
                df_pt = _verify_and_read_tsv(p_traces, partial["traces"]["sha256"], "partial_traces")
                if not df_pt.empty:
                    trace_frames_failed.append(df_pt)
            rich_rows.append(
                {
                    "dataset_id": ds_id,
                    "cohort_family": cohort_fam,
                    "sampler": str(ctx["sampler"]).upper(),
                    "selector": str(ctx["selector"]).upper(),
                    "k": int(ctx["k"]),
                    "classifier": str(ctx["classifier"]).upper(),
                    "status": "FAILED",
                    "experimental_unit": "dataset",
                    "Delta_AUPRC": np.nan,
                    "failure_stage": marker.get("failure_stage"),
                    "failure_type": marker.get("failure_type"),
                }
            )
            continue

        cid = str(entry["config_id"])
        sum_path = term_path.parent.parent / "summary" / f"summary_{cid}.json"
        tr_path = term_path.parent.parent / "raw" / f"traces_{cid}.tsv"
        summary = _verify_and_read_json(sum_path, marker.get("summary_sha256"), f"summary:{cid}")
        tr_df = _verify_and_read_tsv(tr_path, marker.get("traces_sha256"), f"traces:{cid}")
        if not tr_df.empty:
            trace_frames_success.append(tr_df)

        row, task_reps = _extract_rich_row_and_repeat_records(
            entry=entry, summary=summary, cohort_family=cohort_fam
        )
        rich_rows.append(row)
        repeat_rows.extend(task_reps)

        r0_val = _safe_float(row.get("r0_none_auprc_precal"))
        if r0_val is not None:
            baseline_r0_by_dataset.setdefault(ds_id, []).append(r0_val)

        if ds_id not in dataset_diagnostics_by_id:
            dataset_diagnostics_by_id[ds_id] = {
                "table_diagnostics": dict(summary.get("dataset_diagnostics") or {}),
                "volume_safeguard": dict(summary.get("volume_baseline_safeguard") or {}),
            }

    rich_df = pd.DataFrame(rich_rows)
    repeat_df = pd.DataFrame(repeat_rows) if repeat_rows else pd.DataFrame(
        columns=["dataset_id", "cohort_family", "sampler", "selector", "k", "classifier", "repeat", "Delta_AUPRC"]
    )
    selectors = tuple(str(s).upper() for s in config["search_space"]["selectors"])
    k_values = tuple(int(k) for k in config["search_space"]["k_values"])
    classifiers = tuple(
        str(name).upper()
        for name, spec in config["models"].items()
        if isinstance(spec, Mapping) and spec.get("inclusion") == "INCLUDED"
    )
    core_in_run = [s for s in core_samplers if s in set(rich_df["sampler"])] or list(core_samplers)
    all_samplers_set = set(rich_df["sampler"].astype(str).str.upper())

    core_ctx = rich_df.loc[
        rich_df["dataset_id"].isin(prov.core_selected_dataset_ids)
        & rich_df["sampler"].isin(core_in_run)
        & rich_df["status"].eq("SUCCESS")
    ].copy()
    sec_ctx_map: Dict[str, pd.DataFrame] = {}
    for sec_s in sec_samplers:
        comp_ids = prov.secondary_completed_dataset_ids.get(sec_s, ())
        sec_ctx_map[sec_s] = rich_df.loc[
            rich_df["dataset_id"].isin(comp_ids)
            & rich_df["sampler"].eq(sec_s)
            & rich_df["status"].eq("SUCCESS")
        ].copy()
    adasyn_ctx = sec_ctx_map.get("ADASYN")

    boot_n = min(max(999, int(bootstrap_draws)), 99_999)

    # Step C1: Primary Core-3 inference & fallback
    core_eff = prov.core_sampler_effects
    core_h1_inference: Optional[Dict[str, Any]] = None
    small_n_fallback_contrasts: Optional[Dict[str, Any]] = None
    if len(prov.core_selected_dataset_ids) >= 2 and len(core_in_run) >= 2:
        n_core_clusters = (
            int(core_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
            if cluster_by_fam and "cohort_family" in core_eff.columns
            else int(len(prov.core_selected_dataset_ids))
        )
        used_holm = False
        if n_core_clusters >= 4 and mult_policy == "HOLM_FOUR_RAW_PVALUES":
            try:
                core_h1_inference = run_h1_dataset_level_inference(
                    core_eff,
                    samplers=core_in_run,
                    design_size=None,
                    alpha=alpha,
                    bootstrap_draws=boot_n,
                    seed=seed,
                    cluster_by_cohort_family=cluster_by_fam,
                    multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                )
                used_holm = True
            except ConfirmatoryInferenceError:
                used_holm = False
        if not used_holm:
            core_h1_inference = run_h1_dataset_level_inference(
                core_eff,
                samplers=core_in_run,
                design_size=None,
                alpha=alpha,
                bootstrap_draws=boot_n,
                seed=seed,
                cluster_by_cohort_family=cluster_by_fam,
                multiplicity_policy="NONE_SINGLE_PRIMARY",
            )
            piv = core_eff.pivot(index="dataset_id", columns="sampler", values="Delta_AUPRC")
            over_cols = [s for s in ("SMOTE", "ADASYN", "ROS") if s in piv.columns]
            if "RUS" in piv.columns and over_cols:
                fb_df = pd.DataFrame(
                    {
                        "dataset_id": piv.index.astype(str),
                        "GLOBAL_ORDER_EFFECT": piv.mean(axis=1).to_numpy(dtype=float),
                        "OVERSAMPLING_MINUS_RUS": (piv[over_cols].mean(axis=1) - piv["RUS"]).to_numpy(dtype=float),
                    }
                )
                small_n_fallback_contrasts = apply_holm_to_summary_dict(
                    {
                        "GLOBAL_ORDER_EFFECT": summarize_dataset_level_effects(
                            fb_df, "GLOBAL_ORDER_EFFECT", alpha=alpha, bootstrap_draws=boot_n, seed=seed
                        ),
                        "OVERSAMPLING_MINUS_RUS": summarize_dataset_level_effects(
                            fb_df, "OVERSAMPLING_MINUS_RUS", alpha=alpha, bootstrap_draws=boot_n, seed=seed
                        ),
                    },
                    alpha=alpha,
                    family_name="SMALL_N_FALLBACK_HOLM_2",
                )

    # Full 4-sampler complete-case reference
    four_eff = prov.four_sampler_complete_effects
    all_4_ids = (
        sorted(four_eff["dataset_id"].astype(str).unique().tolist()) if not four_eff.empty else []
    )
    four_sampler_inference: Optional[Dict[str, Any]] = None
    if len(all_4_ids) >= 2 and all_samplers_set.issuperset({"SMOTE", "ADASYN", "ROS", "RUS"}):
        n_four_clusters = len(all_4_ids)
        used_4_holm = False
        if n_four_clusters >= 4 and mult_policy == "HOLM_FOUR_RAW_PVALUES":
            try:
                four_sampler_inference = run_h1_dataset_level_inference(
                    four_eff,
                    samplers=("SMOTE", "ADASYN", "ROS", "RUS"),
                    design_size=None,
                    alpha=alpha,
                    bootstrap_draws=boot_n,
                    seed=seed,
                    cluster_by_cohort_family=cluster_by_fam,
                    multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                )
                used_4_holm = True
            except ConfirmatoryInferenceError:
                used_4_holm = False
        if not used_4_holm:
            four_sampler_inference = run_h1_dataset_level_inference(
                four_eff,
                samplers=("SMOTE", "ADASYN", "ROS", "RUS"),
                design_size=None,
                alpha=alpha,
                bootstrap_draws=boot_n,
                seed=seed,
                cluster_by_cohort_family=cluster_by_fam,
                multiplicity_policy="NONE_SINGLE_PRIMARY",
            )

    # Step C2: Between-dataset heterogeneity (Core-3 global & per sampler)
    core_rep = repeat_df.loc[
        repeat_df["dataset_id"].isin(prov.core_selected_dataset_ids)
        & repeat_df["sampler"].isin(core_in_run)
    ].copy()
    het_global = compute_between_dataset_heterogeneity(core_rep, alpha=alpha)
    het_by_sampler: Dict[str, Any] = {
        s_name: compute_between_dataset_heterogeneity(
            core_rep.loc[core_rep["sampler"] == s_name], alpha=alpha
        )
        for s_name in core_in_run
    }
    if "ADASYN" in all_samplers_set:
        ada_ids = prov.secondary_completed_dataset_ids.get("ADASYN", ())
        ada_rep = repeat_df.loc[
            repeat_df["dataset_id"].isin(ada_ids) & repeat_df["sampler"].eq("ADASYN")
        ].copy()
        het_by_sampler["ADASYN"] = compute_between_dataset_heterogeneity(ada_rep, alpha=alpha)

    # Step C3: Conditional ADASYN & MNAR attrition audit
    conditional_adasyn: Optional[Dict[str, Any]] = None
    if "ADASYN" in prov.secondary_sampler_effects:
        conditional_adasyn = run_conditional_adasyn_analysis(
            prov.secondary_sampler_effects["ADASYN"],
            total_eligible_datasets=len(eligible_ids),
            alpha=alpha,
            bootstrap_draws=min(boot_n, 19_999),
            seed=seed,
            cluster_by_cohort_family=cluster_by_fam,
        )

    adasyn_attrition_audit: Optional[Dict[str, Any]] = None
    if "ADASYN" in all_samplers_set:
        ada_comp = prov.secondary_completed_dataset_ids.get("ADASYN", ())
        ada_fail = prov.secondary_failed_dataset_ids.get("ADASYN", ())
        meta_rows = []
        for ds_id in eligible_ids:
            m_row = manifest_df.loc[ds_id]
            meta_rows.append(
                {
                    "dataset_id": ds_id,
                    "n_samples": float(m_row["n_samples"]),
                    "n_minority": float(min(int(m_row["n_positives"]), int(m_row["n_samples"]) - int(m_row["n_positives"]))),
                    "n_features": float(m_row["n_features"]),
                    "imbalance_ratio": float(m_row["imbalance_ratio"]),
                    "p_over_n": float(m_row["p_over_n_ratio"]),
                }
            )
        meta_df = pd.DataFrame(meta_rows)
        baseline_map = {ds: float(np.mean(vals)) for ds, vals in baseline_r0_by_dataset.items() if vals}
        fail_records_df = rich_df.loc[rich_df["status"] != "SUCCESS"].copy()
        if ada_comp:
            adasyn_attrition_audit = audit_observed_dataset_attrition(
                meta_df,
                completed_dataset_ids=ada_comp,
                excluded_dataset_ids=ada_fail,
                failure_records=fail_records_df if not fail_records_df.empty else None,
                baseline_auprc=baseline_map if len(baseline_map) >= 2 else None,
            )

    # Step C4: effective_k parity audit & structural-zero resampling audit
    effective_k_audit: Optional[Dict[str, Any]] = None
    structural_zero_audit: Dict[str, Any] = {"status": "NO_TRACES", "total_folds": 0}
    if trace_frames_success:
        traces_all = pd.concat(trace_frames_success, ignore_index=True)
        succ_traces = traces_all.loc[traces_all["bundle_status"].astype(str) == "SUCCESS"]
        if not succ_traces.empty:
            effective_k_audit = audit_effective_k_asymmetry(succ_traces)
            structural_zero_audit = _audit_structural_zero_resampling(succ_traces)

    # Step C5-C11: Secondary block, 5D trade-off, IR sensitivity
    secondary = _compute_secondary_block(
        core_ctx=core_ctx,
        adasyn_ctx=adasyn_ctx,
        core_in_run=core_in_run,
        selectors=selectors,
        k_values=k_values,
        classifiers=classifiers,
        dataset_diagnostics_by_id=dataset_diagnostics_by_id,
        bootstrap_draws=min(boot_n, 19_999),
        master_seed=seed,
        cluster_by_cohort_family=cluster_by_fam,
        alpha=alpha,
    )
    tradeoff_5d = _build_5d_tradeoff_matrix(
        core_ctx=core_ctx,
        adasyn_ctx=adasyn_ctx,
        core_h1_inference=core_h1_inference,
        conditional_adasyn=conditional_adasyn,
        heterogeneity_by_sampler=het_by_sampler,
        secondary=secondary,
        core_in_run=core_in_run,
        has_adasyn="ADASYN" in all_samplers_set,
    )
    ir_sensitivity = _compute_ir_sensitivity_stratum(
        core_eff=core_eff,
        core_in_run=core_in_run,
        manifest_df=manifest_df,
        threshold=float(sensitivity_ir_threshold),
        bootstrap_draws=min(boot_n, 19_999),
        seed=seed,
        cluster_by_cohort_family=cluster_by_fam,
        multiplicity_policy=mult_policy,
        alpha=alpha,
    )
    min_ir_cfg = float(config.get("eligibility", {}).get("min_imbalance_ratio", 1.15))
    ir_stratified_analysis = _compute_ir_stratified_and_overlap_audit(
        core_eff=core_eff,
        adasyn_eff=prov.secondary_sampler_effects.get("ADASYN"),
        core_in_run=core_in_run,
        manifest_df=manifest_df,
        min_imbalance_ratio=min_ir_cfg,
        sensitivity_ir_threshold=float(sensitivity_ir_threshold),
        bootstrap_draws=min(boot_n, 19_999),
        seed=seed,
        cluster_by_cohort_family=cluster_by_fam,
        multiplicity_policy=mult_policy,
        alpha=alpha,
    )

    # Dataset summary table
    ds_summary_rows: List[Dict[str, Any]] = []
    core_piv = (
        core_eff.pivot(index="dataset_id", columns="sampler", values="Delta_AUPRC")
        if not core_eff.empty
        else pd.DataFrame()
    )
    ada_by_ds: Dict[str, float] = {}
    if "ADASYN" in prov.secondary_sampler_effects and not prov.secondary_sampler_effects["ADASYN"].empty:
        for _, r_a in prov.secondary_sampler_effects["ADASYN"].iterrows():
            ada_by_ds[str(r_a["dataset_id"])] = float(r_a["Delta_AUPRC"])

    for ds_id in sorted(prov.core_selected_dataset_ids):
        m_row = manifest_df.loc[ds_id]
        n_tot = int(m_row["n_samples"])
        n_pos = int(m_row["n_positives"])
        n_min = min(n_pos, n_tot - n_pos)
        r0_ap = float(np.mean(baseline_r0_by_dataset[ds_id])) if baseline_r0_by_dataset.get(ds_id) else np.nan
        ds_row_out: Dict[str, Any] = {
            "dataset_id": ds_id,
            "cohort_family": str(m_row["cohort_family"]).strip(),
            "n_samples": n_tot,
            "n_minority": n_min,
            "n_features": int(m_row["n_features"]),
            "imbalance_ratio": float(m_row["imbalance_ratio"]),
            "r0_none_auprc_mean": r0_ap,
            "core3_mean_delta_auprc": (
                float(core_piv.loc[ds_id].mean()) if ds_id in core_piv.index else np.nan
            ),
            "smote_delta_auprc": (
                float(core_piv.loc[ds_id, "SMOTE"])
                if (ds_id in core_piv.index and "SMOTE" in core_piv.columns)
                else np.nan
            ),
            "ros_delta_auprc": (
                float(core_piv.loc[ds_id, "ROS"])
                if (ds_id in core_piv.index and "ROS" in core_piv.columns)
                else np.nan
            ),
            "rus_delta_auprc": (
                float(core_piv.loc[ds_id, "RUS"])
                if (ds_id in core_piv.index and "RUS" in core_piv.columns)
                else np.nan
            ),
            "adasyn_status": "SUCCESS" if ds_id in ada_by_ds else "FAILED_MNAR",
            "adasyn_delta_auprc": ada_by_ds.get(ds_id, np.nan),
        }
        ds_summary_rows.append(ds_row_out)

    # Atomic writes (LF-only, strict JSON)
    proto_ver_str = str(config.get("protocol_version", "6.0"))
    ver_slug = "".join(ch for ch in proto_ver_str if ch.isalnum()) or "60"
    ctx_tsv_path = out_dir / "context_effects_authenticated.tsv"
    ds_tsv_path = out_dir / "dataset_effects_summary.tsv"
    json_path = out_dir / f"confirmatory_analysis_v{ver_slug.lower()}.json"
    md_path = out_dir / f"CONFIRMATORY_REPORT_V{ver_slug.upper()}.md"

    _atomic_write_tsv(ctx_tsv_path, rich_df)
    _atomic_write_tsv(ds_tsv_path, pd.DataFrame(ds_summary_rows))

    analysis_payload = _sanitize_json(
        {
            "schema_version": 1,
            "protocol_version": proto_ver_str,
            "configuration_sha256": prov.audit["configuration_sha256"],
            "manifest_sha256": prov.audit["manifest_sha256"],
            "frozen_candidates_sha256": prov.audit["frozen_candidates_sha256"],
            "execution_index_sha256": prov.audit["execution_index_sha256"],
            "calibration_mode": prov.audit["calibration_mode"],
            "selection_rule": prov.audit["selection_rule"],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "completion_summary": {
                "core_samplers": core_in_run,
                "secondary_samplers": list(sec_samplers),
                "n_eligible_datasets": len(eligible_ids),
                "core_completed_datasets": len(prov.core_selected_dataset_ids),
                "core_failed_datasets": len(prov.core_failed_dataset_ids),
                "all_samplers_completed_datasets": len(all_4_ids),
                "core_selected_dataset_ids": list(prov.core_selected_dataset_ids),
                "secondary_completed_dataset_ids": {
                    k: list(v) for k, v in prov.secondary_completed_dataset_ids.items()
                },
                "secondary_failed_dataset_ids": {
                    k: list(v) for k, v in prov.secondary_failed_dataset_ids.items()
                },
            },
            "core_h1_inference": core_h1_inference,
            "small_n_fallback_contrasts": small_n_fallback_contrasts,
            "four_sampler_complete_case_inference": four_sampler_inference,
            "heterogeneity": {
                "core_global": het_global,
                "by_sampler": het_by_sampler,
            },
            "conditional_adasyn_analysis": conditional_adasyn,
            "adasyn_mnar_attrition_audit": adasyn_attrition_audit,
            "effective_k_parity_audit": effective_k_audit,
            **secondary,
            "tradeoff_matrix_5d": tradeoff_5d,
            "ir_sensitivity_stratum": ir_sensitivity,
            "ir_stratified_analysis": ir_stratified_analysis,
            "structural_zero_resampling_audit": structural_zero_audit,
            "artifacts": {
                "context_effects_tsv": str(ctx_tsv_path),
                "dataset_effects_tsv": str(ds_tsv_path),
                "report_md": str(md_path),
                "analysis_json": str(json_path),
            },
        }
    )

    _atomic_write_json(json_path, analysis_payload)
    _atomic_write_text(md_path, _render_confirmatory_markdown_report(analysis_payload))
    return analysis_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Consolidate, authenticate, and run v6.0 confirmatory statistical analysis."
    )
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--manifest", default="docs/manifests/dataset_sampling_manifest.csv")
    parser.add_argument("--cache-dir", default="data/radMLBench_cache")
    parser.add_argument("--frozen-candidates", default="docs/manifests/frozen_candidates.json")
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--execution-index", default=None)
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--bootstrap-draws", type=int, default=99_999)
    parser.add_argument("--seed", type=int, default=20_260_914)
    parser.add_argument("--sensitivity-ir-threshold", type=float, default=1.85)
    parser.add_argument("--strict-release", action="store_true")
    parser.add_argument(
        "--source-artifacts-root",
        default=None,
        help="Optional original host artifacts_root prefix for relocated artifact verification.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    proj_root = Path(args.project_root).resolve()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (proj_root / cfg_path).resolve()
    man_path = Path(args.manifest)
    if not man_path.is_absolute():
        man_path = (proj_root / man_path).resolve()
    cache_path = Path(args.cache_dir)
    if not cache_path.is_absolute():
        cache_path = (proj_root / cache_path).resolve()
    frozen_path = Path(args.frozen_candidates)
    if not frozen_path.is_absolute():
        frozen_path = (proj_root / frozen_path).resolve()
    art_root = Path(args.artifacts_root)
    if not art_root.is_absolute():
        art_root = (proj_root / art_root).resolve()

    idx_path = (
        Path(args.execution_index)
        if args.execution_index
        else art_root / "execution_index.json"
    )
    if not idx_path.is_absolute():
        idx_path = (proj_root / idx_path).resolve()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else art_root / "analysis_v60"
    )
    if not out_dir.is_absolute():
        out_dir = (proj_root / out_dir).resolve()

    preflight = run_preflight_gates(
        config_path=cfg_path,
        manifest_path=man_path,
        cache_dir=cache_path,
        frozen_candidates_path=frozen_path,
        project_root=proj_root,
        strict_release=bool(args.strict_release),
    )

    if args.build_index or not idx_path.is_file():
        build_execution_index(
            preflight=preflight,
            artifacts_root=art_root,
            project_root=proj_root,
            output_index_path=idx_path,
            validate_provenance=False,
            strict_release=bool(args.strict_release),
        )

    result = analyze_authenticated_confirmatory_run(
        config=preflight["config"],
        manifest_path=preflight["manifest_path"],
        cache_dir=preflight["cache_dir"],
        frozen_candidates_path=preflight["frozen_candidates_path"],
        execution_index_path=idx_path,
        artifacts_root=art_root,
        project_root=proj_root,
        output_dir=out_dir,
        bootstrap_draws=int(args.bootstrap_draws),
        seed=int(args.seed),
        strict_release=bool(args.strict_release),
        sensitivity_ir_threshold=float(args.sensitivity_ir_threshold),
        source_artifacts_root=args.source_artifacts_root,
    )
    print(
        json.dumps(
            {
                "status": "ANALYSIS_OK",
                "protocol_version": result["protocol_version"],
                "completion_summary": result["completion_summary"],
                "core_h1_global": (result.get("core_h1_inference") or {}).get("global"),
                "heterogeneity_core_global": {
                    k: (result.get("heterogeneity") or {}).get("core_global", {}).get(k)
                    for k in ("status", "n_datasets", "grand_mean", "tau", "ms_within_cv", "i2_cv_fraction", "prediction_interval_95")
                },
                "artifacts": result["artifacts"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
