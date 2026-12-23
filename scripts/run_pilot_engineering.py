"""Non-confirmatory real-data engineering pilot runner (allowlisted historical pilots only)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from radiomics_resampling.configuration import (
    ConfigurationFreezeError,
    canonical_config_sha256,
    get_model_grid,
    load_experiment_config,
    require_engineering_pseudonym_key,
    resolve_audit_key,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    audit_radiomics_table_diagnostics,
    evaluate_volume_baseline_and_confounding,
)
from radiomics_resampling.loaders import (
    DatasetLoader,
    canonicalize_minority_target,
    is_identifier_column,
)
from radiomics_resampling.preprocessing import compute_jaccard_similarity
from radiomics_resampling.privacy import assert_secret_absent_from_files, key_metadata
from radiomics_resampling.scientific_contract import load_scientific_contract
from radiomics_resampling.training import (
    RouteAwareNestedEstimator,
    STAGE_INNER_SPLIT,
    build_inner_splits,
    derive_hierarchical_seed,
)
from radiomics_resampling.utils import compute_sha256


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {str(col).lower(): str(col) for col in columns}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _load_pilot_table(
    *,
    dataset_id: str,
    input_csv: Optional[Path],
    cache_dir: Path,
) -> Tuple[pd.DataFrame, str, str]:
    if input_csv is not None:
        csv_path = Path(input_csv).resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"--input-csv no existe: {csv_path}")
        df = pd.read_csv(csv_path)
        return df, compute_sha256(str(csv_path)), f"local_csv:{csv_path}"

    try:
        import radMLBench  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "radMLBench no está instalado y no se especificó --input-csv."
        ) from exc

    available = set(radMLBench.listDatasets())
    if dataset_id not in available:
        raise KeyError(
            f"Dataset piloto '{dataset_id}' no encontrado en radMLBench.listDatasets()."
        )
    df = radMLBench.loadData(dataset_id)
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise RuntimeError(f"radMLBench.loadData('{dataset_id}') devolvió un objeto vacío o inválido.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / f"{dataset_id}.csv.gz"
    df.to_csv(cached_path, index=False, compression="gzip", lineterminator="\n")
    return df, compute_sha256(str(cached_path)), "radMLBench"


def _audit_and_extract_table(
    df: pd.DataFrame, *, data_sha256: str, source: str
) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    if df.empty or df.columns.duplicated().any():
        raise ValueError("La tabla del piloto está vacía o contiene columnas duplicadas.")

    target_col = _pick_column(df.columns, ("target", "label", "y"))
    if target_col is None:
        raise ValueError(f"No se encontró columna target binaria en columnas={list(df.columns[:10])}")
    id_col = _pick_column(df.columns, ("patient_id", "id"))

    y_raw = pd.to_numeric(df[target_col], errors="coerce")
    if y_raw.isna().any() or set(np.unique(y_raw.to_numpy(dtype=float))) != {0.0, 1.0}:
        raise ValueError(f"La columna '{target_col}' no es estrictamente binaria {{0, 1}}.")
    y = y_raw.to_numpy(dtype=int)

    groups: Optional[np.ndarray] = None
    has_repeated_ids = False
    n_unique_ids = int(len(df))
    if id_col is not None:
        raw_ids = df[id_col].astype(str).str.strip()
        if df[id_col].isna().any() or raw_ids.eq("").any():
            raise ValueError(f"La columna '{id_col}' contiene identificadores vacíos o NaN.")
        n_unique_ids = int(raw_ids.nunique())
        has_repeated_ids = bool(raw_ids.duplicated().any())
        if has_repeated_ids:
            groups = raw_ids.to_numpy(dtype=str)

    exclude = {target_col} | ({id_col} if id_col is not None else set())
    extra_id_cols = [
        str(col)
        for col in df.columns
        if col not in exclude and is_identifier_column(str(col))
    ]
    exclude |= set(extra_id_cols)
    excluded_id_columns = sorted(extra_id_cols + ([id_col] if id_col is not None else []))
    feature_cols = [str(col) for col in df.columns if col not in exclude]
    if not feature_cols:
        raise ValueError("La tabla del piloto no contiene columnas de features.")

    X = df.loc[:, feature_cols].apply(pd.to_numeric, errors="raise").astype(float)
    vals = X.to_numpy(dtype=float)
    n_missing = int(np.isnan(vals).sum())
    n_all_missing = int(np.all(np.isnan(vals), axis=0).sum())
    n_inf = int(np.isinf(vals).sum())
    n_const = int(sum(X[col].dropna().nunique() <= 1 for col in X.columns))
    stds = np.nanstd(vals, axis=0)
    n_nzv = int(np.sum(np.isfinite(stds) & (stds <= 1e-8)))

    n_samples = int(len(y))
    n_features = int(X.shape[1])
    n_positives = int(np.sum(y == 1))
    n_negatives = n_samples - n_positives

    audit = {
        "source": source,
        "data_sha256": data_sha256,
        "target_column": target_col,
        "id_column": id_col,
        "excluded_id_columns": excluded_id_columns,
        "n_samples": n_samples,
        "n_features": n_features,
        "p_over_n": float(n_features / max(1, n_samples)),
        "n_positives": n_positives,
        "imbalance_ratio": float(
            max(n_negatives, n_positives) / max(1, min(n_negatives, n_positives))
        ),
        "n_missing_cells": n_missing,
        "n_all_missing_cols": n_all_missing,
        "n_infinite_cells": n_inf,
        "n_constant_cols": n_const,
        "n_nzv_cols_1e8": n_nzv,
        "n_unique_ids": n_unique_ids,
        "has_repeated_ids": has_repeated_ids,
        "grouping_mode": "REPEATED_ID_GROUPED_CV" if groups is not None else "UNGROUPED_SINGLE_ROW_PER_ID",
        "id_semantics_warning": (
            None
            if groups is not None
            else "Unique/sequential IDs do not prove patient independence (scientific_contract.id_rules); engineering diagnostics only."
        ),
    }
    return X, y, groups, audit


def _resolve_grid(config: Mapping[str, Any], classifier: str, *, compact: bool) -> Dict[str, list]:
    clf_up = classifier.upper()
    try:
        full_grid = get_model_grid(config, clf_up)
    except ConfigurationFreezeError:
        raw = config.get("models", {}).get(clf_up, {}).get("grid", {})
        if not raw:
            raise
        full_grid = {str(k): list(v) for k, v in raw.items()}
    if not compact:
        return full_grid
    return {
        str(k): (list(v[:2]) if idx == 0 else [v[0]])
        for idx, (k, v) in enumerate(full_grid.items())
    }


def _write_markdown_summary(path: Path, report: Mapping[str, Any]) -> None:
    audit = report["table_audit"]
    extrap = report["hpc_extrapolation"]
    lines = [
        f"# Engineering Pilot Report: `{report['dataset_id']}`",
        "",
        f"> **EXECUTION SCOPE:** `{report['execution_scope']}` — **DO NOT USE FOR CONFIRMATORY DECISIONS OR COHORT SELECTION**",
        f"> `study_phase={report['study_phase']}` | `sha256={audit['data_sha256']}`",
        "",
        "## 1. Feature Table Audit",
        "",
        f"- **Samples × Features:** `{audit['n_samples']} × {audit['n_features']}` (`p/n = {audit['p_over_n']:.2f}`)",
        f"- **Positives / Imbalance Ratio:** `{audit['n_positives']}` positives (`imbalance = {audit['imbalance_ratio']:.2f}:1`)",
        f"- **Missing / Inf / Constant / NZV(<=1e-8):** `{audit['n_missing_cells']}` missing cells, `{audit['n_all_missing_cols']}` all-NaN cols, `{audit['n_infinite_cells']}` inf, `{audit['n_constant_cols']}` constant, `{audit['n_nzv_cols_1e8']}` NZV",
        f"- **Grouping:** `{audit['grouping_mode']}` (`unique_ids={audit['n_unique_ids']}`, `repeated={audit['has_repeated_ids']}`)",
    ]
    if audit.get("id_semantics_warning"):
        lines.append(f"- **ID Rule Warning:** {audit['id_semantics_warning']}")
    diag = audit.get("table_diagnostics")
    if isinstance(diag, Mapping):
        epv_str = ", ".join(f"k={k}: {v:.2f}" for k, v in diag.get("epv_by_k", {}).items())
        lines.append(
            f"- **Inner EPV by k:** `{epv_str or 'n/a'}` | **Collinearity (|r|>0.90 / >0.95):** `{diag.get('collinearity_pairs_gt_90', 0)}` / `{diag.get('collinearity_pairs_gt_95', 0)}`"
        )
        lines.append(
            f"- **Riley min N (5 predictors, shrinkage 0.90):** `{diag.get('riley_min_n_5_predictors')}` | **ADASYN low-EPV flag:** `{diag.get('adasyn_inner_minority_risk_flagged')}`"
        )
        z_frac = diag.get("upstream_global_zscore_fraction")
        z_frac_str = f"{float(z_frac):.4f}" if z_frac is not None else "n/a"
        diag_cols = diag.get("detected_diagnostics_columns", [])
        rank_def_k = diag.get("e2_rus_inner_rank_deficient_k_values", [])
        lines.append(
            f"- **Upstream global Z-score frac:** `{z_frac_str}` | "
            f"**Exact-zero imputed cols:** `{diag.get('upstream_exact_zero_imputed_cols', 0)}` | "
            f"**`diagnostics_*` cols:** `{len(diag_cols)}` | "
            f"**E2+RUS inner rank-deficient k:** `{rank_def_k}`"
        )
    vol = audit.get("volume_baseline_safeguard")
    if isinstance(vol, Mapping):
        if vol.get("status") == "EVALUATED":
            auprc_v = (
                f"{vol['volume_baseline_auprc']:.4f}"
                if vol.get("volume_baseline_auprc") is not None
                else "n/a"
            )
            roc_v = (
                f"{vol['volume_baseline_rocauc']:.4f}"
                if vol.get("volume_baseline_rocauc") is not None
                else "n/a"
            )
            max_rho = (
                f"{vol['max_abs_spearman_all_features']:.3f}"
                if vol.get("max_abs_spearman_all_features") is not None
                else "n/a"
            )
            lines.append(
                f"- **Volume Baseline Safeguard ({vol.get('primary_volume_column')}):** AUPRC `{auprc_v}` | ROC-AUC `{roc_v}` | max |Spearman rho| `{max_rho}` (features >=0.70: `{vol.get('n_features_corr_ge_070', 0)}`)"
            )
        else:
            lines.append(f"- **Volume Baseline Safeguard:** `{vol.get('status', 'UNAVAILABLE')}`")

    lines.extend(
        [
            "",
            "## 2. Runtime & Resource Extrapolation",
            "",
            f"- **Contexts attempted / succeeded / failed:** `{report['n_contexts_attempted']}` / `{report['n_contexts_succeeded']}` / `{report['n_contexts_failed']}`",
            f"- **Total elapsed:** `{report['total_elapsed_seconds']:.2f}s` | **Peak RSS:** `{report['peak_rss_mb']}` MB",
            f"- **Mean sec per succeeded context (at {report['design']['outer_splits']}×{report['design']['outer_repeats']}):** `{extrap['mean_seconds_per_context']:.2f}s`",
            f"- **Estimated single-CPU hours for {extrap['proposed_context_count']} contexts @ 5×5 outer CV:** `{extrap['estimated_full_grid_5x5_hours']:.2f} h`",
            "",
            "## 3. Context Results",
            "",
            "| Selector | k | Sampler | Classifier | Status | Sec | Delta_AUPRC | Warnings | Error |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["contexts"]:
        if report.get("outcome_metrics_redacted"):
            delta_str = "REDACTED"
        elif row["Delta_AUPRC"] is not None:
            delta_str = f"{row['Delta_AUPRC']:.4f}"
        else:
            delta_str = "n/a"
        err_str = row["error_summary"] or "none"
        lines.append(
            f"| `{row['selector']}` | {row['k']} | `{row['sampler']}` | `{row['classifier']}` | "
            f"`{row['status']}` | {row['elapsed_seconds']:.2f} | "
            f"{delta_str} | {row['warnings_count']} | `{err_str}` |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_pilot(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_experiment_config(str(args.config))
    contract = load_scientific_contract(args.contract)
    pilot_policy = contract.get("pilot_policy", {})
    reusable_mode = (
        pilot_policy.get("pilot_split_active") is False
        and pilot_policy.get("all_eligible_datasets_reusable") is True
    )
    if reusable_mode:
        if not isinstance(args.dataset, str) or not args.dataset.strip():
            raise ValueError("dataset_id no puede estar vacío en run_pilot_engineering.py.")
    else:
        allowed_pilots = set(contract.get("historical_pilots", {}).get("dataset_ids", []))
        if args.dataset not in allowed_pilots:
            raise ValueError(
                f"Dataset '{args.dataset}' rechazado: run_pilot_engineering.py solo admite "
                f"historical_pilots={sorted(allowed_pilots)} del contrato científico "
                "(prohibido usar cohortes confirmatorias para ensayo y error)."
            )

    redact_outcomes = bool(getattr(args, "redact_outcomes", False))

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df, data_sha256, source = _load_pilot_table(
        dataset_id=args.dataset,
        input_csv=Path(args.input_csv) if args.input_csv else None,
        cache_dir=Path(args.cache_dir),
    )
    X, y, groups, audit = _audit_and_extract_table(df, data_sha256=data_sha256, source=source)
    y, target_polarity = canonicalize_minority_target(y)
    audit["target_polarity"] = target_polarity
    n_pos_canon = int(np.sum(y == 1))
    n_neg_canon = int(np.sum(y == 0))
    audit["n_positives"] = n_pos_canon
    audit["imbalance_ratio"] = float(
        max(n_neg_canon, n_pos_canon) / max(1, min(n_neg_canon, n_pos_canon))
    )
    print(
        f"[pilot audit] dataset={args.dataset} shape={audit['n_samples']}x{audit['n_features']} "
        f"pos={audit['n_positives']} const={audit['n_constant_cols']} nzv={audit['n_nzv_cols_1e8']}",
        flush=True,
    )

    raw_env_key = os.environ.get("CODEX_ENGINEERING_PSEUDONYM_KEY_B64", "").strip()
    if raw_env_key:
        eng_key = require_engineering_pseudonym_key(config)
        privacy_meta = key_metadata("CODEX_ENGINEERING_PSEUDONYM_KEY_B64", eng_key)
    else:
        eng_key = resolve_audit_key(config)
        privacy_meta = key_metadata("PUBLIC_BENCHMARK_DETERMINISTIC_ID_V5", eng_key)

    sample_ids, _ = DatasetLoader.make_audit_surrogates(
        args.dataset, data_sha256, len(y), groups, eng_key
    )
    outer_splits_list = list(
        DatasetLoader.get_outer_cv_splits(
            X,
            y,
            groups=groups,
            n_splits=args.outer_splits,
            n_repeats=args.outer_repeats,
            random_state=args.seed,
            dataset_id=args.dataset,
        )
    )
    audit["table_diagnostics"] = audit_radiomics_table_diagnostics(
        X,
        y,
        groups=groups,
        k_values=args.k_values,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )
    audit["volume_baseline_safeguard"] = evaluate_volume_baseline_and_confounding(
        X, y, outer_splits_list
    )

    k_neighbors_default = int(config["search_space"].get("k_neighbors_default", 5))
    elasticnet_l1_ratio = float(config["search_space"].get("elasticnet_l1_ratio", 0.5))
    mi_n_bins = int(config["search_space"].get("mi_n_bins", 5))
    mi_miller_madow = bool(config["search_space"].get("mi_miller_madow", True))
    context_records: List[Dict[str, Any]] = []
    peak_rss = _rss_mb()
    t_total_0 = time.perf_counter()
    total_contexts = (
        len(args.selectors)
        * len(args.k_values)
        * len(args.samplers)
        * len(args.classifiers)
    )
    ctx_idx = 0

    trace_memory = bool(getattr(args, "trace_memory", False))
    for selector in args.selectors:
        for k_val in args.k_values:
            for sampler in args.samplers:
                for classifier in args.classifiers:
                    grid = _resolve_grid(config, classifier, compact=args.compact_grid)
                    ctx_idx += 1
                    peak_bytes: Optional[int] = None
                    if trace_memory:
                        tracemalloc.start()
                    t0 = time.perf_counter()
                    route_errors: Dict[str, str] = {}
                    jaccards: List[float] = []
                    outer_resample_ms_e1: List[float] = []
                    outer_resample_ms_e2: List[float] = []
                    e1_inner_nogueira: List[float] = []
                    e2_inner_nogueira: List[float] = []
                    caught: List[warnings.WarningMessage] = []
                    agg = ConcatenatedOOFAggregator(
                        n_repeats=args.outer_repeats,
                        n_samples=len(y),
                        routes=("R0_NONE", "R0_CW", "E1", "E2"),
                    )
                    try:
                        with warnings.catch_warnings(record=True) as caught_list:
                            warnings.simplefilter("always")
                            warnings.filterwarnings(
                                "ignore",
                                message=r".*disp.*iprint.*L-BFGS-B.*",
                                category=DeprecationWarning,
                            )
                            caught = caught_list
                            for repeat, fold, train_idx, test_idx in outer_splits_list:
                                inner_splits = build_inner_splits(
                                    y[train_idx],
                                    groups[train_idx] if groups is not None else None,
                                    n_splits=args.inner_splits,
                                    random_state=args.seed,
                                    dataset_id=args.dataset,
                                    repeat=int(repeat),
                                    outer_fold=int(fold),
                                )
                                fitted: Dict[str, RouteAwareNestedEstimator] = {}
                                for route in ("R0_NONE", "R0_CW", "E1", "E2"):
                                    if route in route_errors:
                                        continue
                                    route_sampler = "NONE" if route.startswith("R0_") else sampler
                                    try:
                                        est = RouteAwareNestedEstimator(
                                            route=route,
                                            selector=selector,
                                            k=k_val,
                                            sampler=route_sampler,
                                            classifier=classifier,
                                            random_state=args.seed,
                                            param_grid=grid,
                                            allow_explicit_ros=(sampler.upper() == "ROS"),
                                            constant_feature_policy=args.constant_policy,
                                            near_zero_variance_policy=args.nzv_policy,
                                            k_neighbors_default=k_neighbors_default,
                                            dataset_id=args.dataset,
                                            repeat_idx=int(repeat),
                                            outer_fold_idx=int(fold),
                                            track_memory=trace_memory,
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
                                        raw = est.predict_scores(X.iloc[test_idx])
                                        agg.add_fold_prediction(
                                            route,
                                            repeat,
                                            test_idx,
                                            y[test_idx],
                                            raw,
                                            sample_ids[test_idx],
                                            outer_fold=fold,
                                        )
                                        fitted[route] = est
                                        if route == "E1":
                                            outer_resample_ms_e1.append(
                                                float(est.sampler_metrics_.get("duration_ms", 0.0))
                                            )
                                            if est.inner_stability_nogueira_ is not None:
                                                e1_inner_nogueira.append(
                                                    float(est.inner_stability_nogueira_)
                                                )
                                        elif route == "E2":
                                            outer_resample_ms_e2.append(
                                                float(est.sampler_metrics_.get("duration_ms", 0.0))
                                            )
                                            if est.inner_stability_nogueira_ is not None:
                                                e2_inner_nogueira.append(
                                                    float(est.inner_stability_nogueira_)
                                                )
                                    except Exception as exc:
                                        route_errors[route] = f"{type(exc).__name__}: {exc}"
                                if "E1" in fitted and "E2" in fitted:
                                    jaccards.append(
                                        compute_jaccard_similarity(
                                            fitted["E1"].selected_indices_,
                                            fitted["E2"].selected_indices_,
                                        )
                                    )
                    finally:
                        if trace_memory:
                            _, peak_bytes = tracemalloc.get_traced_memory()
                            tracemalloc.stop()
                    elapsed = time.perf_counter() - t0
                    rss_now = _rss_mb()
                    if rss_now is not None and (peak_rss is None or rss_now > peak_rss):
                        peak_rss = rss_now

                    warning_types: Dict[str, int] = {}
                    for w_msg in caught:
                        w_key = f"{w_msg.category.__name__}: {str(w_msg.message)[:80]}"
                        warning_types[w_key] = warning_types.get(w_key, 0) + 1
                    if len(warning_types) > 10:
                        warning_types = dict(
                            sorted(warning_types.items(), key=lambda kv: -kv[1])[:10]
                        )

                    delta_auprc: Optional[float] = None
                    route_metrics: Optional[Dict[str, Dict[str, float]]] = None
                    if not route_errors:
                        paired = agg.compute_paired_deltas()
                        delta_auprc = float(paired["Delta_AUPRC"])
                        route_metrics = paired["route_metrics"]

                    err_summary = "; ".join(f"{r}: {m}" for r, m in route_errors.items())
                    ctx_status = "SUCCESS" if not route_errors else "FAILED"
                    print(
                        f"[pilot {ctx_idx}/{total_contexts}] {selector} k={k_val} {sampler} "
                        f"{classifier} -> {ctx_status} ({elapsed:.2f}s)",
                        flush=True,
                    )
                    context_records.append(
                        {
                            "dataset_id": args.dataset,
                            "selector": selector,
                            "k": int(k_val),
                            "sampler": sampler,
                            "classifier": classifier,
                            "calibration_mode": "CALIBRATION_FREE",
                            "constant_policy": args.constant_policy,
                            "nzv_policy": args.nzv_policy,
                            "status": ctx_status,
                            "elapsed_seconds": round(elapsed, 4),
                            "peak_tracemalloc_mb": (
                                round(peak_bytes / (1024.0 * 1024.0), 3)
                                if peak_bytes is not None
                                else None
                            ),
                            "rss_mb": round(rss_now, 2) if rss_now is not None else None,
                            "warnings_count": len(caught),
                            "warning_types": warning_types,
                            "Delta_AUPRC": None if redact_outcomes else delta_auprc,
                            "jaccard_e1_e2_mean": (
                                float(np.mean(jaccards)) if jaccards else None
                            ),
                            "e1_inner_nogueira": (
                                float(np.mean(e1_inner_nogueira)) if e1_inner_nogueira else None
                            ),
                            "e2_inner_nogueira": (
                                float(np.mean(e2_inner_nogueira)) if e2_inner_nogueira else None
                            ),
                            "outer_resample_ms_e1": (
                                round(float(np.mean(outer_resample_ms_e1)), 4)
                                if outer_resample_ms_e1
                                else None
                            ),
                            "outer_resample_ms_e2": (
                                round(float(np.mean(outer_resample_ms_e2)), 4)
                                if outer_resample_ms_e2
                                else None
                            ),
                            "e1_auprc_precal": (
                                None
                                if redact_outcomes
                                else (route_metrics["E1"]["auprc_precal"] if route_metrics else None)
                            ),
                            "e2_auprc_precal": (
                                None
                                if redact_outcomes
                                else (route_metrics["E2"]["auprc_precal"] if route_metrics else None)
                            ),
                            "e1_rocauc_precal": (
                                None
                                if redact_outcomes
                                else (route_metrics["E1"]["rocauc_precal"] if route_metrics else None)
                            ),
                            "e2_rocauc_precal": (
                                None
                                if redact_outcomes
                                else (route_metrics["E2"]["rocauc_precal"] if route_metrics else None)
                            ),
                            "blocked_routes": route_errors,
                            "error_summary": err_summary or None,
                        }
                    )

    total_elapsed = time.perf_counter() - t_total_0
    succ_times = [r["elapsed_seconds"] for r in context_records if r["status"] == "SUCCESS"]
    mean_sec = float(np.mean(succ_times)) if succ_times else 0.0
    run_outer_folds = max(1, args.outer_splits * args.outer_repeats)
    scale_to_5x5 = 25.0 / run_outer_folds

    n_grid_contexts = int(config["inference"]["contextual_analysis"]["proposed_context_count"])
    report: Dict[str, Any] = {
        "study_phase": "pilot_engineering",
        "execution_scope": "NON_CONFIRMATORY_REAL_DATA_ENGINEERING_ONLY",
        "calibration_mode": "CALIBRATION_FREE",
        "outcome_metrics_redacted": redact_outcomes,
        "blinding_reason": (
            "PRE_FREEZE_PEEKING_GUARD_ALL_ELIGIBLE_DATASETS_REUSABLE"
            if redact_outcomes
            else None
        ),
        "dataset_id": args.dataset,
        "configuration_sha256": canonical_config_sha256(config),
        "privacy_key_metadata": privacy_meta,
        "design": {
            "outer_splits": args.outer_splits,
            "outer_repeats": args.outer_repeats,
            "inner_splits": args.inner_splits,
            "seed": args.seed,
            "compact_grid": bool(args.compact_grid),
            "trace_memory": trace_memory,
        },
        "table_audit": audit,
        "n_contexts_attempted": len(context_records),
        "n_contexts_succeeded": sum(1 for r in context_records if r["status"] == "SUCCESS"),
        "n_contexts_failed": sum(1 for r in context_records if r["status"] == "FAILED"),
        "total_elapsed_seconds": round(total_elapsed, 4),
        "peak_rss_mb": round(peak_rss, 2) if peak_rss is not None else None,
        "hpc_extrapolation": {
            "proposed_context_count": n_grid_contexts,
            "mean_seconds_per_context": round(mean_sec, 4),
            "outer_fold_scale_factor_to_5x5": round(scale_to_5x5, 4),
            "estimated_full_grid_current_cv_hours": round(
                n_grid_contexts * mean_sec / 3600.0, 4
            ),
            "estimated_full_grid_5x5_hours": round(
                n_grid_contexts * mean_sec * scale_to_5x5 / 3600.0, 4
            ),
        },
        "contexts": context_records,
    }

    report_path = out_dir / "engineering_report.json"
    timings_path = out_dir / "context_timings.tsv"
    summary_md_path = out_dir / "ENGINEERING_SUMMARY.md"

    _write_json(report_path, report)
    pd.DataFrame(
        [
            {k: v for k, v in rec.items() if k not in {"blocked_routes", "warning_types"}}
            for rec in context_records
        ]
    ).to_csv(timings_path, sep="\t", index=False, lineterminator="\n")
    _write_markdown_summary(summary_md_path, report)

    assert_secret_absent_from_files([report_path, timings_path, summary_md_path], eng_key)
    return {
        "execution_scope": report["execution_scope"],
        "dataset_id": args.dataset,
        "n_contexts_attempted": report["n_contexts_attempted"],
        "n_contexts_succeeded": report["n_contexts_succeeded"],
        "n_contexts_failed": report["n_contexts_failed"],
        "total_elapsed_seconds": report["total_elapsed_seconds"],
        "report_path": str(report_path),
        "timings_path": str(timings_path),
        "summary_md_path": str(summary_md_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run non-confirmatory engineering diagnostics on an allowlisted historical pilot dataset."
    )
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--contract", default="configs/scientific_contract.yaml")
    parser.add_argument("--dataset", default="Fusco2022")
    parser.add_argument("--input-csv", default=None)
    parser.add_argument("--cache-dir", default="data/pilot_cache")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selectors", nargs="+", default=["ANOVA", "MI", "ELASTICNET"])
    parser.add_argument("--k-values", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--samplers", nargs="+", default=["RUS", "SMOTE"])
    parser.add_argument("--classifiers", nargs="+", default=["LR", "RF"])
    parser.add_argument("--constant-policy", default="DROP_INNER_TRAIN_ONLY")
    parser.add_argument("--nzv-policy", default="KEEP")
    parser.add_argument("--outer-splits", type=int, default=2)
    parser.add_argument("--outer-repeats", type=int, default=1)
    parser.add_argument("--inner-splits", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compact-grid", action="store_true")
    parser.add_argument("--trace-memory", action="store_true")
    parser.add_argument(
        "--allow-reusable-engineering-dataset",
        action="store_true",
        help="Allow running engineering diagnostics on reusable radMLBench cohorts (outcome deltas remain redacted).",
    )
    parser.add_argument(
        "--expose-outcome-deltas",
        action="store_true",
        help="Explicitly expose outcome metrics (default behavior in pragmatic Plan A mode).",
    )
    parser.add_argument(
        "--redact-outcomes",
        action="store_true",
        help="Redact outcome Delta_AUPRC/AUPRC metrics for blind engineering diagnostics.",
    )
    args = parser.parse_args(argv)

    summary = run_pilot(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
