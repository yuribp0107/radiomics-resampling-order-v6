"""Deterministic, zero-model-training real radMLBench confirmatory manifest freezer (Cycle 2).

Strict RAD-LEAK-06 compliance: inspects only dataset shapes, ID integrity, binary target
balance, feature schemas (excluding PyRadiomics `diagnostics_*` metadata columns), and
unsupervised table diagnostics. Never fits models or computes Delta_AUPRC.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radiomics_resampling.analysis.h1_provenance import json_sha256, source_revision_sha256
from radiomics_resampling.configuration import canonical_config_sha256, load_experiment_config
from radiomics_resampling.evaluation import audit_radiomics_table_diagnostics
from radiomics_resampling.loaders import (
    DatasetLoader,
    DatasetValidationError,
    canonicalize_minority_target,
    is_identifier_column,
)
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation import capture_reproducibility_metadata, capture_source_revision
from radiomics_resampling.validation.manifest import (
    BLOCKING_TOKENS,
    REQUIRED_COLUMN_ORDER,
    validate_manifest,
)
from scripts.run_confirmatory_experiment import build_task_grid, run_preflight_gates

_COHORT_FAMILY_OVERRIDES: Mapping[str, str] = {
    "Hosny2018A": "Hosny2018_HarvardRT",
    "Hosny2018B": "Hosny2018_Maastro",
    "Hosny2018C": "Hosny2018_Moffitt",
    "Zhang2024A": "Zhang2024_Lung_PETCT",
    "Zhang2024B": "Zhang2024_Gastric_CT",
    "Granata2021": "Granata_Lung_2021",
    "Granata2024": "Granata_CRLM_2024",
}

_PATIENT_ID_COLUMN_OVERRIDES: Mapping[str, str] = {
    "Huang2023": "Id",
}

_LESION_SUFFIX_GROUP_DATASETS: frozenset[str] = frozenset({"Wang2024"})


def _clean_text(value: object, fallback: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return fallback
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text or text.upper() in BLOCKING_TOKENS:
        return fallback
    return text


def _dataset_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".csv.gz"):
        return name[:-7]
    if name.endswith(".gz"):
        return name[:-3]
    if name.endswith(".csv"):
        return name[:-4]
    return path.stem


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    col_map = {str(c).strip().lower(): str(c) for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        hit = col_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _write_deterministic_csv_gz(df: pd.DataFrame, dest_path: Path) -> str:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    with dest_path.open("wb") as raw_handle:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_handle,
            mtime=0,
            compresslevel=6,
        ) as gz_handle:
            gz_handle.write(csv_bytes)
    return compute_sha256(str(dest_path))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _extract_official_metadata(raw_meta: Any) -> Dict[str, Any]:
    if raw_meta is None:
        return {}
    if isinstance(raw_meta, pd.Series):
        return {
            str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in raw_meta.items()
        }
    if isinstance(raw_meta, pd.DataFrame):
        records = raw_meta.to_dict(orient="records")
        return dict(records[0]) if records else {}
    if isinstance(raw_meta, Mapping):
        return {
            str(k): (v.item() if hasattr(v, "item") else v)
            for k, v in raw_meta.items()
        }
    return {"raw_metadata": str(raw_meta)}


def _load_source_datasets(
    *,
    source: str,
    local_dir: Optional[Path],
    metadata_audit_json: Optional[Path],
) -> Tuple[List[Tuple[str, pd.DataFrame, Dict[str, Any]]], str]:
    official_meta_map: Dict[str, Dict[str, Any]] = {}
    if metadata_audit_json is not None and metadata_audit_json.is_file():
        audit_payload = json.loads(metadata_audit_json.read_text(encoding="utf-8"))
        for entry in audit_payload.get("datasets", []):
            ds = str(
                entry.get("dataset")
                or entry.get("raw_name")
                or entry.get("dataset_id")
                or ""
            ).strip()
            if not ds:
                continue
            if isinstance(entry.get("official_metadata"), Mapping):
                official_meta_map[ds] = dict(entry["official_metadata"])
            else:
                official_meta_map[ds] = {
                    k: entry.get(k)
                    for k in (
                        "outcome",
                        "software",
                        "modality",
                        "pathology",
                        "publication_doi",
                        "download_source",
                        "remarks",
                        "authors",
                        "year",
                    )
                    if k in entry
                }

    items: List[Tuple[str, pd.DataFrame, Dict[str, Any]]] = []
    if source == "radmlbench":
        import radMLBench  # type: ignore

        rad_version = _clean_text(getattr(radMLBench, "__version__", None), "radMLBench_official")
        sig = inspect.signature(radMLBench.loadData)
        with tempfile.TemporaryDirectory(prefix="radmlbench_dl_") as dl_tmp:
            for ds_name in sorted(str(x) for x in radMLBench.listDatasets()):
                kwargs: Dict[str, Any] = {}
                if "local_cache_dir" in sig.parameters:
                    kwargs["local_cache_dir"] = dl_tmp
                df = radMLBench.loadData(ds_name, **kwargs)
                meta: Dict[str, Any] = {}
                try:
                    meta = _extract_official_metadata(radMLBench.getMetaData(ds_name))
                except Exception:
                    meta = dict(official_meta_map.get(ds_name, {}))
                items.append((ds_name, df, meta))
        return items, rad_version

    if local_dir is None or not local_dir.is_dir():
        raise FileNotFoundError(f"--local-radmlbench-dir inválido o ausente: {local_dir}")

    seen_ids: Dict[str, Path] = {}
    for pattern in ("*.csv.gz", "*.gz", "*.csv"):
        for cand in sorted(local_dir.glob(pattern)):
            if not cand.is_file():
                continue
            ds_id = _dataset_id_from_path(cand)
            if ds_id not in seen_ids:
                seen_ids[ds_id] = cand
    for ds_id in sorted(seen_ids):
        df = pd.read_csv(seen_ids[ds_id])
        items.append((ds_id, df, dict(official_meta_map.get(ds_id, {}))))
    return items, "radMLBench_local_archive"


def _compute_revision_hash(config: Mapping[str, Any], project_root: Path) -> str:
    repro = config.get("reproducibility", {})
    governance = config.get("governance", {})
    pragmatic_gov = (
        governance.get("mode") == "CODE_PINNED_GITHUB_REPRODUCIBILITY"
        and str(governance.get("approval_record_path", "")).strip() == "NOT_REQUIRED_PRAGMATIC_MODE"
    )
    strict_git = (
        not pragmatic_gov
        or bool(repro.get("require_clean_git_revision", False))
        or bool(repro.get("require_release_tag", False))
    )
    if strict_git:
        rev = capture_source_revision(
            str(project_root),
            require_clean=bool(not pragmatic_gov or repro.get("require_clean_git_revision", True)),
            require_tag=bool(not pragmatic_gov or repro.get("require_release_tag", True)),
            required_tracked_paths=repro.get("required_tracked_paths", []),
        )
        return source_revision_sha256(rev)
    rev = capture_reproducibility_metadata(str(project_root))
    if (
        rev.get("git_available")
        and rev.get("git_worktree_status") == "CLEAN"
        and bool(rev.get("git_tags_at_head"))
    ):
        return source_revision_sha256(rev)
    return json_sha256(rev)


def _run_verification_gates(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    manifest_csv: Path,
    cache_dir: Path,
    frozen_json: Path,
    project_root: Path,
    min_minority_count: int,
    min_imbalance_ratio: float,
    excluded_ids: Sequence[str],
) -> Dict[str, Any]:
    min_ds = min(
        int(config.get("inference", {}).get("min_complete_datasets", 2)),
        len(json.loads(frozen_json.read_text(encoding="utf-8")).get("dataset_ids", [])) or 1,
    )
    report = validate_manifest(
        str(manifest_csv),
        str(cache_dir),
        mode="confirmatory",
        min_minority_count=min_minority_count,
        min_imbalance_ratio=min_imbalance_ratio,
        min_datasets=max(2, min_ds),
    )
    if not report.is_valid:
        raise RuntimeError(f"validate_manifest falló: {report.errors}")

    preflight = run_preflight_gates(
        config_path=config_path,
        manifest_path=manifest_csv,
        cache_dir=cache_dir,
        frozen_candidates_path=frozen_json,
        project_root=project_root,
        strict_release=False,
    )
    tasks = build_task_grid(preflight["config"], preflight["frozen_candidates"])

    loader = DatasetLoader(manifest_path=str(manifest_csv), cache_dir=str(cache_dir))
    loaded_shapes: Dict[str, Tuple[int, int]] = {}
    for ds_id in report.eligible_confirmatory_ids:
        X_ds, y_ds, _ = loader.load_dataset(ds_id)
        diag_leak = [c for c in X_ds.columns if str(c).strip().lower().startswith("diagnostics_")]
        if diag_leak:
            raise RuntimeError(f"{ds_id}: schema filtrado aún expuso diagnostics_*: {diag_leak}")
        loaded_shapes[ds_id] = (int(X_ds.shape[0]), int(X_ds.shape[1]))

    excluded_fail_closed: Dict[str, bool] = {}
    for ex_id in excluded_ids:
        try:
            loader.load_dataset(ex_id)
            excluded_fail_closed[ex_id] = False
        except DatasetValidationError:
            excluded_fail_closed[ex_id] = True

    return {
        "validate_manifest_is_valid": bool(report.is_valid),
        "eligible_confirmatory_count": int(report.eligible_confirmatory_count),
        "excluded_primary_count": int(report.excluded_primary_count),
        "preflight_ok": True,
        "total_tasks_144_grid": int(len(tasks)),
        "loader_verified_count": int(len(loaded_shapes)),
        "excluded_fail_closed": excluded_fail_closed,
    }


def _verify_manifest_cache_hashes(
    df_manifest: pd.DataFrame,
    cache_dir: Path,
    *,
    local_radmlbench_dir: Optional[Path] = None,
) -> List[str]:
    """Verify cached .csv.gz checksums against manifest (optionally hydrating from local archive)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_lookup: Dict[str, Path] = {}
    if local_radmlbench_dir is not None and local_radmlbench_dir.is_dir():
        for pattern in ("*.csv.gz", "*.gz", "*.csv"):
            for cand in sorted(local_radmlbench_dir.glob(pattern)):
                if cand.is_file():
                    source_lookup.setdefault(_dataset_id_from_path(cand), cand)

    hydrated_from_local: List[str] = []
    sha_mismatches: List[Dict[str, str]] = []
    for _, row in df_manifest.iterrows():
        ds_id = str(row["dataset_id"]).strip()
        rel_path = str(row["expected_file_path"]).strip()
        expected_sha = str(row["sha256_checksum"]).strip().lower()
        target_gz = cache_dir / rel_path
        if not target_gz.is_file() and ds_id in source_lookup:
            raw_df = pd.read_csv(source_lookup[ds_id])
            _write_deterministic_csv_gz(raw_df, target_gz)
            hydrated_from_local.append(ds_id)
        if not target_gz.is_file():
            sha_mismatches.append(
                {"dataset_id": ds_id, "reason": "MISSING", "expected": expected_sha, "actual": ""}
            )
        else:
            actual_sha = compute_sha256(str(target_gz)).lower()
            if actual_sha != expected_sha:
                sha_mismatches.append(
                    {
                        "dataset_id": ds_id,
                        "reason": "SHA256_MISMATCH",
                        "expected": expected_sha,
                        "actual": actual_sha,
                    }
                )

    if sha_mismatches:
        raise RuntimeError(
            f"SHA-256 mismatch or missing cache files ({len(sha_mismatches)}): "
            f"{[m['dataset_id'] + ':' + m['reason'] for m in sha_mismatches]}"
        )
    return hydrated_from_local


def verify_existing_manifest(
    *,
    config_path: Path,
    project_root: Path,
    manifest_dir: Path,
    cache_dir: Path,
    local_radmlbench_dir: Optional[Path],
) -> Dict[str, Any]:
    """Hydrate missing cached .csv.gz cleanly if needed and verify existing frozen manifest + gates."""
    manifest_csv = manifest_dir / "dataset_sampling_manifest.csv"
    frozen_json = manifest_dir / "frozen_candidates.json"
    if not manifest_csv.is_file() or not frozen_json.is_file():
        raise FileNotFoundError(
            f"Faltan artefactos congelados en {manifest_dir} para --verify-existing-manifest."
        )
    config = load_experiment_config(str(config_path))
    min_min = int(config["eligibility"]["min_minority_count"])
    min_ir = float(config["eligibility"]["min_imbalance_ratio"])

    df_manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    hydrated_from_local = _verify_manifest_cache_hashes(
        df_manifest, cache_dir, local_radmlbench_dir=local_radmlbench_dir
    )

    excluded_ids = df_manifest.loc[
        df_manifest["overlap_status"].str.strip().str.upper() == "EXCLUDED_PRIMARY",
        "dataset_id",
    ].tolist()
    gate_summary = _run_verification_gates(
        config=config,
        config_path=config_path,
        manifest_csv=manifest_csv,
        cache_dir=cache_dir,
        frozen_json=frozen_json,
        project_root=project_root,
        min_minority_count=min_min,
        min_imbalance_ratio=min_ir,
        excluded_ids=excluded_ids,
    )
    return {
        "mode": "VERIFY_EXISTING_MANIFEST",
        "manifest_rows": int(len(df_manifest)),
        "hydrated_from_local": hydrated_from_local,
        "all_cache_sha256_verified": True,
        **gate_summary,
    }


def reseal_existing_manifest(
    *,
    config_path: Path,
    project_root: Path,
    manifest_dir: Path,
    cache_dir: Path,
) -> Dict[str, Any]:
    """Re-seal frozen_candidates.json and summary/report metadata against updated config without altering manifest CSV."""
    manifest_csv = manifest_dir / "dataset_sampling_manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Falta dataset_sampling_manifest.csv en {manifest_dir} para --reseal-existing-manifest."
        )
    config = load_experiment_config(str(config_path))
    min_min = int(config["eligibility"]["min_minority_count"])
    min_ir = float(config["eligibility"]["min_imbalance_ratio"])

    df_manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    _verify_manifest_cache_hashes(df_manifest, cache_dir, local_radmlbench_dir=None)

    excluded_mask = df_manifest["overlap_status"].str.strip().str.upper() == "EXCLUDED_PRIMARY"
    eligible_ids = sorted(
        df_manifest.loc[~excluded_mask, "dataset_id"].astype(str).str.strip().tolist()
    )
    excluded_ids = sorted(
        df_manifest.loc[excluded_mask, "dataset_id"].astype(str).str.strip().tolist()
    )

    config_sha = canonical_config_sha256(config)
    frozen_payload = {
        "schema_version": 1,
        "configuration_sha256": config_sha,
        "manifest_sha256": compute_sha256(str(manifest_csv)),
        "source_revision_sha256": _compute_revision_hash(config, project_root),
        "failure_policy": config["failure_policy"],
        "calibration_mode": str(config["calibration"]["mode"]),
        "dataset_ids": eligible_ids,
    }
    frozen_json = manifest_dir / "frozen_candidates.json"
    _atomic_write_text(frozen_json, json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n")

    gate_summary = _run_verification_gates(
        config=config,
        config_path=config_path,
        manifest_csv=manifest_csv,
        cache_dir=cache_dir,
        frozen_json=frozen_json,
        project_root=project_root,
        min_minority_count=min_min,
        min_imbalance_ratio=min_ir,
        excluded_ids=excluded_ids,
    )

    summary_json = manifest_dir / "radmlbench_freeze_summary.json"
    if summary_json.is_file():
        existing_summary = json.loads(summary_json.read_text(encoding="utf-8"))
        existing_summary["protocol_version"] = config["protocol_version"]
        existing_summary["configuration_sha256"] = config_sha
        existing_summary["gates"] = gate_summary
        _atomic_write_text(
            summary_json, json.dumps(existing_summary, indent=2, sort_keys=True) + "\n"
        )

    report_md = manifest_dir / "MANIFEST_FREEZE_REPORT.md"
    if report_md.is_file():
        new_ver = f"v{config['protocol_version']}"
        updated_lines: List[str] = []
        for line in report_md.read_text(encoding="utf-8").splitlines():
            if line.startswith("# Frozen Confirmatory Manifest Report") or line.startswith("> **Protocolo:**"):
                line = re.sub(r"\bv\d+\.\d+\b", new_ver, line)
            updated_lines.append(line)
        _atomic_write_text(report_md, "\n".join(updated_lines) + "\n")

    return {
        "mode": "RESEAL_EXISTING_MANIFEST",
        "protocol_version": config["protocol_version"],
        "configuration_sha256": config_sha,
        "manifest_rows": int(len(df_manifest)),
        "all_cache_sha256_verified": True,
        "eligible_confirmatory_ids": eligible_ids,
        "excluded_primary_ids": excluded_ids,
        **gate_summary,
    }


def freeze_manifest(
    *,
    config_path: Path,
    project_root: Path,
    manifest_dir: Path,
    cache_dir: Path,
    source: str = "radmlbench",
    local_radmlbench_dir: Optional[Path] = None,
    metadata_audit_json: Optional[Path] = None,
    sensitivity_ir_threshold: float = 1.85,
) -> Dict[str, Any]:
    """Build deterministic frozen manifest, schemas, cached datasets, and run all preflight gates."""
    config = load_experiment_config(str(config_path))
    min_min = int(config["eligibility"]["min_minority_count"])
    min_ir = float(config["eligibility"]["min_imbalance_ratio"])
    k_values = tuple(int(k) for k in config["search_space"]["k_values"])
    outer_splits = int(config["validation"]["outer_splits"])
    inner_splits = int(config["validation"]["inner_splits"])

    raw_items, source_version = _load_source_datasets(
        source=source,
        local_dir=local_radmlbench_dir,
        metadata_audit_json=metadata_audit_json,
    )

    manifest_dir.mkdir(parents=True, exist_ok=True)
    schemas_dir = manifest_dir / "schemas"
    schemas_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_candidates: List[Tuple[float, str, Dict[str, str], Dict[str, Any]]] = []
    pre_manifest_excluded: List[Dict[str, Any]] = []

    for ds_id, raw_df, meta in raw_items:
        df = raw_df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        target_col = _pick_column(df.columns, ("Target", "target", "label", "class", "outcome"))
        if target_col is None:
            pre_manifest_excluded.append({"dataset_id": ds_id, "reason": "NO_TARGET_COLUMN"})
            continue

        y_raw = pd.to_numeric(df[target_col], errors="coerce")
        if y_raw.isna().any() or set(np.unique(y_raw.to_numpy(dtype=float))) != {0.0, 1.0}:
            pre_manifest_excluded.append({"dataset_id": ds_id, "reason": "NON_BINARY_TARGET"})
            continue
        y_int = y_raw.to_numpy(dtype=int)
        n_samples = int(len(y_int))
        n_positives = int(np.sum(y_int == 1))
        n_minority = int(min(n_positives, n_samples - n_positives))
        n_majority = int(n_samples - n_minority)
        ir = float(n_majority / max(1, n_minority))

        if n_minority < min_min:
            pre_manifest_excluded.append(
                {"dataset_id": ds_id, "n_minority": n_minority, "ir": round(ir, 4), "reason": f"N_MINORITY_BELOW_{min_min}"}
            )
            continue
        if ir < min_ir:
            pre_manifest_excluded.append(
                {"dataset_id": ds_id, "n_minority": n_minority, "ir": round(ir, 4), "reason": f"IMBALANCE_RATIO_BELOW_{min_ir:.2f}"}
            )
            continue

        override_id_col = _PATIENT_ID_COLUMN_OVERRIDES.get(ds_id)
        if override_id_col is not None and override_id_col in df.columns:
            id_col = override_id_col
        else:
            id_col = _pick_column(df.columns, ("patient_id", "ID", "id", "subject_id"))
        strip_lesion_suffix = ds_id in _LESION_SUFFIX_GROUP_DATASETS and id_col is not None
        manifest_id_col = (
            f"{id_col}:strip_lesion_suffix" if strip_lesion_suffix else (id_col or "NOT_PRESENT_ROW_INDEPENDENT")
        )
        has_missing_ids = False
        has_whitespace_ids = False
        max_row_zero_frac = 0.0
        n_subjects = n_samples
        requires_group = False

        if id_col is not None:
            import re as _re

            raw_id_col = df[id_col]
            id_stripped = raw_id_col.astype(str).str.strip()
            missing_mask = raw_id_col.isna() | id_stripped.eq("")
            has_missing_ids = bool(missing_mask.any())
            non_na_str = raw_id_col.dropna().astype(str)
            has_whitespace_ids = bool(any(s != s.strip() for s in non_na_str))
            effective_ids = (
                id_stripped.map(lambda s: _re.sub(r"_\d+$", "", s))
                if strip_lesion_suffix
                else id_stripped
            )
            non_na_effective = (
                non_na_str.str.strip().map(lambda s: _re.sub(r"_\d+$", "", s))
                if strip_lesion_suffix
                else non_na_str.str.strip()
            )
            n_subjects = int(non_na_effective.nunique())
            if not has_missing_ids:
                requires_group = bool(effective_ids.duplicated().any())

        gz_rel = f"{ds_id}.csv.gz"
        gz_sha = _write_deterministic_csv_gz(df, cache_dir / gz_rel)

        exclude_cols = {target_col} | ({id_col} if id_col is not None else set())
        extra_id_cols = [
            str(c) for c in df.columns if c not in exclude_cols and is_identifier_column(str(c))
        ]
        diagnostics_cols = [
            str(c)
            for c in df.columns
            if c not in exclude_cols
            and c not in set(extra_id_cols)
            and str(c).strip().lower().startswith("diagnostics_")
        ]
        feature_cols = [
            str(c)
            for c in df.columns
            if c not in exclude_cols and c not in set(extra_id_cols) and c not in set(diagnostics_cols)
        ]

        X_num = df.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce")
        arr = X_num.to_numpy(dtype=float)
        if arr.shape[1] > 0:
            max_row_zero_frac = float(np.max(np.mean(np.abs(arr) < 1e-12, axis=1)))

        outcome_text = _clean_text(meta.get("outcome"), "Binary radiomics clinical endpoint")
        software_text = _clean_text(meta.get("software"), "NOT_SPECIFIED_IN_RADMLBENCH")
        modality_text = _clean_text(meta.get("modality"), "NOT_SPECIFIED")
        pathology_text = _clean_text(meta.get("pathology"), "NOT_SPECIFIED")
        doi_text = _clean_text(meta.get("publication_doi") or meta.get("download_source"), "radMLBench")
        remarks_text = _clean_text(meta.get("remarks"), "AS_DISTRIBUTED_BY_RADMLBENCH_NO_RAW_MASKS")
        cohort_family = _COHORT_FAMILY_OVERRIDES.get(ds_id, ds_id)

        if ir >= sensitivity_ir_threshold:
            stratum_tag = f"SENSITIVITY_IR_GE_{sensitivity_ir_threshold:.2f}"
        elif ir >= 1.50:
            stratum_tag = f"MILD_IMBALANCE_1.50_TO_{sensitivity_ir_threshold:.2f}"
        else:
            stratum_tag = f"LOW_IMBALANCE_{min_ir:.2f}_TO_1.50"
        inc_notes = [f"n_minority>={min_min}", f"IR>={min_ir:.2f}", f"stratum={stratum_tag}"]
        if requires_group:
            inc_notes.append(f"GROUPED_CV_BY_{manifest_id_col}_N_SUBJ_{n_subjects}")
        if max_row_zero_frac >= 0.50 and not has_missing_ids:
            inc_notes.append(f"UPSTREAM_ROW_EXACT_ZERO_MAX_{max_row_zero_frac:.3f}")
        if ds_id in {"BraTS-2021", "UPENN-GBM"}:
            inc_notes.append("OVERLAP_SENSITIVITY_PAIR_BRATS_UPENN")
        if ds_id == "Fusco2022":
            inc_notes.append("BLINDED_PILOT_REUSABLE_NO_PILOT_SPLIT")
        if "survival" in outcome_text.lower():
            inc_notes.append("RAD_DES_05_DICHOTOMIZED_SURVIVAL_ENDPOINT")

        if has_missing_ids:
            excl_reason = (
                "RAW_NAN_ID_ROW_188_AND_99.9PCT_ZERO_ROW_173_AND_206_WHITESPACE_IDS"
                if ds_id == "Hosny2018B"
                else f"MISSING_PATIENT_ID_IN_{id_col}_FAIL_CLOSED"
            )
            row_dict = {
                "dataset_id": ds_id,
                "cohort_family": cohort_family,
                "feature_extraction_family": software_text,
                "n_samples": str(n_samples),
                "n_subjects": str(n_subjects),
                "n_features": str(len(feature_cols)),
                "n_positives": str(n_positives),
                "p_over_n_ratio": format(len(feature_cols) / max(1, n_samples), ".6g"),
                "imbalance_ratio": format(ir, ".6g"),
                "patient_id_column": id_col or "NOT_PRESENT_ROW_INDEPENDENT",
                "requires_group_kfold": "TRUE" if requires_group else "FALSE",
                "phase": "confirmatory",
                "sha256_checksum": gz_sha,
                "status": "EXCLUDED_PRIMARY_APPROVED",
                "source_name": "radMLBench",
                "source_version": source_version,
                "target_column": target_col,
                "target_definition": outcome_text,
                "endpoint_definition": f"EXCLUDED_RAW_INTEGRITY_DEFECT; {outcome_text}",
                "unit_of_analysis": "TABLE_ROW_DEFECTIVE_ID_EXCLUDED",
                "feature_extractor_provenance": f"software={software_text}",
                "image_provenance": f"modality={modality_text}; pathology={pathology_text}; doi={doi_text}",
                "mask_provenance": remarks_text,
                "scanner_metadata_availability": "NOT_DISTRIBUTED_IN_RADMLBENCH_TABULAR_RELEASE",
                "voxel_spacing_policy": "UPSTREAM_FIXED_IN_RADMLBENCH",
                "discretization_policy": "UPSTREAM_FIXED_IN_RADMLBENCH",
                "segmentation_policy": "UPSTREAM_SOURCE_STUDY_MASKS_RADMLBENCH",
                "harmonization_policy": "NONE_UPSTREAM_GLOBAL_ZSCORE_LIMITATION_MAYOR_M4",
                "inclusion_criteria": "; ".join(inc_notes),
                "exclusion_criteria": excl_reason,
                "expected_file_path": gz_rel,
                "license_access_notes": f"PUBLIC_RADMLBENCH_BENCHMARK_DATASET ({doi_text})",
                "feature_schema_path": "NOT_APPLICABLE",
                "feature_schema_sha256": "NOT_APPLICABLE",
                "overlap_status": "EXCLUDED_PRIMARY",
                "linkage_artifact_path": "NOT_APPLICABLE",
                "linkage_artifact_sha256": "NOT_APPLICABLE",
                "linkage_algorithm_version": "NOT_APPLICABLE",
                "linkage_approval_status": "NOT_APPLICABLE",
                "linkage_approver_role": "NOT_APPLICABLE",
                "artifact_status": "PRESENT_VERIFIED",
            }
            diag_record = {
                "dataset_id": ds_id,
                "status": "EXCLUDED_PRIMARY",
                "ir": round(ir, 4),
                "n_samples": n_samples,
                "n_minority": n_minority,
                "n_features": len(feature_cols),
                "has_missing_ids": has_missing_ids,
                "has_whitespace_ids": has_whitespace_ids,
                "max_row_exact_zero_frac": round(max_row_zero_frac, 4),
                "excluded_diagnostics_columns": diagnostics_cols,
                "exclusion_reason": excl_reason,
            }
            manifest_candidates.append((-ir, ds_id, row_dict, diag_record))
            continue

        schema_rel = f"schemas/{ds_id}_features.csv"
        schema_path = manifest_dir / schema_rel
        schema_content = "feature_name\n" + "\n".join(feature_cols) + "\n"
        _atomic_write_text(schema_path, schema_content)
        schema_sha = compute_sha256(str(schema_path))

        y_canon, _ = canonicalize_minority_target(y_int)
        table_diag = audit_radiomics_table_diagnostics(
            X_num,
            y_canon,
            k_values=k_values,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
        )

        excl_note = (
            f"NONE_PASSED_ELIGIBILITY; EXCLUDED_{len(diagnostics_cols)}_DIAGNOSTICS_COLS_IN_FROZEN_SCHEMA"
            if diagnostics_cols
            else "NONE_PASSED_PRE_FREEZE_ELIGIBILITY_GATES"
        )
        target_def = (
            f"{outcome_text} [dichotomized_survival_RAD-DES-05]"
            if "survival" in outcome_text.lower()
            else outcome_text
        )
        row_dict = {
            "dataset_id": ds_id,
            "cohort_family": cohort_family,
            "feature_extraction_family": software_text,
            "n_samples": str(n_samples),
            "n_subjects": str(n_subjects),
            "n_features": str(len(feature_cols)),
            "n_positives": str(n_positives),
            "p_over_n_ratio": format(len(feature_cols) / max(1, n_samples), ".6g"),
            "imbalance_ratio": format(ir, ".6g"),
            "patient_id_column": manifest_id_col,
            "requires_group_kfold": "TRUE" if requires_group else "FALSE",
            "phase": "confirmatory",
            "sha256_checksum": gz_sha,
            "status": "READY",
            "source_name": "radMLBench",
            "source_version": source_version,
            "target_column": target_col,
            "target_definition": target_def,
            "endpoint_definition": f"BINARY_CLASSIFICATION_MINORITY_CANONICALIZED; {target_def}",
            "unit_of_analysis": (
                "GROUPED_SUBJECT_RADMLBENCH_BENCHMARK_ONLY"
                if requires_group
                else "TABLE_ROW_SINGLE_ID_RADMLBENCH_BENCHMARK_ONLY"
            ),
            "feature_extractor_provenance": f"software={software_text}; source={source}",
            "image_provenance": f"modality={modality_text}; pathology={pathology_text}; doi={doi_text}",
            "mask_provenance": remarks_text,
            "scanner_metadata_availability": "NOT_DISTRIBUTED_IN_RADMLBENCH_TABULAR_RELEASE",
            "voxel_spacing_policy": "UPSTREAM_FIXED_IN_RADMLBENCH_NO_RESAMPLING_FROM_TABULAR",
            "discretization_policy": "UPSTREAM_FIXED_IN_RADMLBENCH_NO_REDISCRETIZATION_FROM_TABULAR",
            "segmentation_policy": "UPSTREAM_SOURCE_STUDY_MASKS_RADMLBENCH",
            "harmonization_policy": "NONE_UPSTREAM_GLOBAL_ZSCORE_LIMITATION_MAYOR_M4",
            "inclusion_criteria": "; ".join(inc_notes),
            "exclusion_criteria": excl_note,
            "expected_file_path": gz_rel,
            "license_access_notes": f"PUBLIC_RADMLBENCH_BENCHMARK_DATASET ({doi_text})",
            "feature_schema_path": schema_rel,
            "feature_schema_sha256": schema_sha,
            "overlap_status": "NOT_APPLICABLE",
            "linkage_artifact_path": "NOT_APPLICABLE",
            "linkage_artifact_sha256": "NOT_APPLICABLE",
            "linkage_algorithm_version": "NOT_APPLICABLE",
            "linkage_approval_status": "NOT_APPLICABLE",
            "linkage_approver_role": "NOT_APPLICABLE",
            "artifact_status": "PRESENT_VERIFIED",
        }
        diag_record = {
            "dataset_id": ds_id,
            "status": "READY",
            "stratum": stratum_tag,
            "ir": round(ir, 4),
            "n_samples": n_samples,
            "n_subjects": n_subjects,
            "requires_group_kfold": requires_group,
            "patient_id_column": manifest_id_col,
            "max_row_exact_zero_frac": round(max_row_zero_frac, 4),
            "n_minority": n_minority,
            "n_features_raw": int(df.shape[1] - len(exclude_cols)),
            "n_features_frozen_schema": len(feature_cols),
            "excluded_diagnostics_columns": diagnostics_cols,
            "upstream_global_zscore_fraction": round(
                float(table_diag["upstream_global_zscore_fraction"]), 4
            ),
            "upstream_exact_zero_imputed_cols": int(
                table_diag["upstream_exact_zero_imputed_cols"]
            ),
            "e2_rus_inner_rank_deficient_k_values": list(
                table_diag["e2_rus_inner_rank_deficient_k_values"]
            ),
            "detected_volume_columns": list(table_diag["detected_volume_columns"]),
        }
        manifest_candidates.append((-ir, ds_id, row_dict, diag_record))

    manifest_candidates.sort(key=lambda item: (item[0], item[1]))
    manifest_rows = [item[2] for item in manifest_candidates]
    diag_records = [item[3] for item in manifest_candidates]

    manifest_csv = manifest_dir / "dataset_sampling_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    eligible_ids = sorted(r["dataset_id"] for r in manifest_rows if r["overlap_status"] != "EXCLUDED_PRIMARY")
    excluded_ids = sorted(r["dataset_id"] for r in manifest_rows if r["overlap_status"] == "EXCLUDED_PRIMARY")
    sensitivity_ge_ids = sorted(
        r["dataset_id"]
        for r in manifest_rows
        if r["overlap_status"] != "EXCLUDED_PRIMARY" and float(r["imbalance_ratio"]) >= sensitivity_ir_threshold
    )
    parity_v52_ge_150_ids = sorted(
        r["dataset_id"]
        for r in manifest_rows
        if r["overlap_status"] != "EXCLUDED_PRIMARY" and float(r["imbalance_ratio"]) >= 1.50
    )
    mild_150_to_185_ids = sorted(
        r["dataset_id"]
        for r in manifest_rows
        if r["overlap_status"] != "EXCLUDED_PRIMARY"
        and 1.50 <= float(r["imbalance_ratio"]) < sensitivity_ir_threshold
    )
    near_balanced_ids = sorted(
        r["dataset_id"]
        for r in manifest_rows
        if r["overlap_status"] != "EXCLUDED_PRIMARY" and float(r["imbalance_ratio"]) < 1.50
    )
    mild_ids = sorted(set(eligible_ids) - set(sensitivity_ge_ids))

    frozen_payload = {
        "schema_version": 1,
        "configuration_sha256": canonical_config_sha256(config),
        "manifest_sha256": compute_sha256(str(manifest_csv)),
        "source_revision_sha256": _compute_revision_hash(config, project_root),
        "failure_policy": config["failure_policy"],
        "calibration_mode": str(config["calibration"]["mode"]),
        "dataset_ids": eligible_ids,
    }
    frozen_json = manifest_dir / "frozen_candidates.json"
    _atomic_write_text(frozen_json, json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n")

    gate_summary = _run_verification_gates(
        config=config,
        config_path=config_path,
        manifest_csv=manifest_csv,
        cache_dir=cache_dir,
        frozen_json=frozen_json,
        project_root=project_root,
        min_minority_count=min_min,
        min_imbalance_ratio=min_ir,
        excluded_ids=excluded_ids,
    )

    summary = {
        "execution_scope": "PRE_CONFIRMATORY_ZERO_MODEL_FREEZE_RAD_LEAK_06",
        "protocol_version": config["protocol_version"],
        "min_minority_count": min_min,
        "min_imbalance_ratio": min_ir,
        "sensitivity_ir_threshold": sensitivity_ir_threshold,
        "k_values": list(k_values),
        "source": source,
        "source_version": source_version,
        "total_scanned_datasets": len(raw_items),
        "pre_manifest_excluded_count": len(pre_manifest_excluded),
        "manifest_row_count": len(manifest_rows),
        "eligible_confirmatory_count": len(eligible_ids),
        "eligible_confirmatory_ids": eligible_ids,
        "excluded_primary_count": len(excluded_ids),
        "excluded_primary_ids": excluded_ids,
        "sensitivity_ir_ge_185_count": len(sensitivity_ge_ids),
        "sensitivity_ir_ge_185_ids": sensitivity_ge_ids,
        "parity_v52_ir_ge_150_count": len(parity_v52_ge_150_ids),
        "parity_v52_ir_ge_150_ids": parity_v52_ge_150_ids,
        "mild_150_to_185_count": len(mild_150_to_185_ids),
        "mild_150_to_185_ids": mild_150_to_185_ids,
        "near_balanced_lt_150_count": len(near_balanced_ids),
        "near_balanced_lt_150_ids": near_balanced_ids,
        "mild_ir_count": len(mild_ids),
        "mild_ir_ids": mild_ids,
        "gates": gate_summary,
        "cohort_diagnostics": diag_records,
        "pre_manifest_excluded": pre_manifest_excluded,
    }
    summary_json = manifest_dir / "radmlbench_freeze_summary.json"
    _atomic_write_text(summary_json, json.dumps(summary, indent=2, sort_keys=True) + "\n")

    outer_repeats = int(config["validation"]["outer_repeats"])
    both_gbm_eligible = {"BraTS-2021", "UPENN-GBM"}.issubset(set(eligible_ids))
    gbm_note = (
        "`BraTS-2021` y `UPENN-GBM` se incluyen con auditoría de sensibilidad *leave-one-out* en el analizador confirmatorio."
        if both_gbm_eligible
        else (
            "resuelto pre-manifiesto (`BraTS-2021`, `IR=1.091 < "
            f"{min_ir:.2f}`, excluido pre-manifiesto; solo `UPENN-GBM` entra en las cohortes elegibles, sin solapamiento GBM)."
            if "UPENN-GBM" in set(eligible_ids) and "BraTS-2021" not in set(eligible_ids)
            else "sin pares GBM solapados en las cohortes elegibles."
        )
    )
    grouped_ids = sorted(
        r["dataset_id"]
        for r in manifest_rows
        if r["overlap_status"] != "EXCLUDED_PRIMARY" and r["requires_group_kfold"] == "TRUE"
    )
    md_lines = [
        f"# Frozen Confirmatory Manifest Report (`radMLBench`, v{config['protocol_version']} / Full Imbalanced Benchmark)",
        "",
        f"> **Anti-peeking (`RAD-LEAK-06`):** Congelamiento determinista 100 % libre de entrenamiento de modelos.",
        f"> **Protocolo:** `v{config['protocol_version']}` | `cv={outer_splits}×{outer_repeats}×{inner_splits}` | `min_minority_count={min_min}` | `min_imbalance_ratio={min_ir:.2f}` | `k_values={list(k_values)}` (`{gate_summary['total_tasks_144_grid']}` tareas = `{len(eligible_ids)} × 144`)",
        "",
        "## Resumen de Cobertura y Compuertas",
        "",
        f"- **Universo auditado:** `{len(raw_items)}` datasets (`{len(pre_manifest_excluded)}` descartados antes de manifiesto por `IR < {min_ir:.2f}` o `n_min < {min_min}`).",
        f"- **Elegibles confirmatorios congelados (`READY`):** **`{len(eligible_ids)}`** — estratos preespecificados: `IR >= {sensitivity_ir_threshold:.2f}` (`{len(sensitivity_ge_ids)}`), `1.50 <= IR < {sensitivity_ir_threshold:.2f}` (`{len(mild_150_to_185_ids)}`), `{min_ir:.2f} <= IR < 1.50` (`{len(near_balanced_ids)}`); estrato de paridad `v5.2` (`IR >= 1.50`): `{len(parity_v52_ge_150_ids)}`.",
        f"- **Excluidos primarios en manifiesto (`EXCLUDED_PRIMARY`):** `{len(excluded_ids)}` ({', '.join(excluded_ids) or 'ninguno'}).",
        f"- **Agrupación `StratifiedGroupKFold` (`requires_group_kfold=TRUE`):** `{len(grouped_ids)}` ({', '.join(grouped_ids) or 'ninguno'}).",
        f"- **Solapamiento GBM (`BraTS-2021`/`UPENN-GBM`):** {gbm_note}",
        f"- **Compuertas:** `validate_manifest={gate_summary['validate_manifest_is_valid']}`, `preflight_ok={gate_summary['preflight_ok']}`, `loader_verified={gate_summary['loader_verified_count']}/{len(eligible_ids)}`.",
        "",
        "## Tabla de Cohortes en el Manifiesto Congelado",
        "",
        "| Dataset | Estado | `n` | `n_min` | `IR` | Features Schema | Z-score Frac | Exact-0 Cols | `E2+RUS` Rank-Def k | Vol Cols | Notas / Exclusiones |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for rec in diag_records:
        if rec["status"] == "EXCLUDED_PRIMARY":
            md_lines.append(
                f"| `{rec['dataset_id']}` | `EXCLUDED_PRIMARY` | {rec['n_samples']} | {rec['n_minority']} | {rec['ir']:.2f} | "
                f"n/a | n/a | n/a | n/a | n/a | `{rec['exclusion_reason']}` |"
            )
        else:
            note_parts = []
            if rec["excluded_diagnostics_columns"]:
                note_parts.append(f"filtered {len(rec['excluded_diagnostics_columns'])} diagnostics_* cols")
            elif rec["dataset_id"] == "Fusco2022":
                note_parts.append("blinded pilot reusable")
            else:
                note_parts.append(rec["stratum"])
            if rec.get("requires_group_kfold"):
                note_parts.append(f"GroupKFold({rec.get('patient_id_column')}, subj={rec.get('n_subjects')})")
            if float(rec.get("max_row_exact_zero_frac", 0.0)) >= 0.50:
                note_parts.append(f"max_row_zero={rec['max_row_exact_zero_frac']:.2f}")
            diag_note = "; ".join(note_parts)
            md_lines.append(
                f"| `{rec['dataset_id']}` | `READY` | {rec['n_samples']} | {rec['n_minority']} | {rec['ir']:.2f} | "
                f"{rec['n_features_frozen_schema']} | {rec['upstream_global_zscore_fraction']:.4f} | "
                f"{rec['upstream_exact_zero_imputed_cols']} | `{rec['e2_rus_inner_rank_deficient_k_values']}` | "
                f"{len(rec['detected_volume_columns'])} | `{diag_note}` |"
            )

    _atomic_write_text(manifest_dir / "MANIFEST_FREEZE_REPORT.md", "\n".join(md_lines) + "\n")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze deterministic radMLBench manifest for radiomics-resampling.")
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--manifest-dir", default="docs/manifests")
    parser.add_argument("--cache-dir", default="data/radMLBench_cache")
    parser.add_argument("--source", choices=("radmlbench", "local-dir"), default="radmlbench")
    parser.add_argument("--local-radmlbench-dir", default=None)
    parser.add_argument("--metadata-audit-json", default=None)
    parser.add_argument("--verify-existing-manifest", action="store_true")
    parser.add_argument("--reseal-existing-manifest", action="store_true")
    parser.add_argument("--sensitivity-ir-threshold", type=float, default=1.85)
    args = parser.parse_args(argv)

    root = Path(args.project_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (root / config_path).resolve()
    manifest_dir = Path(args.manifest_dir)
    if not manifest_dir.is_absolute():
        manifest_dir = (root / manifest_dir).resolve()
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = (root / cache_dir).resolve()
    local_dir = Path(args.local_radmlbench_dir).resolve() if args.local_radmlbench_dir else None
    meta_json = Path(args.metadata_audit_json).resolve() if args.metadata_audit_json else None

    if args.verify_existing_manifest:
        res = verify_existing_manifest(
            config_path=config_path,
            project_root=root,
            manifest_dir=manifest_dir,
            cache_dir=cache_dir,
            local_radmlbench_dir=local_dir,
        )
        print("VERIFY_OK")
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.reseal_existing_manifest:
        res = reseal_existing_manifest(
            config_path=config_path,
            project_root=root,
            manifest_dir=manifest_dir,
            cache_dir=cache_dir,
        )
        print("RESEAL_OK")
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    summary = freeze_manifest(
        config_path=config_path,
        project_root=root,
        manifest_dir=manifest_dir,
        cache_dir=cache_dir,
        source=args.source,
        local_radmlbench_dir=local_dir,
        metadata_audit_json=meta_json,
        sensitivity_ir_threshold=float(args.sensitivity_ir_threshold),
    )
    gates = summary["gates"]
    print("FREEZE_OK")
    print(
        f"eligible_confirmatory_count={summary['eligible_confirmatory_count']} "
        f"excluded_primary_count={summary['excluded_primary_count']} "
        f"sensitivity_ir_ge_185_count={summary['sensitivity_ir_ge_185_count']} "
        f"mild_ir_count={summary['mild_ir_count']} "
        f"total_tasks_144_grid={gates['total_tasks_144_grid']} "
        f"preflight_ok={gates['preflight_ok']} "
        f"loader_verified={gates['loader_verified_count']}/{summary['eligible_confirmatory_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
