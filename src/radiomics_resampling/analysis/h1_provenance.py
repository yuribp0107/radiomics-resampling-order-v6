"""Authenticated H1 inputs; this module neither approves nor performs inference.

JSON v1 wire format (all references are {path, sha256}):
* frozen: schema_version, configuration_sha256, manifest_sha256,
  source_revision_sha256, dataset_ids (ordered), failure_policy, calibration_mode.
* index: the same version/bindings, frozen_candidates_sha256, artifacts_root
  (project-relative directory), executions. Each execution has dataset_id,
  context={sampler, selector, k, classifier}, attempt_id, run_id,
  config_id, terminal_status and terminal reference. FAILED executions also
  provide partial_artifacts={traces: reference, oof: reference} when emitted.
  PENDING/RUNNING entries have no terminal reference and cannot justify skips.
* The independently config-pinned governance approval record must contain
  h1_freeze={schema_version:1, status:"APPROVED", approved_at_utc,
  approver_roles, calibration_mode, selection_sha256}. The selection digest covers exactly
  {schema_version:1, dataset_ids, failure_policy, calibration_mode}; excluding configuration
  bindings here avoids a config -> approval -> config hash cycle. The frozen
  file binds the resulting approved configuration and actual manifest/revision.

Paths in index references are relative to artifacts_root. Runner paths may be
absolute but must resolve inside that same root. No retry selection is implicit:
v1 rejects multiple attempts for a context, including unindexed marker siblings.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score

from ..configuration import canonical_config_sha256
from ..evaluation.metrics import require_identical_baseline_digests
from ..scientific_contract import (
    H1_COMPLETE_DATASET_COUNT,
    H1_CORE_SAMPLERS,
    H1_INCLUDED_K_VALUES,
    H1_INCLUDED_SELECTORS,
    H1_MIN_COMPLETE_DATASETS,
    H1_SECONDARY_SAMPLERS,
)
from ..utils import compute_sha256
from ..validation import validate_h1_analysis_membership, validate_manifest
from .confirmatory import (
    H1_SAMPLERS,
    aggregate_decoupled_benchmark_effects,
    aggregate_h1_context_effects,
)


class H1ProvenanceError(ValueError):
    """Missing, ambiguous or unauthenticated H1 evidence."""


CONTEXT_FIELDS = ("sampler", "selector", "k", "classifier")
EFFECT_COLUMNS = ["dataset_id", "cohort_family", "sampler", "selector", "k", "classifier",
                  "Delta_AUPRC", "status", "experimental_unit"]
ROUTES = ("R0_NONE", "R0_CW", "E1", "E2")
FAILURE_POLICY = {
    "failed_fold": "FAIL_DATASET", "partial_oof": "FAIL_DATASET",
    "incomplete_dataset": "ADVANCE_TO_NEXT_FROZEN_CANDIDATE",
    "exhausted_frozen_list": "DESCRIPTIVE_ONLY_NO_CONFIRMATORY_CONCLUSION",
    "post_freeze_replacement": "FORBID", "post_freeze_candidate_addition": "FORBID",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise H1ProvenanceError(message)


def json_sha256(value: Any) -> str:
    """Canonical JSON digest, identical encoding to configuration hashes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def source_revision_sha256(revision: Mapping[str, Any]) -> str:
    """Portable identity from the caller's captured, clean, tagged revision."""
    keys = ("git_object_format", "git_commit", "git_tree_hash", "git_tags_at_head",
            "git_worktree_status")
    _require(all(key in revision for key in keys), "Incomplete source revision")
    _require(revision["git_worktree_status"] == "CLEAN", "Source revision is not CLEAN")
    size = {"sha1": 40, "sha256": 64}.get(revision["git_object_format"])
    _require(size is not None, "Unknown Git object format")
    for key in ("git_commit", "git_tree_hash"):
        _require(bool(re.fullmatch(r"[0-9a-f]{%d}" % size, str(revision[key]))),
                 "Invalid source revision object")
    tags = revision["git_tags_at_head"]
    _require(isinstance(tags, list) and bool(tags)
             and all(isinstance(tag, str) and tag.strip() for tag in tags),
             "Source revision requires release tags")
    identity = {key: revision[key] for key in keys}
    identity["git_tags_at_head"] = sorted(tags)
    return json_sha256(identity)


def _json(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(
                               H1ProvenanceError(f"Non-finite JSON: {value}")))
    except (OSError, ValueError) as exc:
        raise H1ProvenanceError(f"Unreadable JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _path(
    root: Path,
    value: Any,
    *,
    relative: bool = True,
    directory: bool = False,
    source_root: Optional[str] = None,
) -> Path:
    _require(isinstance(value, str) and bool(value.strip()), "Missing artifact path")
    if not relative and isinstance(source_root, str) and source_root.strip():
        norm_src = source_root.strip().replace("\\", "/").rstrip("/")
        norm_val = value.strip().replace("\\", "/")
        _require(
            norm_val.startswith(norm_src + "/"),
            f"Unconfined artifact path: {value}",
        )
        rel_str = norm_val[len(norm_src) + 1 :]
        rel_path = Path(rel_str)
        _require(
            not rel_path.is_absolute() and ".." not in rel_path.parts,
            f"Unconfined artifact path: {value}",
        )
        root_abs = Path(os.path.abspath(str(root)))
        candidate = Path(os.path.abspath(str(root_abs / rel_path)))
        _require(root_abs in candidate.parents, f"Unconfined artifact path: {value}")
        _require(
            candidate.is_dir() if directory else candidate.is_file(),
            f"Missing artifact: {value}",
        )
        return candidate
    raw = Path(value)
    resolved = (root / raw).resolve()
    _require((not relative or not raw.is_absolute()) and ".." not in raw.parts
             and root in resolved.parents, f"Unconfined artifact path: {value}")
    _require(resolved.is_dir() if directory else resolved.is_file(),
             f"Missing artifact: {value}")
    return resolved


def _hash(path: Path, expected: Any) -> str:
    _require(isinstance(expected, str) and bool(re.fullmatch(r"[0-9a-f]{64}", expected)),
             f"Missing SHA256: {path}")
    actual = compute_sha256(str(path))
    _require(actual == expected, f"SHA256 mismatch: {path}")
    return actual


def _reference(root: Path, ref: Any) -> Path:
    _require(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "Invalid reference")
    path = _path(root, ref["path"])
    _hash(path, ref["sha256"])
    return path


def _matches(payload: Mapping, expected: Mapping, label: str) -> None:
    for key, value in expected.items():
        _require(payload.get(key) == value, f"{label}: inconsistent {key}")


def _table(path: Path, expected: Mapping, *, empty_allowed: bool = False) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        _require(empty_allowed, f"Empty artifact: {path}")
        return pd.DataFrame()
    if frame.empty:
        _require(empty_allowed, f"Empty artifact: {path}")
        if len(frame.columns) > 0:
            for key in expected:
                _require(key in frame.columns, f"{path}: missing column {key}")
        return frame
    for key, value in expected.items():
        _require(key in frame and set(frame[key]) == {str(value)},
                 f"{path}: inconsistent {key}")
    return frame


def _compute_oof_baseline_digest(oof: pd.DataFrame) -> str:
    """Canonical SHA-256 over R0_NONE and R0_CW rows of an authenticated OOF table."""
    subset = oof.loc[oof["route"].isin(("R0_NONE", "R0_CW"))].copy()
    subset["repeat_int"] = pd.to_numeric(subset["repeat"], errors="raise").astype(int)
    subset["fold_int"] = pd.to_numeric(subset["outer_fold"], errors="raise").astype(int)
    subset["y_int"] = pd.to_numeric(subset["y_true"], errors="raise").astype(int)
    subset = subset.sort_values(["route", "repeat_int", "sample_id"])
    records = [
        {
            "route": str(row.route),
            "repeat": int(row.repeat_int),
            "sample_id": str(row.sample_id),
            "y_true": int(row.y_int),
            "outer_fold": int(row.fold_int),
            "raw_hex": float(row.raw_prediction).hex(),
        }
        for row in subset.itertuples(index=False)
    ]
    return json_sha256(records)


def _integers(frame: pd.DataFrame, field: str) -> pd.Series:
    _require(field in frame, f"Missing column {field}")
    values = pd.to_numeric(frame[field], errors="coerce")
    _require(values.notna().all() and values.map(lambda x: math.isfinite(x) and x == int(x)).all(),
             f"Invalid integer column {field}")
    return values.astype(int)


def _trace_geometry(frame: pd.DataFrame, design: Mapping) -> None:
    pairs = list(zip(_integers(frame, "repeat"), _integers(frame, "fold")))
    expected = set(itertools.product(range(design["outer_repeats"]), range(design["outer_splits"])))
    _require(len(pairs) == len(expected) and set(pairs) == expected, "Incomplete/duplicate trace folds")


def _oof_geometry(frame: pd.DataFrame, design: Mapping, n_samples: int) -> None:
    required = {"route", "sample_id", "y_true", "raw_prediction",
                "repeat", "outer_fold", "group_surrogate"}
    _require(required.issubset(frame), "Missing OOF columns")
    _require(set(frame["route"]) == set(ROUTES), "Incomplete OOF routes")
    frame = frame.copy()
    for field in ("repeat", "outer_fold", "y_true"):
        frame[field] = _integers(frame, field)
    _require(set(frame["repeat"]) == set(range(design["outer_repeats"])), "Invalid OOF repeats")
    _require(set(frame["outer_fold"]) == set(range(design["outer_splits"])), "Invalid OOF folds")
    _require(not frame["sample_id"].str.strip().eq("").any(), "Empty OOF sample ID")
    _require(not frame["group_surrogate"].str.strip().eq("").any(), "Empty OOF group surrogate")
    values = pd.to_numeric(frame["raw_prediction"], errors="coerce")
    _require(values.map(math.isfinite).all(), "Non-finite OOF raw_prediction")
    _require(not frame.duplicated(["route", "repeat", "sample_id"]).any(), "Duplicate OOF predictions")
    first = None
    for repeat in range(design["outer_repeats"]):
        reference = None
        for route in ROUTES:
            group = frame.loc[(frame["repeat"] == repeat) & (frame["route"] == route)]
            group = group.sort_values("sample_id").reset_index(drop=True)
            _require(len(group) == n_samples and set(group["y_true"]) == {0, 1}, "Incomplete OOF coverage")
            _require(set(group["outer_fold"]) == set(range(design["outer_splits"])),
                     "Incomplete OOF folds within repeat/route")
            _require(group.groupby("group_surrogate")["outer_fold"].nunique().eq(1).all(),
                     "OOF group spans multiple folds within repeat")
            _require(group.groupby("outer_fold")["y_true"].nunique().eq(2).all(),
                     "Outer fold lacks both classes")
            parity = group[["sample_id", "y_true", "outer_fold", "group_surrogate"]]
            if reference is not None:
                _require(parity.equals(reference), "OOF route identity/fold mismatch")
            reference = parity
        stable = reference.drop(columns="outer_fold")
        if first is not None:
            _require(stable.equals(first), "OOF identities differ between repeats")
        first = stable


def validate_execution(entry: dict, *, artifacts_root: Path, config: Mapping,
                       bindings: Mapping, expected_source_revision: Optional[Mapping],
                       dataset: Mapping, source_artifacts_root: Optional[str] = None) -> dict | None:
    """Authenticate one native runner terminal and return a context effect or None.

    Public seam for small synthetic fixtures. Call load_h1_provenance or
    load_decoupled_h1_provenance for freeze, membership, and aggregation checks.
    """
    root = Path(artifacts_root).resolve()
    context = entry["context"]
    design = {key: config["validation"][key] for key in
              ("outer_splits", "outer_repeats", "inner_splits", "master_seed")}
    config_id = (f"confirmatory_{entry['dataset_id']}_{context['selector']}_k{context['k']}_"
                 f"{context['sampler']}_{context['classifier']}_"
                 f"seed{design['master_seed']}_cv{design['outer_splits']}x{design['outer_repeats']}_"
                 f"inner{design['inner_splits']}")
    _require(entry.get("config_id") == config_id, "Context/config_id mismatch")
    _require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", str(entry.get("run_id", "")))),
             "Invalid run_id")
    _require(isinstance(entry.get("attempt_id"), str) and bool(entry["attempt_id"].strip()),
             "Missing attempt_id")
    status = entry.get("terminal_status")
    _require(status in {"SUCCESS", "FAILED"}, "Pending execution cannot justify selection/skip")
    terminal = _reference(root, entry.get("terminal"))
    _require(terminal.name == f"status_{config_id}.{status}.json" and terminal.parent.name == "logs",
             "Terminal filename/context mismatch")
    marker = _json(terminal)
    dep_lock_sig = str(config.get("reproducibility", {}).get("dependency_lock_sha256") or "NO_LOCK")
    expected = {key: bindings[key] for key in ("configuration_sha256", "manifest_sha256")}
    expected.update(config_id=config_id, run_id=entry["run_id"], dataset_id=entry["dataset_id"],
                    study_phase="confirmatory", run_status=status,
                    dataset_sha256=dataset["sha256_checksum"],
                    dependency_lock_sha256=dep_lock_sig,
                    execution_scope="CONFIRMATORY", configuration_status="APPROVED")
    _matches(marker, expected, "terminal")
    revision_hash = (
        source_revision_sha256(expected_source_revision)
        if expected_source_revision is not None
        else None
    )
    if revision_hash is not None:
        _require(source_revision_sha256(marker.get("source_revision", {})) == revision_hash,
                 "Terminal source revision mismatch")
    table_identity = {key: expected[key] for key in ("run_id", "configuration_sha256", "manifest_sha256",
                                                   "dataset_sha256", "dependency_lock_sha256")}
    trace_identity = {**table_identity, **context, "dataset": entry["dataset_id"],
                      "study_phase": "confirmatory", "cohort_family": dataset["cohort_family"]}
    oof_identity = {**table_identity, "dataset_id": entry["dataset_id"], "sampler_bundle": context["sampler"]}
    if status == "FAILED":
        stage = marker.get("failure_stage")
        _require(stage in {"OUTER_SPLIT", "FOUR_ROUTE_OUTER_FOLDS", "OOF_AGGREGATION"},
                 "Undocumented failure stage")
        partial = entry.get("partial_artifacts", {})
        if stage == "OUTER_SPLIT":
            _require(not partial and not any(k.endswith("_path") for k in marker),
                     "Unexpected artifacts for OUTER_SPLIT")
        else:
            _require(isinstance(partial, dict) and set(partial) == {"traces", "oof"},
                     "FAILED requires hashes of partial artifacts in index")
            frames = {}
            for label, identity in (("traces", trace_identity), ("oof", oof_identity)):
                path = _reference(root, partial[label])
                _require(path == _path(root, marker.get(f"partial_{label}_path"), relative=False, source_root=source_artifacts_root),
                         "Partial artifact path mismatch")
                prefix = "traces" if label == "traces" else "oof_predictions"
                _require(path == terminal.parent.parent / "raw" / f"{prefix}_{config_id}.partial.tsv",
                         "Partial artifact belongs to another attempt")
                if f"partial_{label}_sha256" in marker:
                    _hash(path, marker[f"partial_{label}_sha256"])
                frames[label] = _table(path, identity, empty_allowed=(label == "oof"))
            _trace_geometry(frames["traces"], design)
            _require("bundle_status" in frames["traces"], "Missing failed bundle statuses")
            statuses = frames["traces"]["bundle_status"].astype(str)
            allowed_partial = {
                "SUCCESS",
                "FAILED",
                "FAILED_GEOMETRIC_UNSUITABLE",
                "FAILED_OTHER",
                "SKIPPED_AFTER_FAILURE",
            }
            _require(
                statuses.map(
                    lambda val: val in allowed_partial or val.startswith("FAILED")
                ).all(),
                "Undocumented partial trace bundle_status",
            )
            failed = statuses.str.startswith("FAILED")
            skipped = statuses.eq("SKIPPED_AFTER_FAILURE")
            if stage == "FOUR_ROUTE_OUTER_FOLDS":
                _require(failed.any() and marker.get("failed_fold_count") == int(failed.sum()),
                         "FAILED fold evidence mismatch")
            else:
                _require(not failed.any() and not skipped.any(), "OOF_AGGREGATION contradicts failed folds")
        if stage != "FOUR_ROUTE_OUTER_FOLDS":
            _require(all(isinstance(marker.get(k), str) and marker[k].strip()
                         for k in ("failure_type", "error")), "FAILED lacks error documentation")
        return None

    paths = {}
    for label, folder, prefix, suffix in (("summary", "summary", "summary", "json"),
                                          ("traces", "raw", "traces", "tsv"),
                                          ("oof", "raw", "oof_predictions", "tsv")):
        path = _path(root, marker.get(f"{label}_path"), relative=False, source_root=source_artifacts_root)
        _require(path == terminal.parent.parent / folder / f"{prefix}_{config_id}.{suffix}",
                 "Artifact belongs to another context/attempt")
        _hash(path, marker.get(f"{label}_sha256"))
        paths[label] = path
    summary = _json(paths["summary"])
    _matches(summary, {**expected, **context, "design": design,
                       "cohort_family": dataset["cohort_family"], "route_bundle": list(ROUTES),
                       "primary_endpoint": "AUPRC_PRECAL_FOLD_WEIGHTED_OOF",
                       "calibration_mode": "CALIBRATION_FREE", "failed_folds_count": 0},
             "summary")
    if revision_hash is not None:
        _require(source_revision_sha256(summary.get("source_revision", {})) == revision_hash,
                 "Summary source revision mismatch")
    _require(_path(root, summary.get("oof_predictions_path"), relative=False, source_root=source_artifacts_root) == paths["oof"],
             "Summary OOF path mismatch")
    n_samples = int(dataset["n_samples"])
    _require(summary.get("n_samples") == n_samples, "Summary sample count mismatch")
    traces = _table(paths["traces"], trace_identity)
    _trace_geometry(traces, design)
    for key in ("bundle_status", *(f"status_{route.lower()}" for route in ROUTES)):
        _require(key in traces and set(traces[key]) == {"SUCCESS"}, "Non-successful trace bundle")
    oof = _table(paths["oof"], oof_identity)
    _oof_geometry(oof, design, n_samples)
    count = 4 * design["outer_repeats"] * n_samples
    _require(len(oof) == count == marker.get("oof_row_count") == summary.get("oof_expected_row_count"),
             "OOF row count mismatch")
    delta = summary.get("Delta_AUPRC")
    _require(type(delta) in (int, float) and math.isfinite(delta) and -1 <= delta <= 1,
             "Invalid summary Delta_AUPRC")
    repeat_deltas = []
    repeats = pd.to_numeric(oof["repeat"], errors="raise")
    for repeat in range(design["outer_repeats"]):
        scores = {}
        for route in ("E1", "E2"):
            group = oof.loc[(repeats == repeat) & oof["route"].eq(route)]
            y_num = pd.to_numeric(group["y_true"], errors="raise")
            raw_num = pd.to_numeric(group["raw_prediction"], errors="raise")
            fold_num = pd.to_numeric(group["outer_fold"], errors="raise")
            fold_aps = []
            fold_weights = []
            for _, idx in group.groupby(fold_num, sort=True).groups.items():
                y_fold = y_num.loc[idx].to_numpy(dtype=int)
                raw_fold = raw_num.loc[idx].to_numpy(dtype=float)
                fold_aps.append(float(average_precision_score(y_fold, raw_fold)))
                fold_weights.append(int(np.sum(y_fold == 1)))
            scores[route] = float(np.average(fold_aps, weights=fold_weights))
        repeat_deltas.append(scores["E2"] - scores["E1"])
    authenticated_delta = sum(repeat_deltas) / len(repeat_deltas)
    _require(abs(delta - authenticated_delta) <= 1e-12,
             "Summary Delta_AUPRC differs from authenticated precalibrated OOF")
    oof_baseline_digest = _compute_oof_baseline_digest(oof)
    if "baseline_digest_sha256" in summary:
        summary_digest = summary.get("baseline_digest_sha256")
        _require(
            isinstance(summary_digest, str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", summary_digest)),
            "Invalid summary baseline_digest_sha256",
        )
    result = {
        "dataset_id": entry["dataset_id"],
        "cohort_family": str(dataset["cohort_family"]).strip(),
        **{k: context[k] for k in CONTEXT_FIELDS},
        "Delta_AUPRC": authenticated_delta,
        "status": "SUCCESS",
        "experimental_unit": "dataset",
        "baseline_digest_sha256": oof_baseline_digest,
    }
    if "baseline_digest_sha256" in summary:
        result["summary_baseline_digest_sha256"] = summary["baseline_digest_sha256"]
    return result


@dataclass
class H1Provenance:
    context_effects: pd.DataFrame
    selected_dataset_ids: tuple[str, ...]
    failed_dataset_ids: tuple[str, ...]
    audit: dict


def crosscheck_context_effects(expected: pd.DataFrame, observed: pd.DataFrame) -> None:
    """Exact semantic equality, independent of row order and numeric CSV spelling."""
    aggregate_h1_context_effects(observed)
    _require(set(observed.columns) == set(EFFECT_COLUMNS), "Unexpected TSV columns")
    def normalized(frame):
        frame = frame[EFFECT_COLUMNS].copy()
        for field in ("k", "Delta_AUPRC"):
            frame[field] = pd.to_numeric(frame[field], errors="raise")
        return frame.sort_values(EFFECT_COLUMNS[:6]).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(normalized(expected), normalized(observed),
                                      check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise H1ProvenanceError("TSV differs from authenticated context effects") from exc


def load_h1_provenance(frozen_candidates: str | Path, execution_index: str | Path, *,
                       config: Mapping, manifest_path: str | Path, cache_dir: str | Path,
                       project_root: str | Path, expected_source_revision: Mapping,
                       context_effects_tsv: str | Path | None = None) -> H1Provenance:
    """Validate actual bytes and select the first 40 complete frozen candidates.

    Caller must first enforce scientific approval, active environment and capture
    the real clean/tagged source revision. This loader also revalidates manifest
    membership, the config-pinned approval record/lock, and revision bindings.
    It never writes files or performs statistical inference.
    """
    root = Path(project_root).resolve()
    frozen_path, index_path = Path(frozen_candidates).resolve(), Path(execution_index).resolve()
    frozen, index = _json(frozen_path), _json(index_path)
    bindings = {"schema_version": 1, "configuration_sha256": canonical_config_sha256(config),
                "manifest_sha256": compute_sha256(str(manifest_path)),
                "source_revision_sha256": source_revision_sha256(expected_source_revision)}
    for label, payload in (("frozen", frozen), ("index", index)):
        _matches(payload, bindings, label)
        _require(type(payload.get("schema_version")) is int, "Invalid schema version")
    _hash(frozen_path, index.get("frozen_candidates_sha256"))
    governance = config["governance"]
    approval_path = _path(root, governance.get("approval_record_path"))
    _hash(approval_path, governance.get("approval_record_sha256"))
    _require(approval_path not in (frozen_path, index_path), "Freeze cannot self-approve")
    approval = _json(approval_path).get("h1_freeze", {})
    _matches(approval, {"schema_version": 1, "status": "APPROVED",
                        "approver_roles": governance.get("approver_roles"),
                        "approved_at_utc": governance.get("approved_at_utc")}, "freeze approval")
    _require(type(approval.get("schema_version")) is int, "Invalid approval schema version")
    _require(bool(approval.get("approver_roles")) and approval.get("approved_at_utc") not in
             (None, "", "PENDING"), "Freeze approval is pending")
    ids = frozen.get("dataset_ids")
    _require(isinstance(ids, list) and all(isinstance(i, str) and i.strip() == i and i for i in ids),
             "Invalid frozen candidate IDs")
    _require(len(ids) == len(set(ids)) and len(ids) >= H1_COMPLETE_DATASET_COUNT,
             "Frozen IDs must be unique, ordered and at least 40")
    _require(config.get("failure_policy") == FAILURE_POLICY == frozen.get("failure_policy")
             and config.get("inference", {}).get("failed_dataset_policy") == "FAIL_DATASET_ADVANCE_FROZEN_LIST",
             "Incompatible frozen failure policy")
    calibration_mode = approval.get("calibration_mode")
    _require(
        calibration_mode == "CALIBRATION_FREE"
        and config["calibration"].get("mode") == "CALIBRATION_FREE"
        and config["calibration"].get("enabled") is False
        and frozen.get("calibration_mode") == "CALIBRATION_FREE",
        "Missing/unapproved calibration_mode=CALIBRATION_FREE",
    )
    selection = {"schema_version": 1, "dataset_ids": ids,
                 "failure_policy": frozen["failure_policy"], "calibration_mode": calibration_mode}
    _require(approval.get("selection_sha256") == json_sha256(selection), "Unapproved frozen order/policy")
    lock = _path(root, config["reproducibility"].get("dependency_lock"))
    _hash(lock, config["reproducibility"].get("dependency_lock_sha256"))
    report = validate_manifest(str(manifest_path), str(cache_dir), mode="confirmatory")
    _require(report.is_valid, "Invalid manifest: " + "; ".join(report.errors))
    _require(set(ids) == set(report.eligible_confirmatory_ids), "Frozen list differs from eligible frame")
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False).set_index("dataset_id")
    artifact_root = _path(root, index.get("artifacts_root"), directory=True)
    entries = index.get("executions")
    _require(isinstance(entries, list), "Missing executions list")
    grid = set(itertools.product(H1_SAMPLERS, H1_INCLUDED_SELECTORS, H1_INCLUDED_K_VALUES, ("LR", "RF", "SVM")))
    grouped = {dataset_id: {} for dataset_id in ids}
    attempts, terminals = set(), set()
    for entry in entries:
        _require(isinstance(entry, dict) and entry.get("dataset_id") in grouped, "Unknown execution dataset")
        context = entry.get("context", {})
        _require(set(context) == set(CONTEXT_FIELDS) and type(context.get("k")) is int,
                 "Invalid execution context")
        key = tuple(context[field] for field in CONTEXT_FIELDS)
        _require(key in grid, "Unapproved context")
        ds = grouped[entry["dataset_id"]]
        _require(key not in ds, "Ambiguous context attempts/retries")
        attempt = (entry.get("run_id"), entry.get("config_id"))
        _require(all(isinstance(value, str) and value.strip() for value in attempt) and attempt not in attempts,
                 "Missing/duplicate execution identity")
        _require(isinstance(entry.get("attempt_id"), str) and bool(entry["attempt_id"].strip()),
                 "Missing attempt_id label")
        attempts.add(attempt)
        _require(entry.get("terminal_status") in {"SUCCESS", "FAILED", "PENDING", "RUNNING"}, "Unknown terminal status")
        if entry["terminal_status"] in {"SUCCESS", "FAILED"}:
            terminal = _reference(artifact_root, entry.get("terminal"))
            _require(terminal not in terminals, "Duplicate terminal reference")
            terminals.add(terminal)
        else:
            _require(not entry.get("terminal"), "Pending entry declares terminal")
        ds[key] = entry
    # Include unindexed siblings/retries; a newer file never supersedes evidence.
    markers = {}
    for path in artifact_root.rglob("status_*.json"):
        _require(artifact_root in path.resolve().parents, "Unconfined terminal marker")
        payload = _json(path)
        if payload.get("dataset_id") in grouped:
            config_id = payload.get("config_id")
            _require(isinstance(config_id, str) and config_id not in markers, "Ambiguous terminal siblings/retries")
            markers[config_id] = path.resolve()
            _require(path.resolve() in terminals or payload.get("run_status") == "RUNNING",
                     "Unindexed terminal attempt")
    selected, failed_ids, rows = [], [], []
    for dataset_id in ids:
        ds = grouped[dataset_id]
        terminal_failures = [entry for entry in ds.values() if entry["terminal_status"] == "FAILED"]
        if terminal_failures:
            for entry in terminal_failures:
                validate_execution(entry, artifacts_root=artifact_root, config=config,
                                   bindings=bindings, expected_source_revision=expected_source_revision,
                                   dataset=manifest.loc[dataset_id].to_dict())
            failed_ids.append(dataset_id)
            continue
        _require(set(ds) == grid, f"{dataset_id}: missing/pending contexts; cannot skip")
        effects = []
        for entry in ds.values():
            effect = validate_execution(entry, artifacts_root=artifact_root, config=config,
                                        bindings=bindings, expected_source_revision=expected_source_revision,
                                        dataset=manifest.loc[dataset_id].to_dict())
            effects.append(effect)
        if any(effect is None for effect in effects):
            failed_ids.append(dataset_id)
        else:
            by_subcontext: dict[tuple[str, int, str], list[dict]] = {}
            for effect in effects:
                sub_key = (
                    str(effect["selector"]),
                    int(effect["k"]),
                    str(effect["classifier"]),
                )
                by_subcontext.setdefault(sub_key, []).append(effect)
            for sub_key, bundle_group in by_subcontext.items():
                _require(
                    len(bundle_group) == len(H1_SAMPLERS),
                    f"{dataset_id} {sub_key}: incomplete sampler bundle group",
                )
                try:
                    require_identical_baseline_digests(bundle_group)
                except ValueError as exc:
                    raise H1ProvenanceError(
                        f"{dataset_id} {sub_key}: R0 baseline digest mismatch across sampler bundles: {exc}"
                    ) from exc
                if any("summary_baseline_digest_sha256" in item for item in bundle_group):
                    _require(
                        all("summary_baseline_digest_sha256" in item for item in bundle_group),
                        f"{dataset_id} {sub_key}: incomplete summary baseline_digest_sha256 across sampler bundles",
                    )
                    try:
                        require_identical_baseline_digests(
                            [
                                {"baseline_digest_sha256": item["summary_baseline_digest_sha256"]}
                                for item in bundle_group
                            ]
                        )
                    except ValueError as exc:
                        raise H1ProvenanceError(
                            f"{dataset_id} {sub_key}: summary baseline digest mismatch across sampler bundles: {exc}"
                        ) from exc
            selected.append(dataset_id)
            rows.extend(effects)
        if len(selected) == H1_COMPLETE_DATASET_COUNT:
            break
    _require(len(selected) == H1_COMPLETE_DATASET_COUNT, "Fewer than 40 complete datasets; no inference")
    validate_h1_analysis_membership(report, selected, design_size=H1_COMPLETE_DATASET_COUNT)
    frame = pd.DataFrame(rows, columns=EFFECT_COLUMNS)
    aggregate_h1_context_effects(frame)
    if context_effects_tsv is not None:
        crosscheck_context_effects(frame, pd.read_csv(context_effects_tsv, sep="\t", dtype={"dataset_id": str},
                                                    float_precision="round_trip"))
    return H1Provenance(frame, tuple(selected), tuple(failed_ids), {
        **bindings, "frozen_candidates_sha256": compute_sha256(str(frozen_path)),
        "execution_index_sha256": compute_sha256(str(index_path)),
        "freeze_approval_record_sha256": compute_sha256(str(approval_path)),
        "selected_dataset_ids": selected, "failed_dataset_ids": failed_ids,
        "selection_rule": "FIRST_40_COMPLETE_IN_APPROVED_FROZEN_ORDER",
        "calibration_mode": calibration_mode,
    })


@dataclass
class DecoupledH1Provenance:
    """Authenticated provenance with per-(dataset, sampler) failure isolation."""

    core_context_effects: pd.DataFrame
    secondary_context_effects: dict[str, pd.DataFrame]
    core_sampler_effects: pd.DataFrame
    secondary_sampler_effects: dict[str, pd.DataFrame]
    four_sampler_complete_effects: pd.DataFrame
    core_selected_dataset_ids: tuple[str, ...]
    core_failed_dataset_ids: tuple[str, ...]
    secondary_completed_dataset_ids: dict[str, tuple[str, ...]]
    secondary_failed_dataset_ids: dict[str, tuple[str, ...]]
    failure_records: pd.DataFrame
    audit: dict


def load_decoupled_h1_provenance(
    frozen_candidates: str | Path,
    execution_index: str | Path,
    *,
    config: Mapping,
    manifest_path: str | Path,
    cache_dir: str | Path,
    project_root: str | Path,
    expected_source_revision: Optional[Mapping] = None,
    core_samplers: tuple[str, ...] | list[str] = H1_CORE_SAMPLERS,
    secondary_samplers: tuple[str, ...] | list[str] = H1_SECONDARY_SAMPLERS,
    min_datasets: int = H1_MIN_COMPLETE_DATASETS,
    max_datasets: Optional[int] = None,
    require_strict_governance: bool = False,
    source_artifacts_root: Optional[str] = None,
) -> DecoupledH1Provenance:
    """Authenticate H1 execution artifacts while isolating secondary (ADASYN) attrition per sampler.

    A failure in ``secondary_samplers`` (e.g., ADASYN 0/0 separability singularity on E1)
    is logged in ``failure_records`` without disqualifying that dataset from the
    zero-attrition ``core_samplers`` (SMOTE, ROS, RUS) analysis.
    """
    root = Path(project_root).resolve()
    frozen_path, index_path = Path(frozen_candidates).resolve(), Path(execution_index).resolve()
    frozen, index = _json(frozen_path), _json(index_path)

    bindings: dict[str, Any] = {
        "schema_version": 1,
        "configuration_sha256": canonical_config_sha256(config),
        "manifest_sha256": compute_sha256(str(manifest_path)),
    }
    if expected_source_revision is not None:
        bindings["source_revision_sha256"] = source_revision_sha256(expected_source_revision)

    for label, payload in (("frozen", frozen), ("index", index)):
        _matches(payload, bindings, label)
        _require(type(payload.get("schema_version")) is int, f"Invalid schema version in {label}")
    _hash(frozen_path, index.get("frozen_candidates_sha256"))

    governance = config.get("governance", {})
    approval_rel = governance.get("approval_record_path")
    has_external_approval = bool(
        isinstance(approval_rel, str)
        and approval_rel.strip()
        and approval_rel.strip().upper() not in {"PENDING", "NOT_REQUIRED_PRAGMATIC_MODE"}
    )
    approval_hash: Optional[str] = None
    calibration_mode = str(config.get("calibration", {}).get("mode", "")).strip()
    _require(
        calibration_mode == "CALIBRATION_FREE"
        and config.get("calibration", {}).get("enabled") is False
        and frozen.get("calibration_mode") == "CALIBRATION_FREE",
        "Missing/unapproved calibration_mode=CALIBRATION_FREE",
    )

    ids = frozen.get("dataset_ids")
    _require(
        isinstance(ids, list)
        and all(isinstance(i, str) and i.strip() == i and i for i in ids)
        and len(ids) == len(set(ids))
        and len(ids) >= min_datasets,
        f"Frozen IDs must be unique and at least {min_datasets}",
    )
    selection = {
        "schema_version": 1,
        "dataset_ids": ids,
        "failure_policy": frozen.get("failure_policy"),
        "calibration_mode": calibration_mode,
    }
    if require_strict_governance or has_external_approval:
        approval_path = _path(root, approval_rel)
        approval_hash = _hash(approval_path, governance.get("approval_record_sha256"))
        _require(approval_path not in (frozen_path, index_path), "Freeze cannot self-approve")
        approval = _json(approval_path).get("h1_freeze", {})
        _matches(
            approval,
            {
                "schema_version": 1,
                "status": "APPROVED",
                "approver_roles": governance.get("approver_roles"),
                "approved_at_utc": governance.get("approved_at_utc"),
            },
            "freeze approval",
        )
        _require(
            approval.get("selection_sha256") == json_sha256(selection),
            "Unapproved frozen order/policy",
        )

    lock_val = config.get("reproducibility", {}).get("dependency_lock")
    has_lock = bool(
        isinstance(lock_val, str)
        and lock_val.strip()
        and lock_val.strip().upper() not in {"PENDING", "NOT_REQUIRED_PRAGMATIC_MODE", "NONE"}
    )
    if require_strict_governance or has_lock:
        lock = _path(root, lock_val)
        _hash(lock, config["reproducibility"].get("dependency_lock_sha256"))

    report = validate_manifest(
        str(manifest_path),
        str(cache_dir),
        mode="confirmatory",
        min_datasets=min_datasets,
    )
    _require(report.is_valid, "Invalid manifest: " + "; ".join(report.errors))
    _require(set(ids) == set(report.eligible_confirmatory_ids), "Frozen list differs from eligible frame")

    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False).set_index("dataset_id")
    artifact_root = _path(root, index.get("artifacts_root"), directory=True)
    entries = index.get("executions")
    _require(isinstance(entries, list), "Missing executions list")

    core_tup = tuple(str(s).upper() for s in core_samplers)
    sec_tup = tuple(str(s).upper() for s in secondary_samplers if str(s).upper() not in core_tup)
    all_samplers = tuple(dict.fromkeys([*core_tup, *sec_tup]))
    selectors = tuple(str(s).upper() for s in config["search_space"]["selectors"])
    k_values = tuple(int(k) for k in config["search_space"]["k_values"])
    classifiers = tuple(
        str(name).upper()
        for name, spec in config["models"].items()
        if isinstance(spec, Mapping) and spec.get("inclusion") == "INCLUDED"
    )
    grid = set(itertools.product(all_samplers, selectors, k_values, classifiers))

    grouped: dict[str, dict[tuple[str, str, int, str], dict]] = {dataset_id: {} for dataset_id in ids}
    attempts, terminals = set(), set()
    for entry in entries:
        _require(isinstance(entry, dict) and entry.get("dataset_id") in grouped, "Unknown execution dataset")
        context = entry.get("context", {})
        _require(set(context) == set(CONTEXT_FIELDS) and type(context.get("k")) is int, "Invalid execution context")
        key = (
            str(context["sampler"]).upper(),
            str(context["selector"]).upper(),
            int(context["k"]),
            str(context["classifier"]).upper(),
        )
        _require(key in grid, f"Unapproved decoupled context: {key}")
        ds = grouped[entry["dataset_id"]]
        _require(key not in ds, "Ambiguous context attempts/retries")
        attempt = (entry.get("run_id"), entry.get("config_id"))
        _require(
            all(isinstance(value, str) and value.strip() for value in attempt) and attempt not in attempts,
            "Missing/duplicate execution identity",
        )
        _require(
            isinstance(entry.get("attempt_id"), str) and bool(entry["attempt_id"].strip()),
            "Missing attempt_id label",
        )
        attempts.add(attempt)
        _require(
            entry.get("terminal_status") in {"SUCCESS", "FAILED", "PENDING", "RUNNING"},
            "Unknown terminal status",
        )
        if entry["terminal_status"] in {"SUCCESS", "FAILED"}:
            terminal = _reference(artifact_root, entry.get("terminal"))
            _require(terminal not in terminals, "Duplicate terminal reference")
            terminals.add(terminal)
        else:
            _require(not entry.get("terminal"), "Pending entry declares terminal")
        ds[key] = entry

    all_effect_rows: list[dict] = []
    for dataset_id in ids:
        ds = grouped[dataset_id]
        _require(set(ds) == grid, f"{dataset_id}: missing/pending decoupled contexts; cannot skip")
        ds_row = manifest.loc[dataset_id].to_dict()
        cohort_fam = str(ds_row["cohort_family"]).strip()
        ds_success_effects: list[dict] = []
        for ctx_key, entry in ds.items():
            sampler_name, sel_name, k_val, clf_name = ctx_key
            if entry["terminal_status"] == "FAILED":
                validate_execution(
                    entry,
                    artifacts_root=artifact_root,
                    config=config,
                    bindings=bindings,
                    expected_source_revision=expected_source_revision,
                    dataset=ds_row,
                    source_artifacts_root=source_artifacts_root,
                )
                all_effect_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "cohort_family": cohort_fam,
                        "sampler": sampler_name,
                        "selector": sel_name,
                        "k": k_val,
                        "classifier": clf_name,
                        "Delta_AUPRC": np.nan,
                        "status": "FAILED",
                        "experimental_unit": "dataset",
                    }
                )
            else:
                effect = validate_execution(
                    entry,
                    artifacts_root=artifact_root,
                    config=config,
                    bindings=bindings,
                    expected_source_revision=expected_source_revision,
                    dataset=ds_row,
                    source_artifacts_root=source_artifacts_root,
                )
                if effect is None:
                    all_effect_rows.append(
                        {
                            "dataset_id": dataset_id,
                            "cohort_family": cohort_fam,
                            "sampler": sampler_name,
                            "selector": sel_name,
                            "k": k_val,
                            "classifier": clf_name,
                            "Delta_AUPRC": np.nan,
                            "status": "FAILED",
                            "experimental_unit": "dataset",
                        }
                    )
                else:
                    ds_success_effects.append(effect)
                    all_effect_rows.append({k: effect[k] for k in EFFECT_COLUMNS})

        # Verify identical R0 baseline digests across all completing samplers per (selector, k, classifier)
        by_sub: dict[tuple[str, int, str], list[dict]] = {}
        for eff in ds_success_effects:
            sub_k = (str(eff["selector"]).upper(), int(eff["k"]), str(eff["classifier"]).upper())
            by_sub.setdefault(sub_k, []).append(eff)
        for sub_k, group_list in by_sub.items():
            if len(group_list) > 1:
                try:
                    require_identical_baseline_digests(group_list)
                except ValueError as exc:
                    raise H1ProvenanceError(
                        f"{dataset_id} {sub_k}: R0 baseline digest mismatch across sampler bundles: {exc}"
                    ) from exc

        if max_datasets is not None:
            core_done = all(
                all(ds[(s, sel, kv, cl)]["terminal_status"] == "SUCCESS" for sel in selectors for kv in k_values for cl in classifiers)
                for s in core_tup
            )
            if core_done:
                completed_so_far = sum(
                    1
                    for prev_id in ids[: ids.index(dataset_id) + 1]
                    if all(
                        grouped[prev_id][(s, sel, kv, cl)]["terminal_status"] == "SUCCESS"
                        for s in core_tup
                        for sel in selectors
                        for kv in k_values
                        for cl in classifiers
                    )
                )
                if completed_so_far >= max_datasets:
                    break

    raw_df = pd.DataFrame(all_effect_rows)
    decoupled = aggregate_decoupled_benchmark_effects(
        raw_df,
        core_samplers=core_tup,
        secondary_samplers=sec_tup,
        selectors=selectors,
        k_values=k_values,
        classifiers=classifiers,
    )
    validate_h1_analysis_membership(
        report,
        decoupled["core_completed_dataset_ids"],
        min_datasets=min_datasets,
    )
    return DecoupledH1Provenance(
        core_context_effects=decoupled["core_context_effects"],
        secondary_context_effects=decoupled["secondary_context_effects"],
        core_sampler_effects=decoupled["core_sampler_effects"],
        secondary_sampler_effects=decoupled["secondary_sampler_effects"],
        four_sampler_complete_effects=decoupled["four_sampler_complete_effects"],
        core_selected_dataset_ids=tuple(decoupled["core_completed_dataset_ids"]),
        core_failed_dataset_ids=tuple(decoupled["core_failed_dataset_ids"]),
        secondary_completed_dataset_ids={
            s: tuple(v) for s, v in decoupled["secondary_completed_dataset_ids"].items()
        },
        secondary_failed_dataset_ids={
            s: tuple(v) for s, v in decoupled["secondary_failed_dataset_ids"].items()
        },
        failure_records=decoupled["failure_records"],
        audit={
            **bindings,
            "frozen_candidates_sha256": compute_sha256(str(frozen_path)),
            "execution_index_sha256": compute_sha256(str(index_path)),
            "freeze_approval_record_sha256": approval_hash,
            "core_selected_dataset_ids": list(decoupled["core_completed_dataset_ids"]),
            "core_failed_dataset_ids": list(decoupled["core_failed_dataset_ids"]),
            "secondary_completed_dataset_ids": decoupled["secondary_completed_dataset_ids"],
            "secondary_failed_dataset_ids": decoupled["secondary_failed_dataset_ids"],
            "selection_rule": "ALL_ELIGIBLE_DATASETS_PER_SAMPLER_ISOLATED",
            "calibration_mode": calibration_mode,
        },
    )
