#!/usr/bin/env python3
"""Cross-infrastructure parity verifier: SLURM HPC (v60_full) vs GCP Compute Engine (h1_v60).

Streams all 5,328 task summary JSONs directly from `confirmatory_runs_v60_summary.tar.gz`
(SLURM primary) and `summary_v60.zip` (GCP independent replication), aligns tasks 1:1 by
`(dataset_id, config_id)`, and verifies exact numerical parity across all scientific metrics
while cataloging infrastructure-only provenance differences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import tarfile
import zipfile
from typing import Any


def iter_numeric_leaves(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
    """Recursively yield (dotted_key, float_value) for numeric leaves."""
    out: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            out.extend(iter_numeric_leaves(obj[k], f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            out.extend(iter_numeric_leaves(val, f"{prefix}[{idx}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append((prefix, float(obj)))
    return out


SCIENTIFIC_TOP_KEYS = [
    "Delta_AUPRC",
    "e1_auprc_mean",
    "e2_auprc_mean",
    "mean_delta_auprc",
    "std_delta_auprc",
    "mean_delta_rocauc",
    "deltas_auprc_per_repeat",
    "route_metrics",
    "feature_selection_stability",
    "secondary_calibration",
    "descriptive_contrasts",
    "mean_best_inner_auprc_by_route",
    "mean_best_inner_roc_auc_by_route",
    "mean_outer_train_auprc_by_route",
    "mean_outer_train_roc_auc_by_route",
    "mean_pi_train_effective_by_route",
    "train_val_auprc_gap_by_route",
    "volume_baseline_safeguard",
    "failed_folds_count",
]


def load_slurm_tar(tar_path: pathlib.Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], str]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    file_hashes: dict[tuple[str, str], str] = {}
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".json")):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            raw = f.read()
            obj = json.loads(raw.decode("utf-8"))
            key = (obj["dataset_id"], obj["config_id"])
            records[key] = obj
            file_hashes[key] = hashlib.sha256(raw).hexdigest()
    return records, file_hashes


def load_gcp_zip(zip_path: pathlib.Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], str]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    file_hashes: dict[tuple[str, str], str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            raw = zf.read(name)
            obj = json.loads(raw.decode("utf-8"))
            key = (obj["dataset_id"], obj["config_id"])
            records[key] = obj
            file_hashes[key] = hashlib.sha256(raw).hexdigest()
    return records, file_hashes


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 5,328-task scientific parity between SLURM v60_full and GCP h1_v60.")
    parser.add_argument("--slurm-tar", type=pathlib.Path, required=True)
    parser.add_argument("--gcp-zip", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    slurm_recs, slurm_hashes = load_slurm_tar(args.slurm_tar)
    gcp_recs, gcp_hashes = load_gcp_zip(args.gcp_zip)

    slurm_keys = set(slurm_recs.keys())
    gcp_keys = set(gcp_recs.keys())
    common_keys = sorted(slurm_keys & gcp_keys)

    assert len(slurm_keys) == 5328, f"Expected 5328 SLURM tasks, got {len(slurm_keys)}"
    assert len(gcp_keys) == 5328, f"Expected 5328 GCP tasks, got {len(gcp_keys)}"
    assert len(common_keys) == 5328, f"Expected 5328 common tasks, got {len(common_keys)}"

    max_abs_delta_auprc = 0.0
    max_abs_by_top_key: dict[str, float] = {k: 0.0 for k in SCIENTIFIC_TOP_KEYS}
    mismatch_details: list[dict[str, Any]] = []

    config_hashes_slurm: set[str] = set()
    config_hashes_gcp: set[str] = set()
    dataset_sha_mismatches = 0
    raw_file_sha_matches = 0
    slurm_git_null_count = 0
    gcp_git_null_count = 0
    slurm_git_null_max_delta = 0.0
    slurm_total_wall_ms = 0.0
    gcp_total_wall_ms = 0.0
    slurm_src_revs: set[str] = set()
    gcp_src_revs: set[str] = set()

    for key in common_keys:
        s = slurm_recs[key]
        g = gcp_recs[key]
        assert s.get("run_status") == "SUCCESS" and g.get("run_status") == "SUCCESS"
        config_hashes_slurm.add(str(s.get("configuration_sha256")))
        config_hashes_gcp.add(str(g.get("configuration_sha256")))
        if s.get("dataset_sha256") != g.get("dataset_sha256"):
            dataset_sha_mismatches += 1
        if slurm_hashes[key] == gcp_hashes[key]:
            raw_file_sha_matches += 1

        s_git = (s.get("source_revision") or {}).get("git_commit")
        g_git = (g.get("source_revision") or {}).get("git_commit")
        s_rev = (s.get("source_revision") or {}).get("source_revision_sha256")
        g_rev = (g.get("source_revision") or {}).get("source_revision_sha256")
        if s_rev:
            slurm_src_revs.add(str(s_rev))
        if g_rev:
            gcp_src_revs.add(str(g_rev))
        if s_git is None:
            slurm_git_null_count += 1
            slurm_git_null_max_delta = max(slurm_git_null_max_delta, abs(float(s["Delta_AUPRC"]) - float(g["Delta_AUPRC"])))
        if g_git is None:
            gcp_git_null_count += 1

        # Sum wall times across routes if present
        for rt in (s.get("pipeline_runtime") or {}).get("by_route", {}).values():
            slurm_total_wall_ms += float(rt.get("total_ms", 0.0))
        for rt in (g.get("pipeline_runtime") or {}).get("by_route", {}).values():
            gcp_total_wall_ms += float(rt.get("total_ms", 0.0))

        d_auprc = abs(float(s["Delta_AUPRC"]) - float(g["Delta_AUPRC"]))
        if d_auprc > max_abs_delta_auprc:
            max_abs_delta_auprc = d_auprc

        for tk in SCIENTIFIC_TOP_KEYS:
            s_leaves = dict(iter_numeric_leaves(s.get(tk), tk))
            g_leaves = dict(iter_numeric_leaves(g.get(tk), tk))
            if set(s_leaves.keys()) != set(g_leaves.keys()):
                mismatch_details.append({"task": key, "top_key": tk, "reason": "key_set_mismatch"})
                continue
            for lk, sv in s_leaves.items():
                gv = g_leaves[lk]
                if math.isnan(sv) and math.isnan(gv):
                    continue
                diff = abs(sv - gv)
                if diff > max_abs_by_top_key[tk]:
                    max_abs_by_top_key[tk] = diff
                if diff > 1e-12:
                    mismatch_details.append({"task": key, "leaf": lk, "slurm": sv, "gcp": gv, "abs_diff": diff})

    report = {
        "tasks_slurm": len(slurm_keys),
        "tasks_gcp": len(gcp_keys),
        "tasks_matched": len(common_keys),
        "configuration_sha256_slurm": sorted(config_hashes_slurm),
        "configuration_sha256_gcp": sorted(config_hashes_gcp),
        "dataset_sha256_mismatches": dataset_sha_mismatches,
        "raw_json_file_sha256_matches": raw_file_sha_matches,
        "slurm_git_commit_null_count": slurm_git_null_count,
        "gcp_git_commit_null_count": gcp_git_null_count,
        "slurm_git_null_subset_max_abs_delta_auprc": slurm_git_null_max_delta,
        "slurm_source_revision_sha256": sorted(slurm_src_revs),
        "gcp_source_revision_sha256": sorted(gcp_src_revs),
        "slurm_total_route_wall_hours": round(slurm_total_wall_ms / 3_600_000.0, 2),
        "gcp_total_route_wall_hours": round(gcp_total_wall_ms / 3_600_000.0, 2),
        "max_abs_diff_Delta_AUPRC": max_abs_delta_auprc,
        "max_abs_diff_by_scientific_section": max_abs_by_top_key,
        "scientific_mismatches_gt_1e_12": len(mismatch_details),
        "sample_mismatches": mismatch_details[:10],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.out_dir / "cross_infrastructure_parity_report.json"
    md_out = args.out_dir / "cross_infrastructure_parity_report.md"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Cross-Infrastructure Parity Report: SLURM (`v60_full`) vs GCP (`h1_v60`)",
        "",
        f"- **Matched Tasks:** `{len(common_keys)} / 5,328` (100% `SUCCESS` on both infrastructures)",
        f"- **Shared `configuration_sha256`:** `{sorted(config_hashes_slurm)[0]}`",
        f"- **Cohort `dataset_sha256` Mismatches:** `{dataset_sha_mismatches}`",
        f"- **Raw JSON File SHA-256 Overlap:** `{raw_file_sha_matches} / 5,328` (expected `0`: machine-specific `run_id`, `attempt_id`, local paths, `pipeline_runtime`, and `source_revision`)",
        f"- **Max `|ΔAUPRC_SLURM - ΔAUPRC_GCP|`:** `{max_abs_delta_auprc:.3e}`",
        f"- **SLURM `git_commit: null` Subset (`{slurm_git_null_count}` tasks) Max `|ΔAUPRC|`:** `{slurm_git_null_max_delta:.3e}`",
        f"- **Scientific Mismatches (`> 1e-12`) Across All Numeric Fields:** `{len(mismatch_details)}`",
        "",
        "## Max Absolute Difference by Scientific Field Group",
        "",
        "| Scientific Field | Max Abs Diff |",
        "| --- | ---: |",
    ]
    for tk, val in max_abs_by_top_key.items():
        md_lines.append(f"| `{tk}` | `{val:.3e}` |")
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Matched {len(common_keys)}/5328 tasks | max_abs_Delta_AUPRC={max_abs_delta_auprc:.3e} | mismatches(>1e-12)={len(mismatch_details)}")
    print(f"SLURM git_null={slurm_git_null_count} (max_diff={slurm_git_null_max_delta:.3e}) | GCP git_null={gcp_git_null_count}")
    print(f"Saved: {json_out} and {md_out}")
    return 0 if len(mismatch_details) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
