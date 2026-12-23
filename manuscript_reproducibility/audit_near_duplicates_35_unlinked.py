#!/usr/bin/env python3
"""Standalone reproducible feature-space near-duplicate audit for the 37 radMLBench cohorts.

Purpose
-------
In the v60_full benchmark archive, row-level feature CSVs for the 37 retained radMLBench
cohorts (pinned at commit f757f7b2f2659800a5c0951ec91ff9b37abab130) are stored in the frozen
dataset cache (`data/*.csv.gz`). Only Wang2024 had verified native multi-lesion grouping and
Huang2023 was grouped via a manifest override on z-scored GLCM Id (catching 5 Target=1 pairs
that were bit-identical on 852-854/855 features).

Run this script on the local directory containing the 37 cached radMLBench CSV/CSV.GZ files
(e.g., `data/*.csv.gz`) and optionally `--manifest docs/manifests/dataset_sampling_manifest.csv` to:
  1. Verify positive control recovery of the 5 bit-identical pairs in Huang2023.
  2. Scan all 35 unlinked READY cohorts for exact or near-duplicate feature rows using:
       - fraction of bit-identical feature entries (|x_i - x_j| <= eps_exact),
       - pairwise Pearson correlation (r >= corr_thresh), and
       - standardized Euclidean RMS distance on non-constant numeric features.
  3. Export a cohort-level summary CSV (`near_duplicate_audit_summary.csv`) and a pair-level
     flagged records CSV (`near_duplicate_flagged_pairs.csv`) for supplementary sensitivity
     analysis (H-Next-1).

Usage
-----
    python3 audit_near_duplicates_35_unlinked.py \
        --csv-dir /path/to/radmlbench_cached_csvs \
        --manifest /path/to/dataset_sampling_manifest.csv \
        --out-dir ./near_duplicate_audit_out
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd


RETAINED_37_COHORTS = [
    "Ahn2021",
    "Arita2018",
    "Brancato2023",
    "C4KC-KiTS",
    "Colorectal-Liver-Metastases",
    "Dai2023",
    "Deng2023",
    "Fusco2022",
    "Granata2024",
    "HCC-TACE-Seg",
    "HNSCC",
    "Head-Neck-PET-CT",
    "Head-Neck-Radiomics-HN1",
    "Hosny2018A",
    "Hosny2018C",
    "Huang2023",
    "Hunter2023",
    "ISPY1",
    "Keek2020",
    "LGG-1p19qDeletion",
    "LNDb",
    "Li2020",
    "Lu2019",
    "Meningioma-SEG-CLASS",
    "NSCLC-Radiogenomics",
    "PI-CAI",
    "Petrillo2023",
    "Prostate-MRI-US-Biopsy",
    "QIN-HEADNECK",
    "Ramella2018",
    "UCSF-PDGM",
    "UPENN-GBM",
    "Veeraraghavan2020",
    "WORC-Desmoid",
    "Wang2024",
    "Zhang2024A",
    "Zhang2024B",
]

LINKED_COHORTS = {"Wang2024", "Huang2023"}
META_COLS = {"ID", "Target", "id", "target", "patient_id", "PatientID", "SubjectID"}


def load_cohorts_from_manifest(manifest_path: pathlib.Path) -> list[str]:
    """Load sorted READY dataset_id entries from dataset_sampling_manifest.csv."""
    with manifest_path.open(encoding="utf-8") as fh:
        cohorts = sorted(
            row["dataset_id"]
            for row in csv.DictReader(fh)
            if row.get("status") == "READY"
        )
    if not cohorts:
        raise ValueError(f"No READY cohorts found in manifest: {manifest_path}")
    return cohorts


def audit_cohort_csv(
    cohort: str,
    csv_path: pathlib.Path,
    exact_frac_thresh: float = 0.95,
    corr_thresh: float = 0.999,
    l2_per_feat_thresh: float = 0.05,
    eps_exact: float = 1e-12,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scan all pairwise rows in one cohort CSV for exact or near-duplicate feature vectors."""
    df = pd.read_csv(csv_path)
    n_rows = len(df)
    id_col = next((c for c in ("ID", "id", "PatientID") if c in df.columns), None)
    target_col = next((c for c in ("Target", "target") if c in df.columns), None)

    feat_cols = [c for c in df.columns if c not in META_COLS]
    X_df = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    # Fill NaNs with column medians strictly for distance screening
    med = X_df.median(axis=0).fillna(0.0)
    X = X_df.fillna(med).to_numpy(dtype=np.float64)
    p_total = X.shape[1]

    # Non-constant columns for standardized correlation & L2 distance
    std = np.std(X, axis=0)
    keep = std > 0.0
    X_std = (X[:, keep] - np.mean(X[:, keep], axis=0)) / std[keep]
    p_nonconst = int(np.sum(keep))

    # Row-standardized matrix for Pearson r across features
    row_mean = np.mean(X_std, axis=1, keepdims=True)
    row_centered = X_std - row_mean
    row_norm = np.linalg.norm(row_centered, axis=1, keepdims=True)
    row_norm[row_norm == 0.0] = 1.0
    X_unit = row_centered / row_norm
    corr_mat = X_unit @ X_unit.T  # n x n pairwise Pearson correlation across features

    # Pairwise RMS Euclidean distance on z-scored features
    sq_norms = np.sum(X_std ** 2, axis=1)
    dist2 = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (X_std @ X_std.T))
    rms_l2 = np.sqrt(dist2 / max(p_nonconst, 1))

    tri_i, tri_j = np.triu_indices(n_rows, k=1)
    pair_corr = corr_mat[tri_i, tri_j]
    pair_rms_l2 = rms_l2[tri_i, tri_j]

    # Compute pairwise exact-equal feature counts directly in row chunks so high-magnitude
    # differences on 1-3 features never mask >=95% bit-identical pairs (e.g. Huang2023 193,208).
    pair_eq_count = np.empty(len(tri_i), dtype=np.int32)
    # Build offset lookup or iterate per row i for exact equality against j > i
    offset = 0
    for i in range(n_rows - 1):
        rem = n_rows - 1 - i
        eq_row = np.sum(np.abs(X[i + 1 :] - X[i]) <= eps_exact, axis=1, dtype=np.int32)
        pair_eq_count[offset : offset + rem] = eq_row
        offset += rem
    pair_eq_frac = pair_eq_count / max(p_total, 1)

    cand_mask = (pair_eq_frac >= exact_frac_thresh) | (pair_corr >= corr_thresh) | (pair_rms_l2 <= l2_per_feat_thresh)
    cand_idx = np.flatnonzero(cand_mask)

    flagged_pairs: list[dict[str, Any]] = []
    n_exact_100 = 0
    n_near_exact_95 = 0
    n_high_corr = 0
    n_same_target = 0
    n_diff_target = 0
    involved_rows: set[int] = set()

    for idx in cand_idx:
        i = int(tri_i[idx])
        j = int(tri_j[idx])
        eq_count = int(pair_eq_count[idx])
        eq_frac = float(pair_eq_frac[idx])
        r_val = float(pair_corr[idx])
        l2_val = float(pair_rms_l2[idx])

        is_flag = (eq_frac >= exact_frac_thresh) or (r_val >= corr_thresh) or (l2_val <= l2_per_feat_thresh)
        if not is_flag:
            continue

        if eq_count == p_total:
            n_exact_100 += 1
        if eq_frac >= exact_frac_thresh:
            n_near_exact_95 += 1
        if r_val >= corr_thresh:
            n_high_corr += 1

        ti = df[target_col].iloc[i] if target_col else None
        tj = df[target_col].iloc[j] if target_col else None
        if target_col is not None:
            if ti == tj:
                n_same_target += 1
            else:
                n_diff_target += 1

        involved_rows.add(i)
        involved_rows.add(j)
        flagged_pairs.append(
            {
                "cohort": cohort,
                "linkage_status": "LINKED" if cohort in LINKED_COHORTS else "UNLINKED_35",
                "row_i": i,
                "row_j": j,
                "id_i": df[id_col].iloc[i] if id_col else i,
                "id_j": df[id_col].iloc[j] if id_col else j,
                "target_i": ti,
                "target_j": tj,
                "same_target": (ti == tj) if target_col else None,
                "exact_equal_features": eq_count,
                "total_features": p_total,
                "exact_equal_frac": round(eq_frac, 6),
                "feature_pearson_r": round(r_val, 6),
                "rms_z_l2_dist": round(l2_val, 6),
            }
        )

    summary = {
        "cohort": cohort,
        "linkage_status": "LINKED" if cohort in LINKED_COHORTS else "UNLINKED_35",
        "n_rows": n_rows,
        "p_total": p_total,
        "p_nonconst": p_nonconst,
        "max_pair_corr": round(float(np.max(pair_corr)) if len(pair_corr) else 0.0, 6),
        "min_pair_rms_l2": round(float(np.min(pair_rms_l2)) if len(pair_rms_l2) else 0.0, 6),
        "n_flagged_pairs": len(flagged_pairs),
        "n_exact_100pct_pairs": n_exact_100,
        "n_exact_ge_95pct_pairs": n_near_exact_95,
        "n_corr_ge_thresh_pairs": n_high_corr,
        "n_involved_rows": len(involved_rows),
        "frac_involved_rows": round(len(involved_rows) / max(n_rows, 1), 4),
        "n_same_target_pairs": n_same_target,
        "n_diff_target_pairs": n_diff_target,
    }
    return summary, flagged_pairs


def find_cohort_csv(csv_dir: pathlib.Path, cohort: str) -> pathlib.Path | None:
    candidates = [
        csv_dir / f"{cohort}.csv",
        csv_dir / f"{cohort}_data.csv",
        csv_dir / f"{cohort}.csv.gz",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit 37 radMLBench cohorts for feature-space near-duplicate rows.")
    parser.add_argument("--csv-dir", type=pathlib.Path, required=True, help="Directory with cached radMLBench CSV/CSV.GZ files.")
    parser.add_argument("--manifest", type=pathlib.Path, default=None, help="Optional path to dataset_sampling_manifest.csv to load READY cohorts dynamically.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./near_duplicate_audit_out"), help="Output directory.")
    parser.add_argument("--exact-frac", type=float, default=0.95, help="Fraction of bit-identical features threshold (default: 0.95).")
    parser.add_argument("--corr-thresh", type=float, default=0.999, help="Pairwise feature Pearson correlation threshold (default: 0.999).")
    parser.add_argument("--rms-l2-thresh", type=float, default=0.05, help="Pairwise RMS standardized L2 distance threshold (default: 0.05).")
    args = parser.parse_args()

    if not args.csv_dir.is_dir():
        print(f"ERROR: --csv-dir not found: {args.csv_dir}", file=sys.stderr)
        return 1

    if args.manifest is not None:
        if not args.manifest.is_file():
            print(f"ERROR: --manifest not found: {args.manifest}", file=sys.stderr)
            return 1
        cohorts = load_cohorts_from_manifest(args.manifest)
    else:
        default_manifest = pathlib.Path(__file__).resolve().parent.parent / "docs" / "manifests" / "dataset_sampling_manifest.csv"
        cohorts = load_cohorts_from_manifest(default_manifest) if default_manifest.is_file() else RETAINED_37_COHORTS

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    missing: list[str] = []

    for cohort in cohorts:
        csv_path = find_cohort_csv(args.csv_dir, cohort)
        if csv_path is None:
            missing.append(cohort)
            continue
        summary, pairs = audit_cohort_csv(
            cohort=cohort,
            csv_path=csv_path,
            exact_frac_thresh=args.exact_frac,
            corr_thresh=args.corr_thresh,
            l2_per_feat_thresh=args.rms_l2_thresh,
        )
        summaries.append(summary)
        all_pairs.extend(pairs)
        status_tag = f"FLAGGED({summary['n_flagged_pairs']} pairs)" if summary["n_flagged_pairs"] > 0 else "CLEAN"
        print(f"[{summary['linkage_status']:11s}] {cohort:28s} n={summary['n_rows']:4d} p={summary['p_total']:5d} max_r={summary['max_pair_corr']:.5f} min_l2={summary['min_pair_rms_l2']:.5f} -> {status_tag}")

    summary_csv = args.out_dir / "near_duplicate_audit_summary.csv"
    pairs_csv = args.out_dir / "near_duplicate_flagged_pairs.csv"

    if summaries:
        with summary_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    if all_pairs:
        with pairs_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_pairs[0].keys()))
            writer.writeheader()
            writer.writerows(all_pairs)

    unlinked_flagged = [s for s in summaries if s["linkage_status"] == "UNLINKED_35" and s["n_flagged_pairs"] > 0]
    huang_row = next((s for s in summaries if s["cohort"] == "Huang2023"), None)
    print("\n=== AUDIT SUMMARY ===")
    print(f"Scanned cohorts: {len(summaries)} / {len(cohorts)} (missing: {len(missing)})")
    if missing:
        print("Missing cohorts:", ", ".join(missing))
    if huang_row is not None:
        print(f"Positive control Huang2023: {huang_row['n_exact_ge_95pct_pairs']} pairs >=95% bit-identical (expected >= 5)")
    print(f"Unlinked READY cohorts with flagged pairs: {len(unlinked_flagged)} / {sum(1 for s in summaries if s['linkage_status'] == 'UNLINKED_35')}")
    if unlinked_flagged:
        print("Flagged unlinked cohorts:", ", ".join(f"{s['cohort']}({s['n_flagged_pairs']})" for s in unlinked_flagged))
    print(f"Saved summary: {summary_csv}")
    if all_pairs:
        print(f"Saved pairs:   {pairs_csv}")
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
