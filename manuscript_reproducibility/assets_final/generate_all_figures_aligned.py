#!/usr/bin/env python3
"""
Aligned Reproducible Figure Suite — Protocol v6.0 Hybrid Manuscript
=====================================================================
Generates all 5 Main Figures (fig1..fig5) and 3 ESM Figures (figS1..figS3)
in 300 DPI PNG and vector PDF directly from the verified Slurm v60_full
statistics extracted from drive-download-20261217T030012Z-1-001.zip.
Every panel (A, B, C, D) matches the manuscript and ESM figure legends 1-to-1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
_DEFAULT_VDIR = OUT_DIR.parent.parent / "trabajo" / "verified_stats_from_zip"
VDIR = Path(os.environ.get("V60_VERIFIED_DIR", str(_DEFAULT_VDIR)))
OUT_DIR.mkdir(parents=True, exist_ok=True)

OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
    "lightgray": "#D9D9D9",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_data():
    fs = json.loads((VDIR / "figure_stats.json").read_text(encoding="utf-8"))
    cm = pd.read_csv(VDIR / "cohort_master_37.csv")
    df = pd.read_csv(VDIR / "tasks_5328.csv")
    return fs, cm, df


def save_fig(fig: plt.Figure, stem: str):
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path.name} ({png_path.stat().st_size:,} B) and {pdf_path.name} ({pdf_path.stat().st_size:,} B)")


def shorten_ds(name: str) -> str:
    rep = {
        "Colorectal-Liver-Metastases": "Colorectal-Liver-Met",
        "Head-Neck-Radiomics-HN1": "HN-Radiomics-HN1",
        "Meningioma-SEG-CLASS": "Meningioma-SEG",
        "Prostate-MRI-US-Biopsy": "Prostate-MRI-US",
        "NSCLC-Radiogenomics": "NSCLC-Radiogen.",
        "LGG-1p19qDeletion": "LGG-1p19qDel",
        "Veeraraghavan2020": "Veeraraghavan20",
    }
    return rep.get(name, name)


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, (n - rank) * pvals[idx])
        adj[idx] = min(1.0, rmax)
    return adj


def bh_fdr_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    rmin = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        rmin = min(rmin, pvals[idx] * n / (rank + 1))
        adj[idx] = min(1.0, rmin)
    return adj


# =============================================================================
# FIGURE 1 (3 panels A, B, C matching legend)
# =============================================================================
def make_fig1(fs, cm):
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.35], height_ratios=[1.05, 1.0], wspace=0.36, hspace=0.34, figure=fig)

    # --- Panel A (Top-Left): Tier-1 Forest Summary + 6-Contrast Hierarchy ---
    axA = fig.add_subplot(gs[0, 0])
    c3 = fs["c3_contrasts"]
    f4 = fs["f4_contrasts"]
    mech = fs["mech_c3"]
    het3 = fs["het_c3"]
    het4 = fs["het_f4"]

    rowsA = [
        ("Tier-1 H1: E2 − E1 (Core-3)", c3["E2_minus_E1"], OI["blue"], "o", het3["pi_95_df35"], "p_H3=1.000"),
        ("Tier-1 H1: E2 − E1 (Full-4)", f4["E2_minus_E1"], OI["vermilion"], "s", het4["pi_95_df35"], "p_H4=0.954"),
        ("Mech.: Oversamp − RUS (C3)", mech["OVERSAMPLING_minus_RUS"], OI["teal"], "D", None, "p_H3=0.324"),
        ("Mech.: SMOTE − ROS (C3)", mech["SMOTE_minus_ROS"], OI["purple"], "D", None, "p_H3=1.000"),
        ("Tier-2: E1 − R0_CW (Full-4)", f4["E1_minus_R0_CW"], OI["vermilion"], "s", None, "q6=0.015"),
        ("Tier-2: E1 − R0_CW (Core-3)", c3["E1_minus_R0_CW"], OI["blue"], "o", None, "q6=0.056"),
    ]
    ya = np.arange(len(rowsA))[::-1]
    axA.axvline(0.0, color=OI["black"], ls="--", lw=0.9, zorder=1)
    axA.axhline(1.5, color=OI["lightgray"], lw=0.8)

    for idx, (lab, d, col, mkr, pi, adj_s) in enumerate(rowsA):
        pos = ya[idx]
        m = d["mean"]
        lo, hi = d["ci_boot_95"]
        if pi is not None:
            axA.plot([pi[0], pi[1]], [pos, pos], color=OI["sky"], lw=4.2, alpha=0.55, solid_capstyle="round", zorder=2,
                     label="95% Prediction Interval" if idx == 0 else None)
        axA.errorbar(m, pos, xerr=[[m - lo], [hi - m]], fmt=mkr, color=col, markersize=5.8, elinewidth=1.6, capsize=3.2, zorder=4)
        pstr = f"p_t={d['p_t']:.4f}" if d["p_t"] < 0.01 else f"p_t={d['p_t']:.3f}"
        axA.text(0.0255, pos, f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({pstr}, {adj_s})", va="center", ha="left", fontsize=6.7, color=col)

    axA.set_yticks(ya)
    axA.set_yticklabels([r[0] for r in rowsA], fontsize=8.0)
    axA.set_xlim(-0.028, 0.098)
    axA.set_ylim(-0.6, len(rowsA) - 0.3)
    axA.set_xticks([-0.02, -0.01, 0.0, 0.01, 0.02])
    axA.set_xlabel(r"Paired $\Delta$AUPRC (error bars: 95% Boot CI; light band: 95% PI)")
    axA.set_title("A. Tier-1 Confirmatory H1 & Key Contrasts", loc="left", pad=8)
    axA.grid(axis="x", ls=":", alpha=0.45)

    # --- Panel B (Right column spanning both rows): 37-Cohort Caterpillar Plot ---
    axB = fig.add_subplot(gs[:, 1])
    dfc = cm.sort_values("delta_h1_c3", ascending=True).reset_index(drop=True)
    y = np.arange(len(dfc))
    pi_lo, pi_hi = het3["pi_95_df35"]
    gm = het3["grand_mean"]
    ci_lo, ci_hi = c3["E2_minus_E1"]["ci_boot_95"]

    axB.axvspan(pi_lo, pi_hi, color=OI["sky"], alpha=0.14, zorder=0)
    axB.axvspan(ci_lo, ci_hi, color=OI["blue"], alpha=0.22, zorder=1)
    axB.axvline(0.0, color=OI["black"], ls="--", lw=0.9, zorder=2)
    axB.axvline(gm, color=OI["blue"], ls="-", lw=1.2, zorder=2)

    for i, row in dfc.iterrows():
        ir = row["imbalance_ratio"]
        val = row["delta_h1_c3"]
        err = 1.96 * row["delta_h1_c3_rep_sd"] / np.sqrt(15.0)
        if ir >= 3.0:
            col, mkr, mfc, ms = OI["vermilion"], "D", "white", 5.0
        elif ir >= 1.85:
            col, mkr, mfc, ms = OI["orange"], "o", OI["orange"], 4.6
        elif ir >= 1.50:
            col, mkr, mfc, ms = OI["teal"], "s", OI["teal"], 4.4
        else:
            col, mkr, mfc, ms = OI["blue"], "o", OI["blue"], 4.4
        axB.errorbar(val, i, xerr=err, fmt=mkr, color=col, markerfacecolor=mfc,
                     markeredgecolor=col, markeredgewidth=1.1, markersize=ms, elinewidth=0.85, capsize=1.7, zorder=4)

    y_gm = -2.0
    axB.axhline(-1.0, color=OI["gray"], ls=":", lw=0.8)
    axB.plot([pi_lo, pi_hi], [y_gm, y_gm], color=OI["sky"], lw=2.8, solid_capstyle="round", zorder=3)
    axB.plot([ci_lo, ci_hi], [y_gm, y_gm], color=OI["blue"], lw=4.2, solid_capstyle="butt", zorder=4)
    axB.plot(gm, y_gm, marker="D", color=OI["black"], markersize=6.0, zorder=5)

    yticks = list(y) + [y_gm]
    ylabels = [f"{shorten_ds(r.dataset_id)} (IR={r.imbalance_ratio:.2f})" for _, r in dfc.iterrows()] + ["Grand Mean (Core-3, N=37)"]
    axB.set_yticks(yticks)
    axB.set_yticklabels(ylabels, fontsize=7.3)
    axB.get_yticklabels()[-1].set_fontweight("bold")
    axB.set_ylim(-3.2, len(dfc) + 0.4)
    axB.set_xlim(-0.036, 0.038)
    axB.set_xlabel(r"$\Delta$AUPRC (E2 $-$ E1, Core-3, 15$\times$5-fold CV)")
    axB.set_title("B. 37-Cohort Caterpillar Plot (Core-3 Heterogeneity)", loc="left", pad=8)
    axB.grid(axis="x", ls=":", alpha=0.45)

    axB.text(
        0.98, 0.04,
        f"Grand mean = {gm:+.5f}\n95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]\n"
        f"95% PI [{pi_lo:+.4f}, {pi_hi:+.4f}]\n"
        r"$I^2_{\mathrm{CV}}$" + f" = {het3['i2_cv_pct']:.1f}%, " + r"$\hat{\tau}$" + f" = {het3['tau']:.4f}",
        transform=axB.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )
    legB = [
        Line2D([0], [0], marker="o", color=OI["blue"], ls="None", ms=5, label="IR 1.15–1.49 (n=12)"),
        Line2D([0], [0], marker="s", color=OI["teal"], ls="None", ms=5, label="IR 1.50–1.84 (n=7)"),
        Line2D([0], [0], marker="o", color=OI["orange"], ls="None", ms=5, label="IR 1.85–2.99 (n=13)"),
        Line2D([0], [0], marker="D", color=OI["vermilion"], mfc="white", mew=1.2, ls="None", ms=5, label="IR ≥ 3.00 post-hoc (n=5)"),
    ]
    axB.legend(handles=legB, loc="upper left", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.3)

    # --- Panel C (Bottom-Left): E1-R0_CW & Sampler Train-Test AUPRC Gaps ---
    axC = fig.add_subplot(gs[1, 0])
    tt = fs["train_test_gaps"]
    tts = fs["train_test_gaps_samp"]
    cats = ["R0_NONE", "R0_CW", "E1 (Full-4)", "E2 (Full-4)", "E1 SMOTE", "E2 SMOTE", "E1 RUS", "E2 RUS"]
    train_v = [tt["R0_NONE"]["train"], tt["R0_CW"]["train"], tt["E1"]["train"], tt["E2"]["train"],
               tts["SMOTE"]["E1"]["train"], tts["SMOTE"]["E2"]["train"], tts["RUS"]["E1"]["train"], tts["RUS"]["E2"]["train"]]
    test_v = [tt["R0_NONE"]["test"], tt["R0_CW"]["test"], tt["E1"]["test"], tt["E2"]["test"],
              tts["SMOTE"]["E1"]["test"], tts["SMOTE"]["E2"]["test"], tts["RUS"]["E1"]["test"], tts["RUS"]["E2"]["test"]]
    gaps = [tr - te for tr, te in zip(train_v, test_v)]
    xc = np.arange(len(cats))
    bw = 0.36
    axC.bar(xc - bw / 2, train_v, width=bw, color=OI["sky"], edgecolor=OI["black"], lw=0.6, label="Outer Train AUPRC")
    axC.bar(xc + bw / 2, test_v, width=bw, color=OI["blue"], edgecolor=OI["black"], lw=0.6, label="Outer Test AUPRC")
    for i, (tr, gp) in enumerate(zip(train_v, gaps)):
        axC.text(xc[i], tr + 0.015, f"Δ={gp:.3f}", ha="center", va="bottom", fontsize=6.7, color=OI["vermilion"] if "RUS" in cats[i] else OI["black"])

    axC.set_xticks(xc)
    axC.set_xticklabels(cats, rotation=24, ha="right", fontsize=7.6)
    axC.set_ylim(0.0, 1.14)
    axC.set_ylabel("Mean AUPRC (N = 37 Cohorts)")
    axC.set_title("C. Route Hierarchy & Train–Test Gaps (RUS Degradation)", loc="left", pad=8)
    axC.grid(axis="y", ls=":", alpha=0.45)
    axC.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.0)
    axC.text(
        0.98, 0.97,
        f"Full-4 E1 − R0_CW: {f4['E1_minus_R0_CW']['mean']:+.5f} (31/37 worse, q6={f4['E1_minus_R0_CW']['q_bh6_t']:.3f})\n"
        f"Core-3 E1 − R0_CW: {c3['E1_minus_R0_CW']['mean']:+.5f} (28/37 worse, q6={c3['E1_minus_R0_CW']['q_bh6_t']:.3f})",
        transform=axC.transAxes, ha="right", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )

    save_fig(fig, "fig1_primary_hierarchy_heterogeneity")


# =============================================================================
# FIGURE 2 (2 panels A, B matching legend)
# =============================================================================
def make_fig2(fs, cm):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5))
    plt.subplots_adjust(wspace=0.28)

    ax = axes[0]
    xA = cm["auprc_E1_f4"] - cm["auprc_R0_CW"]
    yA = cm["rocauc_E1_f4"] - cm["rocauc_R0_CW"]
    mcA = fs["metric_concordance"]["E1_minus_R0_CW_f4"]

    ax.axhline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    ax.axvline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    ax.fill_between([-0.006, 0], -0.006, 0, color=OI["vermilion"], alpha=0.06, zorder=0)
    ax.fill_between([0, 0.005], 0, 0.005, color=OI["teal"], alpha=0.06, zorder=0)

    scA = ax.scatter(xA, yA, c=cm["imbalance_ratio"], cmap="viridis", vmin=1.15, vmax=6.0,
                     s=46, edgecolor=OI["black"], lw=0.55, zorder=4)
    ax.plot([-0.0055, 0.0045], [-0.0055, 0.0045], color=OI["gray"], ls=":", lw=0.9, zorder=2)

    lab_A = {
        "Veeraraghavan2020": (0.0020, 0.00445, "left"),
        "Hosny2018C": (0.00425, 0.00335, "right"),
        "HCC-TACE-Seg": (0.0029, 0.00015, "center"),
        "PI-CAI": (0.00045, -0.00055, "left"),
        "UCSF-PDGM": (-0.0024, 0.00045, "center"),
        "WORC-Desmoid": (-0.00555, -0.00045, "left"),
        "NSCLC-Radiogenomics": (-0.00555, -0.00145, "left"),
        "Wang2024": (-0.00165, -0.00335, "right"),
        "Arita2018": (-0.00555, -0.00345, "left"),
        "Zhang2024B": (-0.0035, -0.00425, "left"),
        "Dai2023": (-0.0041, -0.00545, "left"),
    }
    for ds_id, (tx, ty, ha) in lab_A.items():
        sub = cm[cm["dataset_id"] == ds_id]
        if len(sub):
            idx = sub.index[0]
            ax.annotate(shorten_ds(ds_id), xy=(xA.loc[idx], yA.loc[idx]), xytext=(tx, ty),
                        ha=ha, va="center", fontsize=7.0, color=OI["black"],
                        arrowprops=dict(arrowstyle="-", color=OI["gray"], lw=0.55, shrinkA=1, shrinkB=3))

    ax.set_xlim(-0.0058, 0.0048)
    ax.set_ylim(-0.0060, 0.0050)
    ax.set_xlabel(r"$\Delta$AUPRC (E1 $-$ R0_CW, Full-4)")
    ax.set_ylabel(r"$\Delta$ROC-AUC (E1 $-$ R0_CW, Full-4)")
    ax.set_title("A. E1 vs. R0_CW: 37/37 Sign Concordance", loc="left", pad=8)
    ax.grid(ls=":", alpha=0.4)
    ax.text(0.03, 0.96,
            f"Sign agreement: {mcA['sign_agree']}/37 (100%)\nBoth negative (Q3): 31/37\n"
            f"Spearman ρ = +{mcA['spearman_rho']:.3f}\nPearson r = +{mcA['pearson_r']:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95))

    ax = axes[1]
    xB = cm["auprc_E1_f4"] - cm["auprc_R0_NONE"]
    yB = cm["rocauc_E1_f4"] - cm["rocauc_R0_NONE"]
    mcB = fs["metric_concordance"]["E1_minus_R0_NONE_f4"]
    flips = set(mcB["flip_cohorts"])
    is_flip = cm["dataset_id"].isin(flips)

    ax.axhline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    ax.axvline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    ax.fill_between([-0.038, 0], 0, 0.044, color=OI["vermilion"], alpha=0.08, zorder=0)
    ax.fill_between([0, 0.034], -0.036, 0, color=OI["purple"], alpha=0.08, zorder=0)

    ax.scatter(xB[~is_flip], yB[~is_flip], c=cm.loc[~is_flip, "imbalance_ratio"], cmap="viridis",
               vmin=1.15, vmax=6.0, s=44, edgecolor=OI["black"], lw=0.5, zorder=4)
    ax.scatter(xB[is_flip], yB[is_flip], c=cm.loc[is_flip, "imbalance_ratio"], cmap="viridis",
               vmin=1.15, vmax=6.0, marker="D", s=64, edgecolor=OI["vermilion"], lw=1.6, zorder=5)
    ax.plot([-0.034, 0.030], [-0.034, 0.030], color=OI["gray"], ls=":", lw=0.9, zorder=2)

    lab_B = {
        "UCSF-PDGM": (-0.014, 0.0155, "right", OI["vermilion"], True),
        "WORC-Desmoid": (-0.014, 0.0085, "right", OI["vermilion"], True),
        "Head-Neck-PET-CT": (-0.015, 0.0032, "right", OI["vermilion"], True),
        "LNDb": (-0.016, -0.0028, "right", OI["vermilion"], True),
        "UPENN-GBM": (0.013, 0.0065, "left", OI["vermilion"], True),
        "Hosny2018A": (0.013, 0.0012, "left", OI["vermilion"], True),
        "Hosny2018C": (0.013, -0.0042, "left", OI["vermilion"], True),
        "Petrillo2023": (0.009, -0.0098, "left", OI["vermilion"], True),
        "Prostate-MRI-US-Biopsy": (0.0185, 0.0385, "right", OI["black"], False),
        "Colorectal-Liver-Metastases": (0.0155, 0.0225, "center", OI["black"], False),
    }
    for ds_id, (tx, ty, ha, col, is_b) in lab_B.items():
        sub = cm[cm["dataset_id"] == ds_id]
        if len(sub):
            idx = sub.index[0]
            ax.annotate(shorten_ds(ds_id), xy=(xB.loc[idx], yB.loc[idx]), xytext=(tx, ty),
                        ha=ha, va="center", fontsize=6.9, color=col, fontweight="bold" if is_b else "normal",
                        arrowprops=dict(arrowstyle="-", color=col if is_b else OI["gray"], lw=0.6, alpha=0.8, shrinkA=1, shrinkB=3))

    ax.set_xlim(-0.036, 0.031)
    ax.set_ylim(-0.034, 0.043)
    ax.set_xlabel(r"$\Delta$AUPRC (E1 $-$ R0_NONE, Full-4)")
    ax.set_ylabel(r"$\Delta$ROC-AUC (E1 $-$ R0_NONE, Full-4)")
    ax.set_title("B. E1 vs. R0_NONE: 8/37 Sign Discordance", loc="left", pad=8)
    ax.grid(ls=":", alpha=0.4)
    n_q2 = int(((xB[is_flip] < 0) & (yB[is_flip] > 0)).sum())
    n_q4 = int(((xB[is_flip] > 0) & (yB[is_flip] < 0)).sum())
    ax.text(0.03, 0.96,
            f"Sign flips: {mcB['sign_flip']}/37 (21.6%)\n"
            f"  Q2 (ROC>0, AUPRC<0): {n_q2}/{mcB['sign_flip']}\n"
            f"  Q4 (AUPRC>0, ROC<0): {n_q4}/{mcB['sign_flip']}\n"
            f"Mean ΔAUPRC = −0.00070 (p=0.630)\n"
            f"Mean ΔROC-AUC = +0.00136 (p=0.435)\n"
            f"Spearman ρ = +{mcB['spearman_rho']:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95))
    ax.text(0.0295, -0.0175,
            f"Q4 ({n_q4}/{mcB['sign_flip']}): AUPRC > 0, ROC < 0\n(Hosny2018C, Petrillo2023)",
            ha="right", va="center", fontsize=6.8, color=OI["purple"], fontweight="bold")
    legB_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OI["teal"], markeredgecolor=OI["black"], markeredgewidth=0.6, ms=6.2, label="Sign-concordant (29/37)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=OI["teal"], markeredgecolor=OI["vermilion"], markeredgewidth=1.5, ms=6.6, label="Sign-discordant (8/37)"),
    ]
    ax.legend(handles=legB_handles, loc="lower right", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.5)

    cbar = fig.colorbar(scA, ax=axes, orientation="vertical", fraction=0.022, pad=0.025)
    cbar.set_label("Cohort Imbalance Ratio (IR, capped at 6.0)", fontsize=8.3)
    save_fig(fig, "fig2_auprc_vs_rocauc_concordance")


# =============================================================================
# FIGURE 3 (3 panels A, B, C matching legend)
# =============================================================================
def make_fig3(fs, cm):
    fig = plt.figure(figsize=(15.4, 5.4))
    gs = GridSpec(1, 3, width_ratios=[1.12, 0.95, 1.15], wspace=0.32, figure=fig)

    st = fs["stability"]

    # --- Panel A: Aggregate & Sampler-stratified dPhi ---
    axA = fig.add_subplot(gs[0, 0])
    rowsA = [
        ("Core-3 All (0/37)", st["c3"], OI["blue"], "D"),
        ("Full-4 All (1/36)", st["f4"], OI["black"], "D"),
        ("RUS (0/37)", st["by_sampler"]["RUS"], OI["vermilion"], "o"),
        ("ROS (1/36)", st["by_sampler"]["ROS"], OI["orange"], "o"),
        ("SMOTE (6/31)", st["by_sampler"]["SMOTE"], OI["teal"], "o"),
        ("ADASYN (12/25, NS)", st["by_sampler"]["ADASYN"], OI["gray"], "o"),
    ]
    ypA = [5.8, 4.8, 3.2, 2.2, 1.2, 0.2]
    axA.axvline(0.0, color=OI["black"], ls="--", lw=0.9, zorder=1)
    axA.axhline(4.0, color=OI["lightgray"], lw=0.8)
    for yp, (lab, d, col, mkr) in zip(ypA, rowsA):
        m = d["mean"]
        lo, hi = d["ci_boot_95"]
        axA.plot([0, m], [yp, yp], color=col, alpha=0.28, lw=2.2, zorder=2)
        axA.errorbar(m, yp, xerr=[[m - lo], [hi - m]], fmt=mkr, color=col, ms=5.8, elinewidth=1.5, capsize=3.0, zorder=4)
        pstr = f"p_t={d['p_t']:.1e}" if d["p_t"] < 0.001 else f"p_t={d['p_t']:.3f}"
        axA.text(0.012, yp, f"{m:+.4f} ({pstr})", va="center", ha="left", fontsize=7.2, color=col if col != OI["orange"] else "#9E6B00")
    axA.set_yticks(ypA)
    axA.set_yticklabels([r[0] for r in rowsA], fontsize=8.0)
    axA.set_xlim(-0.175, 0.105)
    axA.set_ylim(-0.5, 6.5)
    axA.set_xlabel(r"$\Delta\hat{\Phi}$ (E2 $-$ E1, 95% Boot CI)")
    axA.set_title("A. Stability Collapse by Sampler", loc="left", pad=8)
    axA.grid(axis="x", ls=":", alpha=0.45)

    # --- Panel B: Selector-stratified Baseline vs E2 + Cross-Route Jaccard ---
    axB = fig.add_subplot(gs[0, 1])
    sels = ["ANOVA", "ELASTICNET", "MI"]
    sel_data = st["by_selector_c3"]
    phi_e1 = [sel_data[s]["phi_E1"] for s in sels]
    phi_e2 = [sel_data[s]["phi_E2"] for s in sels]
    dphis = [sel_data[s]["delta"]["mean"] for s in sels]
    xb = np.arange(len(sels))
    bw = 0.34
    axB.bar(xb - bw / 2, phi_e1, width=bw, color=OI["blue"], edgecolor=OI["black"], lw=0.6, label=r"E1 ($\hat{\Phi}_{E1}$)")
    axB.bar(xb + bw / 2, phi_e2, width=bw, color=OI["vermilion"], edgecolor=OI["black"], lw=0.6, label=r"E2 ($\hat{\Phi}_{E2}$, Core-3)")
    for i, (e1v, e2v, dv) in enumerate(zip(phi_e1, phi_e2, dphis)):
        axB.text(xb[i] - bw / 2, e1v + 0.008, f"{e1v:.3f}", ha="center", va="bottom", fontsize=7.2, color=OI["blue"])
        axB.text(xb[i] + bw / 2, e2v + 0.008, f"{e2v:.3f}", ha="center", va="bottom", fontsize=7.2, color=OI["vermilion"])
        axB.text(xb[i], max(e1v, e2v) + 0.042, f"Δ={dv:+.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["black"])

    axB.set_xticks(xb)
    axB.set_xticklabels(sels, fontsize=8.4)
    axB.set_ylim(0.0, 0.56)
    axB.set_ylabel(r"Nogueira Stability $\hat{\Phi}$ (Core-3)")
    axB.set_title("B. Selector Stability (Core-3) & Jaccard", loc="left", pad=8, fontsize=9.6)
    axB.grid(axis="y", ls=":", alpha=0.45)
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.5)
    axB.text(
        0.04, 0.96,
        f"Cross-route Jaccard:\nCore-3 = {st['cross_jacc_c3']:.4f}\nFull-4 = {st['cross_jacc_f4']:.4f}",
        transform=axB.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )

    # --- Panel C: Cohort-level Double-Loss Scatter (dPhi vs dAUPRC) ---
    axC = fig.add_subplot(gs[0, 2])
    x = cm["dphi_c3"].to_numpy()
    y = cm["delta_h1_c3"].to_numpy()
    axC.axhline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    axC.axvline(0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    axC.fill_between([-0.20, 0], -0.035, 0, color=OI["vermilion"], alpha=0.06, zorder=0)

    slope, intercept, _, _, _ = stats.linregress(x, y)
    x_grid = np.linspace(x.min() - 0.008, 0.005, 100)
    y_hat = intercept + slope * x_grid
    n = len(x)
    s_err = np.sqrt(np.sum((y - (intercept + slope * x)) ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, n - 2)
    ci_band = t_crit * s_err * np.sqrt(1.0 / n + (x_grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    axC.fill_between(x_grid, y_hat - ci_band, y_hat + ci_band, color=OI["blue"], alpha=0.14, zorder=2)
    axC.plot(x_grid, y_hat, color=OI["blue"], lw=1.6, zorder=3)

    scC = axC.scatter(x, y, c=cm["imbalance_ratio"], cmap="viridis", vmin=1.15, vmax=6.0,
                      s=48, edgecolor=OI["black"], lw=0.55, zorder=4)
    cbar = fig.colorbar(scC, ax=axC, fraction=0.042, pad=0.03)
    cbar.set_label("IR (capped at 6.0)", fontsize=7.8)

    lab_3C = {
        "Lu2019": (-0.032, 0.0322, "right"),
        "UCSF-PDGM": (-0.062, 0.0195, "right"),
        "Colorectal-Liver-Metastases": (-0.032, 0.0155, "right"),
        "C4KC-KiTS": (-0.118, 0.0145, "right"),
        "QIN-HEADNECK": (-0.125, -0.0225, "left"),
        "Granata2024": (-0.148, -0.0245, "left"),
        "Dai2023": (-0.130, -0.0290, "left"),
    }
    for ds_id, (tx, ty, ha) in lab_3C.items():
        sub = cm[cm["dataset_id"] == ds_id]
        if len(sub):
            r = sub.iloc[0]
            axC.annotate(shorten_ds(ds_id), xy=(r["dphi_c3"], r["delta_h1_c3"]), xytext=(tx, ty),
                         ha=ha, va="center", fontsize=7.0, color=OI["black"],
                         arrowprops=dict(arrowstyle="-", color=OI["gray"], lw=0.55, shrinkA=1, shrinkB=3))

    axC.text(
        0.04, 0.96,
        f"Points & OLS fit: Core-3 (N = 37)\n"
        f"Core-3: ρ = +{st['rho_c3']:.3f} (p = {st['p_rho_c3']:.2e})\n"
        f"Full-4 (ref.): ρ = +{st['rho_f4']:.3f} (p = {st['p_rho_f4']:.2e})\n"
        f"Double loss (Q3): 20/37 cohorts",
        transform=axC.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )
    axC.set_xlim(-0.195, 0.015)
    axC.set_xticks([-0.15, -0.10, -0.05, 0.00])
    axC.set_ylim(-0.033, 0.036)
    axC.set_xlabel(r"$\Delta\hat{\Phi}$ (E2 $-$ E1, Core-3)")
    axC.set_ylabel(r"$\Delta$AUPRC (E2 $-$ E1, Core-3)")
    axC.set_title("C. Stability–AUPRC Coupling (Core-3, N = 37)", loc="left", pad=8, fontsize=9.6)
    axC.grid(ls=":", alpha=0.45)

    save_fig(fig, "fig3_feature_stability_collapse")


# =============================================================================
# FIGURE 4 (2 panels A, B matching legend)
# =============================================================================
def make_fig4(fs):
    fig = plt.figure(figsize=(12.8, 5.8))
    gs = GridSpec(1, 2, width_ratios=[1.12, 1.05], wspace=0.30, figure=fig)

    gsA = gs[0, 0].subgridspec(2, 1, hspace=0.36)
    axA1 = fig.add_subplot(gsA[0, 0])
    axA2 = fig.add_subplot(gsA[1, 0])

    cal = fs["calibration"]["means"]
    rec = fs["calibration"]["brier_recovery_pct"]
    routes = ["R0_NONE", "R0_CW", "E1", "E2"]
    x = np.arange(len(routes))
    w = 0.34

    b_raw = [cal["raw_brier"][r] for r in routes]
    b_ps = [cal["ps_brier"][r] for r in routes]
    axA1.axhline(b_raw[0], color=OI["gray"], ls="--", lw=0.85, zorder=1)
    axA1.scatter([x[0]], [b_raw[0]], color=OI["black"], marker="o", s=58, zorder=5)
    axA1.text(x[0], b_raw[0] + 0.0032, f"{b_raw[0]:.4f}\n(ref.)", ha="center", va="bottom", fontsize=7.0, color=OI["black"])

    for i in range(1, len(routes)):
        r = routes[i]
        axA1.annotate("", xy=(x[i], b_ps[i]), xytext=(x[i], b_raw[i]),
                      arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=1.4, shrinkA=4.5, shrinkB=4.5), zorder=3)
        axA1.scatter([x[i]], [b_raw[i]], color=OI["vermilion"], marker="o", s=62, edgecolor=OI["black"], lw=0.6,
                     label="Raw probabilities" if i == 1 else None, zorder=5)
        axA1.scatter([x[i]], [b_ps[i]], color=OI["blue"], marker="D", s=58, edgecolor=OI["black"], lw=0.6,
                     label="Prior-shift recalibrated" if i == 1 else None, zorder=5)
        axA1.text(x[i], b_raw[i] + 0.0022, f"{b_raw[i]:.4f}", ha="center", va="bottom", fontsize=7.1, color=OI["vermilion"], fontweight="bold")
        y_lab_ps = min(b_ps[i] - 0.0024, b_raw[0] - 0.0018)
        axA1.text(x[i], y_lab_ps, f"{b_ps[i]:.4f}\n({rec[r]:.1f}% rec.)", ha="center", va="top", fontsize=6.9, color=OI["blue"], fontweight="bold")

    axA1.set_xticks(x)
    axA1.set_xticklabels(routes, fontsize=8.4)
    axA1.set_xlim(-0.55, 3.55)
    axA1.set_ylim(0.194, 0.245)
    axA1.set_yticks([0.200, 0.210, 0.220, 0.230, 0.240])
    axA1.set_ylabel("Mean Brier Score\n(dot-plot; lower is better)")
    axA1.set_title("A. Raw → Prior-Shift Brier & |CITL| (LR+RF, Full-4)", loc="left", pad=6)
    axA1.grid(axis="y", ls=":", alpha=0.45)
    axA1.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.4)

    c_raw = [cal["raw_citl"][r] for r in routes]
    c_ps = [cal["ps_citl"][r] for r in routes]
    axA2.bar(x - w / 2, c_raw, width=w, color=OI["orange"], alpha=0.85, edgecolor=OI["black"], lw=0.6, label="Raw |CITL|")
    axA2.bar(x + w / 2, c_ps, width=w, color=OI["teal"], alpha=0.88, edgecolor=OI["black"], lw=0.6, label="Prior-shift |CITL|")
    for i in range(len(routes)):
        axA2.text(x[i] - w / 2, c_raw[i] + 0.018, f"{c_raw[i]:.3f}", ha="center", va="bottom", fontsize=7.0, color="#9E6B00")
        axA2.text(x[i] + w / 2, c_ps[i] + 0.018, f"{c_ps[i]:.3f}", ha="center", va="bottom", fontsize=7.0, color=OI["teal"])

    axA2.set_xticks(x)
    axA2.set_xticklabels(routes, fontsize=8.4)
    axA2.set_ylim(0.0, 1.15)
    axA2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axA2.set_ylabel("|CITL| (logit units)")
    axA2.grid(axis="y", ls=":", alpha=0.45)
    axA2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.3)
    axA2.text(
        0.99, 0.84,
        "Residual R0_CW |CITL| = +0.065 (RF +0.120 vs LR +0.009)\n"
        "E1 + SMOTE ΔBSS = −0.0101 (p_Holm4 = 2.93e−7, 36/37 worse)",
        transform=axA2.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )

    axB = fig.add_subplot(gs[0, 1])
    ss = fs["calibration"]["stratos_summary"]
    subsets = [
        ("N37_all", "All Cohorts\n(N = 37)"),
        ("N32_nmin_ge_20", r"$n_{\min} \geq 20$" + "\n(n = 32)"),
        ("N30_zero_fallback", "Strict Zero-\nFallback (n = 30)"),
        ("N5_100pct_fallback", "100% Ridge\nFallback (n = 5)"),
    ]
    xb = np.arange(len(subsets))
    bw = 0.24
    comb = [ss[k]["combined_mean"] for k, _ in subsets]
    lr_m = [ss[k]["LR_mean"] for k, _ in subsets]
    rf_m = [ss[k]["RF_mean"] for k, _ in subsets]

    axB.axhline(1.0, color=OI["black"], ls="--", lw=1.0, label="Ideal calibration slope (1.0)")
    axB.axhspan(0.8, 1.2, color=OI["teal"], alpha=0.08, label="Acceptable slope zone (0.8–1.2)")

    b1 = axB.bar(xb - bw, lr_m, width=bw, color=OI["blue"], alpha=0.9, edgecolor=OI["black"], lw=0.6, label="LR (mean across 4 routes)")
    b2 = axB.bar(xb, comb, width=bw, color=OI["sky"], alpha=0.9, edgecolor=OI["black"], lw=0.6, label="LR + RF Combined")
    b3 = axB.bar(xb + bw, rf_m, width=bw, color=OI["purple"], alpha=0.9, edgecolor=OI["black"], lw=0.6, label="RF (mean across 4 routes)")

    for b_idx, bars in enumerate([b1, b2, b3]):
        for g_idx, bar in enumerate(bars):
            h = bar.get_height()
            dy = 0.042 if (g_idx == 3 and b_idx == 1) else 0.014
            axB.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8)

    e2_vals = [ss[k]["by_route"]["E2"] for k, _ in subsets]
    axB.scatter(xb, e2_vals, marker="v", color=OI["vermilion"], s=38, zorder=5, label="E2 route slope (LR+RF)")

    axB.set_xticks(xb)
    axB.set_xticklabels([lab for _, lab in subsets], fontsize=8.0)
    axB.set_ylim(0.0, 1.24)
    axB.set_ylabel("STRATOS Slope (MLE; L2 fallback if triggered)")
    axB.set_title("B. Structural Overfitting in STRATOS Slopes", loc="left", pad=8)
    axB.grid(axis="y", ls=":", alpha=0.45)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=7.5)

    save_fig(fig, "fig4_calibration_recovery_stratos")


# =============================================================================
# FIGURE 5 (4 panels A, B, C, D in 2x2 grid matching legend)
# =============================================================================
def make_fig5(fs, cm, df):
    fig = plt.figure(figsize=(13.8, 10.4))
    gs = GridSpec(2, 2, wspace=0.28, hspace=0.34, figure=fig)

    # --- Panel A: Volume Baseline Safeguard (n=30) ---
    axA = fig.add_subplot(gs[0, 0])
    vdf = cm.dropna(subset=["vol_auprc"]).copy()
    axA.plot([0.10, 0.95], [0.10, 0.95], color=OI["black"], ls="--", lw=0.9, zorder=1, label="Parity (Radiomics = Volume)")
    axA.fill_between([0.10, 0.95], [0.10, 0.95], 0.05, color=OI["vermilion"], alpha=0.07, zorder=0)

    axA.scatter(vdf.loc[~vdf["vol_beats_all4"], "vol_auprc"], vdf.loc[~vdf["vol_beats_all4"], "auprc_R0_CW"],
                color=OI["blue"], s=46, edgecolor=OI["black"], lw=0.55, zorder=4, label="Radiomics > Volume (21/30)")
    axA.scatter(vdf.loc[vdf["vol_beats_all4"], "vol_auprc"], vdf.loc[vdf["vol_beats_all4"], "auprc_R0_CW"],
                color=OI["vermilion"], marker="D", s=54, edgecolor=OI["black"], lw=0.75, zorder=5, label="Volume > all 4 routes (9/30)")

    lab_5A = {
        "HCC-TACE-Seg": (0.33, 0.22, "left", OI["vermilion"]),
        "ISPY1": (0.66, 0.48, "left", OI["vermilion"]),
        "Hosny2018A": (0.68, 0.56, "left", OI["vermilion"]),
        "Meningioma-SEG-CLASS": (0.74, 0.63, "left", OI["vermilion"]),
        "UCSF-PDGM": (0.36, 0.62, "left", OI["black"]),
        "PI-CAI": (0.42, 0.68, "right", OI["black"]),
        "Prostate-MRI-US-Biopsy": (0.45, 0.36, "left", OI["black"]),
    }
    for ds_id, (tx, ty, ha, col) in lab_5A.items():
        sub = vdf[vdf["dataset_id"] == ds_id]
        if len(sub):
            r = sub.iloc[0]
            axA.annotate(shorten_ds(ds_id), xy=(r["vol_auprc"], r["auprc_R0_CW"]), xytext=(tx, ty),
                         ha=ha, va="center", fontsize=7.0, color=col,
                         arrowprops=dict(arrowstyle="-", color=OI["gray"], lw=0.55, shrinkA=1, shrinkB=3))

    axA.set_xlim(0.12, 0.93)
    axA.set_ylim(0.12, 0.93)
    axA.set_xlabel("Shape-Volume Baseline AUPRC (n = 30 cohorts)")
    axA.set_ylabel("Radiomics R0_CW AUPRC")
    axA.set_title("A. Univariate Volume Safeguard (n = 30)", loc="left", pad=8)
    axA.grid(ls=":", alpha=0.45)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.5)

    # --- Panel B: Collinearity (|r| >= 0.90) vs p/n & E2+RUS Rank Deficiency ---
    axB = fig.add_subplot(gs[0, 1])
    rd = cm["rank_def_k16"].astype(bool)
    axB.scatter(cm.loc[~rd, "p_over_n"], cm.loc[~rd, "col90"] * 100.0, color=OI["blue"],
                s=46, edgecolor=OI["black"], lw=0.55, zorder=4, label="Full rank (34/37)")
    axB.scatter(cm.loc[rd, "p_over_n"], cm.loc[rd, "col90"] * 100.0, color=OI["vermilion"], marker="^",
                s=76, edgecolor=OI["black"], lw=0.8, zorder=5, label="E2+RUS rank-deficient k=16 (3/37)")
    axB.axvline(1.0, color=OI["gray"], ls="--", lw=0.85, label="p = n boundary")
    axB.axhline(fs["diagnostics"]["median_col90_pct"], color=OI["teal"], ls=":", lw=1.1,
                label=f"Median |r|≥0.90 = {fs['diagnostics']['median_col90_pct']:.1f}%")

    lab_5B = {
        "Colorectal-Liver-Metastases": (9.0, 62.0, "left"),
        "HCC-TACE-Seg": (1.8, 66.0, "left"),
        "Granata2024": (15.0, 72.0, "center"),
        "Deng2023": (1.4, 24.0, "left"),
        "UPENN-GBM": (45.0, 65.0, "right"),
    }
    for ds_id, (tx, ty, ha) in lab_5B.items():
        sub = cm[cm["dataset_id"] == ds_id]
        if len(sub):
            r = sub.iloc[0]
            col = OI["vermilion"] if r["rank_def_k16"] else OI["black"]
            axB.annotate(shorten_ds(ds_id), xy=(r["p_over_n"], r["col90"] * 100.0), xytext=(tx, ty),
                         ha=ha, va="center", fontsize=7.0, color=col, fontweight="bold" if r["rank_def_k16"] else "normal",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.55, shrinkA=1, shrinkB=3))

    dg = fs["diagnostics"]
    axB.text(
        0.03, 0.36,
        f"Inner EPV < 5: {dg['pct_epv_lt_5']:.1f}% ({dg['n_epv_lt_5']}/148)\n"
        f"Below Riley min N: {dg['pct_below_riley']:.1f}% ({dg['n_below_riley']}/148)",
        transform=axB.transAxes, ha="left", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )
    axB.set_xscale("log")
    axB.set_xlim(0.4, 90.0)
    axB.set_ylim(15.0, 100.0)
    axB.set_xlabel("Dimensionality Ratio p / n (log scale)")
    axB.set_ylabel("Collinear Features |r| ≥ 0.90 (%)")
    axB.set_title("B. Collinearity, p/n & E2+RUS Rank Deficiency", loc="left", pad=8)
    axB.grid(ls=":", alpha=0.45)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.2)

    # --- Panel C: Slurm Outer Resampling E2/E1 Scaling with p ---
    axC = fig.add_subplot(gs[1, 0])
    p_vals = cm["n_features"].to_numpy()
    ratios = (cm["outer_resamp_E2_f4"] / cm["outer_resamp_E1_f4"]).to_numpy()
    axC.axhline(1.0, color=OI["black"], ls="--", lw=0.8)
    scC = axC.scatter(p_vals, ratios, c=cm["n_samples"], cmap="plasma", vmin=50, vmax=600,
                      s=48, edgecolor=OI["black"], lw=0.5, zorder=4)
    cbar = fig.colorbar(scC, ax=axC, fraction=0.042, pad=0.03)
    cbar.set_label("Sample size n (capped at 600)", fontsize=7.8)

    hi_pos = {
        "UCSF-PDGM": (5800, 19.2, "center"),
        "PI-CAI": (2800, 14.3, "center"),
        "UPENN-GBM": (9200, 11.8, "right"),
        "Hunter2023": (2400, 7.6, "left"),
        "Zhang2024A": (4400, 3.8, "left"),
    }
    for ds_id, (tx, ty, ha) in hi_pos.items():
        sub = cm[cm["dataset_id"] == ds_id]
        if len(sub):
            r = sub.iloc[0]
            rr = r["outer_resamp_E2_f4"] / r["outer_resamp_E1_f4"]
            axC.annotate(f"{ds_id} ({rr:.2f}×)", xy=(r["n_features"], rr), xytext=(tx, ty),
                         ha=ha, va="center", fontsize=7.0, color=OI["black"],
                         arrowprops=dict(arrowstyle="-", color=OI["gray"], lw=0.5, shrinkA=1, shrinkB=3))

    rt = fs["runtime"]
    sp_p = rt["spearman_p_vs_resamp_f4"]
    axC.text(
        0.03, 0.94,
        f"Spearman ρ = +{sp_p['rho']:.3f} (p = {sp_p['p']:.1e})\n"
        f"Full-4 mean E2/E1: {rt['outer_resamp_f4_E2_ms']:.2f} vs {rt['outer_resamp_f4_E1_ms']:.2f} ms (2.89×)\n"
        f"Total Slurm wall: {rt['wall_hours_total']:,.2f} h (CPU {rt['fit_cpu_hours_total']:,.2f} h)",
        transform=axC.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )
    axC.set_xscale("log")
    axC.set_xlim(80, 16000)
    axC.set_ylim(0.5, 20.8)
    axC.set_xlabel("Feature Dimension p (log scale)")
    axC.set_ylabel("Outer Resampling Latency Ratio (E2 / E1)")
    axC.set_title("C. High-Dimensional Resampling Latency Scaling", loc="left", pad=8)
    axC.grid(ls=":", alpha=0.45)

    # --- Panel D: Multiplicative RF vs LR (Log Dot-Lollipop) & Linear Share (%) ---
    gsD = gs[1, 1].subgridspec(1, 2, width_ratios=[1.35, 0.95], wspace=0.10)
    axD1 = fig.add_subplot(gsD[0, 0])
    axD2 = fig.add_subplot(gsD[0, 1])

    clfs = ["LR (G=4)", "SVM (G=12)", "RF (G=36)"]
    clf_keys = ["LR", "SVM", "RF"]
    wall_vals = [df[df["classifier"] == c]["wall_ms_E1"].mean() / 1000.0 for c in clf_keys]
    inner_vals = [df[df["classifier"] == c]["inner_search_ms_E1"].mean() * 75.0 / 1000.0 for c in clf_keys]
    yc = np.arange(len(clfs))

    # Left subpanel: non-stacked paired horizontal dot-lollipop on log scale
    for i, (wv, iv) in enumerate(zip(wall_vals, inner_vals)):
        axD1.plot([1.0, wv], [yc[i] + 0.16, yc[i] + 0.16], color=OI["blue"], lw=2.2, alpha=0.75, zorder=2)
        axD1.plot([1.0, iv], [yc[i] - 0.16, yc[i] - 0.16], color=OI["vermilion"], lw=2.2, alpha=0.75, zorder=2)
        axD1.scatter([wv], [yc[i] + 0.16], color=OI["blue"], marker="s", s=54, edgecolor=OI["black"], lw=0.6,
                     label="Total E1 wall" if i == 0 else None, zorder=4)
        axD1.scatter([iv], [yc[i] - 0.16], color=OI["vermilion"], marker="o", s=54, edgecolor=OI["black"], lw=0.6,
                     label="Inner CV search" if i == 0 else None, zorder=4)
        axD1.text(wv * 1.48, yc[i] + 0.16, f"{wv:.1f} s", va="center", ha="left", fontsize=7.2,
                  color=OI["blue"], fontweight="bold" if i == 2 else "normal")
        axD1.text(iv * 1.48, yc[i] - 0.16, f"{iv:.1f} s", va="center", ha="left", fontsize=7.2,
                  color=OI["vermilion"], fontweight="bold" if i == 2 else "normal")

    axD1.set_xscale("log")
    axD1.set_xlim(1.0, 18000.0)
    axD1.set_ylim(-0.95, 3.25)
    axD1.set_yticks(yc)
    axD1.set_yticklabels(clfs, fontsize=8.0)
    axD1.set_xlabel("Mean E1 Time / Task (s, log)")
    axD1.set_title("D. RF/LR Time (Log) & Share (Linear)", loc="left", pad=8)
    axD1.grid(axis="x", ls=":", alpha=0.45)
    axD1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=7.0)
    axD1.text(
        0.02, 0.97,
        "RF/LR inner = 396.5× (9.0× grid × 44.1× fit) | 33.6× wall",
        transform=axD1.transAxes, ha="left", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )

    # Right subpanel: linear 0-100% stacked composition bar
    pct_inner = [100.0 * iv / wv for wv, iv in zip(wall_vals, inner_vals)]
    pct_other = [100.0 - p for p in pct_inner]
    axD2.barh(yc, pct_inner, height=0.48, color=OI["vermilion"], alpha=0.88, edgecolor=OI["black"], lw=0.6, label="Inner CV search")
    axD2.barh(yc, pct_other, left=pct_inner, height=0.48, color=OI["sky"], alpha=0.88, edgecolor=OI["black"], lw=0.6, label="Outer-fold & overhead")
    for i, (pi, po) in enumerate(zip(pct_inner, pct_other)):
        if pi >= 22:
            axD2.text(pi / 2, yc[i], f"{pi:.1f}%", va="center", ha="center", fontsize=7.1, color="white", fontweight="bold")
        else:
            axD2.text(pi + po / 2, yc[i], f"{pi:.1f}% / {po:.1f}%", va="center", ha="center", fontsize=6.8, color=OI["black"])
        if po >= 22 and pi >= 22:
            axD2.text(pi + po / 2, yc[i], f"{po:.1f}%", va="center", ha="center", fontsize=6.8, color=OI["black"])

    sm = rt["selector_outer_ms_E1"]
    axD2.set_xlim(0.0, 100.0)
    axD2.set_ylim(-0.95, 3.25)
    axD2.set_yticks(yc)
    axD2.set_yticklabels([])
    axD2.set_xticks([0, 50, 100])
    axD2.set_xlabel("Wall Share (%, linear)")
    axD2.grid(axis="x", ls=":", alpha=0.45)
    axD2.legend(loc="lower center", ncol=1, frameon=True, facecolor="white", edgecolor=OI["lightgray"], fontsize=6.4)
    axD2.text(
        0.50, 0.97,
        f"Selector E1 (ms/fold):\nMI {sm['MI']:.1f} · EN {sm['ELASTICNET']:.1f}\nANOVA {sm['ANOVA']:.1f} (8.7×)",
        transform=axD2.transAxes, ha="center", va="top", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OI["lightgray"], alpha=0.95),
    )

    save_fig(fig, "fig5_diagnostics_and_slurm_scaling")


# =============================================================================
# ESM FIGURE S1 (2 panels A, B)
# =============================================================================
def make_figS1():
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.6), gridspec_kw={"width_ratios": [1.0, 1.28]})
    plt.subplots_adjust(wspace=0.12)

    def draw_box(ax, x, y, w, h, text, fc="white", ec=OI["black"], lw=1.0, fs=7.4, bold=False):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=OI["black"], linespacing=1.25)

    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Cohort Eligibility & Freeze Audit (f757f7b2)", loc="left", pad=8, fontsize=10.0)

    draw_box(ax, 0.04, 0.85, 0.92, 0.11, "Public radMLBench Catalog (pinned commit f757f7b2)\n50 Tabular Radiomics Cohorts Audited (Zero-Model Pre-Freeze)", fc="#E8F4FA", ec=OI["blue"], bold=True, fs=7.5)
    ax.annotate("", xy=(0.25, 0.72), xytext=(0.25, 0.85), arrowprops=dict(arrowstyle="->", lw=1.2))
    draw_box(ax, 0.48, 0.70, 0.48, 0.115, "Pre-Manifest Excluded (n = 12)\nIR < 1.15 (BraTS-2021 IR=1.09,\n5 WORC cohorts, Sasaki2019, etc.)", fc="#FDEEE8", ec=OI["vermilion"], fs=7.0)
    ax.annotate("", xy=(0.48, 0.758), xytext=(0.25, 0.758), arrowprops=dict(arrowstyle="->", lw=1.0, color=OI["vermilion"]))

    draw_box(ax, 0.04, 0.60, 0.39, 0.11, "Manifest Candidates\n38 Cohorts (IR ≥ 1.15,\n" + r"$n_{\min} \geq 12$)", fc="#F7F7F7", ec=OI["black"], fs=7.3)
    ax.annotate("", xy=(0.235, 0.485), xytext=(0.235, 0.60), arrowprops=dict(arrowstyle="->", lw=1.2))
    draw_box(ax, 0.48, 0.49, 0.48, 0.115, "Primary Quality Exclusion (n = 1)\nHosny2018B (NaN ID row 188,\n99.9% zero row 173, 206 blank IDs)", fc="#FDEEE8", ec=OI["vermilion"], fs=7.0)
    ax.annotate("", xy=(0.48, 0.548), xytext=(0.235, 0.548), arrowprops=dict(arrowstyle="->", lw=1.0, color=OI["vermilion"]))

    draw_box(ax, 0.04, 0.31, 0.92, 0.16,
             "Frozen Confirmatory Benchmark: N = 37 Cohorts (7,214 rows; 2,436 minority)\n"
             "IR Strata: [1.15, 1.50) n=12 | [1.50, 1.85) n=7 | ≥ 1.85 n=18 (IR ≥ 3: n=5)\n"
             "5,328 Slurm v60_full tasks (3,996 Core-3 + 1,332 ADASYN); 0% attrition",
             fc="#E6F5EF", ec=OI["teal"], lw=1.3, fs=6.7, bold=True)
    ax.annotate("", xy=(0.26, 0.24), xytext=(0.26, 0.31), arrowprops=dict(arrowstyle="->", lw=1.1))
    ax.annotate("", xy=(0.74, 0.24), xytext=(0.74, 0.31), arrowprops=dict(arrowstyle="->", lw=1.1))

    draw_box(ax, 0.04, 0.03, 0.44, 0.20,
             "Grouping & Upstream Audit\n• StratifiedGroupKFold (n=2):\n  Wang2024 (67→65 native)\n  Huang2023 (212→207 near-dup)\n• Clean f757f7b2 subset: n=26\n• 35 sibling-pooled clusters",
             fc="white", ec=OI["gray"], fs=6.8)
    draw_box(ax, 0.52, 0.03, 0.44, 0.20,
             "Sub-Audits (Evaluated Subsets)\n• Volume safeguard: n=30\n• Calibration (LR+RF): 3,552 tasks\n• STRATOS zero-FB: n=30 | 100%-FB: n=5\n• Partial FB (≤2/15 repeats): n=2\n• " + r"$n_{\min} \geq 20$: n=32 | $> 20$: n=31",
             fc="white", ec=OI["gray"], fs=6.5)

    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("B. Leakage-Free 5×15×3 Nested CV & Four Paired Routes", loc="left", pad=8, fontsize=10.0)

    # Outer split top box
    draw_box(ax, 0.04, 0.875, 0.92, 0.105,
             "Outer Loop: 15 Repeats × 5 Stratified (or Group) Folds = 75 Outer Splits/Task\n"
             "CRN (master_seed = 42, HIERARCHICAL_SHA256_CRN_V4) → Outer Train (80%) | Held-Out Outer Test (20%)",
             fc="#E8F4FA", ec=OI["blue"], bold=True, fs=6.5)

    # Arrow from Outer Split to Stage 1 container
    ax.annotate("", xy=(0.50, 0.835), xytext=(0.50, 0.875), arrowprops=dict(arrowstyle="->", lw=1.1, color=OI["blue"]))

    # Stage 1 dashed container
    stage1 = FancyBboxPatch((0.03, 0.305), 0.94, 0.525, boxstyle="round,pad=0.008,rounding_size=0.015",
                            facecolor="#F8FBFE", edgecolor=OI["blue"], linestyle="--", linewidth=1.1)
    ax.add_patch(stage1)
    draw_box(ax, 0.05, 0.745, 0.90, 0.070,
             "Stage 1 — Inner 3-Fold CV STRICTLY Inside Outer Train (nested_routes_v4.py L924–1135)\n"
             "Split Outer Train → 3 Stratified/Group Inner Folds (Tr_j / Val_j) BEFORE scaling, selection, or resampling",
             fc="#DCEEF9", ec=OI["blue"], lw=0.85, fs=6.3, bold=True)

    lanes = [
        ("R0_NONE (Unweighted)", "On Inner Tr_j: Scale → Select k → Fit Unweighted Clf (grid) → Score untouched Inner Val_j", "#F4F4F4", OI["gray"]),
        ("R0_CW (Class-Weighted)", "On Inner Tr_j: Scale → Select k → Fit Balanced-CW Clf (grid) → Score untouched Inner Val_j", "#E6F5EF", OI["teal"]),
        ("E1 (Select → Resample)", "On Inner Tr_j: Scale → Select k → Resample (k-dim) → Fit Clf (grid) → Score untouched Inner Val_j", "#FFF6E5", OI["orange"]),
        ("E2 (Resample → Select) [H1]", "On Inner Tr_j: Scale → Resample (p-dim) → Select k → Fit Clf (grid) → Score untouched Inner Val_j", "#FDEEE8", OI["vermilion"]),
    ]
    ys = [0.635, 0.530, 0.425, 0.320]
    for yp, (title, desc, fc, ec) in zip(ys, lanes):
        draw_box(ax, 0.05, yp, 0.90, 0.088, f"{title}\n{desc}", fc=fc, ec=ec, lw=1.0, fs=6.2)

    # Arrow Stage 1 -> Stage 2
    ax.annotate("", xy=(0.50, 0.270), xytext=(0.50, 0.305), arrowprops=dict(arrowstyle="->", lw=1.1, color=OI["teal"]))

    # Stage 2 Outer Refit Box
    draw_box(ax, 0.04, 0.160, 0.92, 0.105,
             "Stage 2 — Outer Refit with Optimal θ* (Max Mean Inner-Val AUPRC; LR:4, SVM:12, RF:36)\n"
             "Re-fit full route pipeline (Scale + Route Order + Clf[θ*]) once on Outer Train (80%)",
             fc="#E6F5EF", ec=OI["teal"], lw=1.1, fs=6.4, bold=True)

    # Arrow Stage 2 -> Outer Test Evaluation
    ax.annotate("", xy=(0.50, 0.130), xytext=(0.50, 0.160), arrowprops=dict(arrowstyle="->", lw=1.1, color=OI["purple"]))

    # Bottom Firewall & Output Box
    draw_box(ax, 0.04, 0.012, 0.92, 0.115,
             "Held-Out Outer Test Evaluation & Analytic Prior-Shift Recalibration (calibrators.py L23–58)\n"
             "Outer Test (20%) NEVER resampled or seen during scaling/selection • OOF Raw & Fold-Local Prior-Shift Probs\n"
             "Metrics: AUPRC (H1), ROC-AUC, Nogueira Φ, Brier/BSS, |CITL|, ECE, Log-Loss, STRATOS, Slurm Wall/CPU",
             fc="#EEF2FA", ec=OI["purple"], lw=1.1, fs=6.2)

    save_fig(fig, "figS1_prisma_and_pipeline")


# =============================================================================
# ESM FIGURE S2 (3 panels A, B, C matching legend)
# =============================================================================
def make_figS2(fs, df):
    fig = plt.figure(figsize=(15.8, 7.6))
    fig.subplots_adjust(bottom=0.09)
    gs = GridSpec(2, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.34, hspace=0.40, figure=fig)

    # --- Panel A (left column spanning 2 rows): Prespecified Effect Modifiers ---
    axA = fig.add_subplot(gs[:, 0])
    groups = [
        ("Sampler", [
            ("SMOTE", fs["by_sampler_E2_E1"]["SMOTE"], False),
            ("ROS", fs["by_sampler_E2_E1"]["ROS"], False),
            ("RUS", fs["by_sampler_E2_E1"]["RUS"], False),
            ("ADASYN (Full-4)", fs["by_sampler_E2_E1"]["ADASYN"], False),
        ], OI["blue"]),
        ("Selector (C3)", [
            ("ANOVA", fs["by_selector_c3_E2_E1"]["ANOVA"], False),
            ("MI", fs["by_selector_c3_E2_E1"]["MI"], False),
            ("ELASTICNET", fs["by_selector_c3_E2_E1"]["ELASTICNET"], False),
        ], OI["teal"]),
        ("Budget k (C3)", [
            ("k = 2", fs["by_k_c3_E2_E1"]["2"], False),
            ("k = 4", fs["by_k_c3_E2_E1"]["4"], False),
            ("k = 8", fs["by_k_c3_E2_E1"]["8"], False),
            ("k = 16", fs["by_k_c3_E2_E1"]["16"], False),
        ], OI["orange"]),
        ("Classifier (C3)", [
            ("LR", fs["by_classifier_c3_E2_E1"]["LR"], False),
            ("SVM", fs["by_classifier_c3_E2_E1"]["SVM"], False),
            ("RF", fs["by_classifier_c3_E2_E1"]["RF"], False),
        ], OI["purple"]),
        ("Prespecified IR (C3)", [
            ("IR [1.15, 1.50) (n=12)", fs["ir_strata_c3_E2_E1"]["1.15_1.50"], False),
            ("IR [1.50, 1.85) (n=7)", fs["ir_strata_c3_E2_E1"]["1.50_1.85"], False),
            ("IR ≥ 1.85 (n=18)", fs["ir_strata_c3_E2_E1"]["ge_1.85"], False),
            ("IR ≥ 1.50 (n=25)", fs["ir_strata_c3_E2_E1"]["ge_1.50"], True),
        ], OI["vermilion"]),
    ]

    axA.axvline(0.0, color=OI["black"], ls="--", lw=0.9, zorder=1)
    y_cur = 0
    yticks, ylabs = [], []
    for gname, items, col in reversed(groups):
        fam_p = [d["p_t"] for _, d, is_pool in items if not is_pool]
        fam_ph = holm_adjust(fam_p)
        ph_map = {}
        j_idx = 0
        for lab, _, is_pool in items:
            if not is_pool:
                ph_map[lab] = fam_ph[j_idx]
                j_idx += 1

        for lab, d, is_pool in reversed(items):
            m = d["mean"]
            lo, hi = d["ci_boot_95"]
            axA.errorbar(m, y_cur, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4.8, elinewidth=1.3, capsize=2.4, zorder=4)
            if is_pool:
                p_txt = f"pooled p={d['p_t']:.3f}"
            else:
                p_txt = f"p_H={ph_map[lab]:.3f}"
            axA.text(0.0082, y_cur, f"{m:+.4f} ({p_txt})", va="center", ha="left", fontsize=6.9, color=OI["black"])
            yticks.append(y_cur)
            ylabs.append(lab)
            y_cur += 1.0
        axA.axhline(y_cur - 0.35, color=OI["lightgray"], lw=0.7)
        axA.text(-0.0098, y_cur - 0.12, gname, fontsize=7.3, fontweight="bold", color=col, va="bottom")
        y_cur += 0.65

    axA.set_yticks(yticks)
    axA.set_yticklabels(ylabs, fontsize=7.6)
    axA.set_xlim(-0.0102, 0.0205)
    axA.set_ylim(-0.7, y_cur + 0.55)
    axA.set_xlabel(r"$\Delta$AUPRC (E2 $-$ E1, 95% Boot CI)")
    axA.set_title("A. Prespecified Effect Modifiers (All Null, p_H ≥ 0.220)", loc="left", pad=10)
    axA.grid(axis="x", ls=":", alpha=0.45)

    def plot_heatmap(axH, sub_df, samp_list, col_var, col_vals, c1, c2, title_s, method="holm", vmin=-0.005, vmax=0.005):
        mat = np.zeros((len(samp_list), len(col_vals)))
        pmat = np.zeros_like(mat)
        for i, s in enumerate(samp_list):
            for j, cv in enumerate(col_vals):
                sub = sub_df[(sub_df["sampler"] == s) & (sub_df[col_var] == cv)]
                g = sub.groupby("dataset_id")[[c1, c2]].mean()
                diff = (g[c1] - g[c2]).to_numpy()
                mat[i, j] = diff.mean()
                _, pmat[i, j] = stats.ttest_1samp(diff, 0.0)
        flat_p = pmat.ravel()
        adj_p = (holm_adjust(flat_p) if method == "holm" else bh_fdr_adjust(flat_p)).reshape(pmat.shape)
        plab = "p_H" if method == "holm" else "q"

        im = axH.imshow(mat, cmap="RdBu", vmin=vmin, vmax=vmax, aspect="auto")
        axH.set_xticks(np.arange(len(col_vals)))
        axH.set_xticklabels(col_vals, fontsize=8.0)
        axH.set_yticks(np.arange(len(samp_list)))
        axH.set_yticklabels(samp_list, fontsize=8.0)
        axH.set_title(title_s, loc="left", pad=6, fontsize=9.2)
        for i in range(len(samp_list)):
            for j in range(len(col_vals)):
                val, pv = mat[i, j], adj_p[i, j]
                star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
                txt_col = "white" if abs(val) > vmax * 0.58 else OI["black"]
                axH.text(j, i, f"{val:+.4f}{star}\n({plab}={pv:.3f})", ha="center", va="center", fontsize=6.9,
                         color=txt_col, fontweight="bold" if star else "normal")
        cbar = fig.colorbar(im, ax=axH, fraction=0.046, pad=0.03)
        cbar.set_label(r"$\Delta$AUPRC", fontsize=7.6)

    # --- Panel B (top row cols 1 & 2): Core-3 E2 - E1 heatmaps (Holm-adjusted) ---
    df_c3 = df[df["sampler"].isin(["SMOTE", "ROS", "RUS"])]
    plot_heatmap(fig.add_subplot(gs[0, 1]), df_c3, ["SMOTE", "ROS", "RUS"], "selector", ["ANOVA", "MI", "ELASTICNET"],
                 "auprc_E2", "auprc_E1", "B1. Core-3 E2 − E1: Sampler × Selector", method="holm")
    plot_heatmap(fig.add_subplot(gs[0, 2]), df_c3, ["SMOTE", "ROS", "RUS"], "classifier", ["LR", "SVM", "RF"],
                 "auprc_E2", "auprc_E1", "B2. Core-3 E2 − E1: Sampler × Classifier", method="holm")

    # --- Panel C (bottom row cols 1 & 2): Full-4 E1 - R0_CW heatmaps (BH-FDR adjusted) ---
    plot_heatmap(fig.add_subplot(gs[1, 1]), df, ["SMOTE", "ROS", "RUS", "ADASYN"], "classifier", ["LR", "SVM", "RF"],
                 "auprc_E1", "auprc_R0_CW", "C1. Full-4 E1 − R0_CW: Sampler × Classifier", method="bh", vmin=-0.0040, vmax=0.0040)
    plot_heatmap(fig.add_subplot(gs[1, 2]), df, ["SMOTE", "ROS", "RUS", "ADASYN"], "selector", ["ANOVA", "MI", "ELASTICNET"],
                 "auprc_E1", "auprc_R0_CW", "C2. Full-4 E1 − R0_CW: Sampler × Selector", method="bh", vmin=-0.0040, vmax=0.0040)

    fig.text(
        0.5, 0.012,
        "Multiplicity control: Panel A & Panels B1–B2 (Tier-1 Core-3, m = 9/matrix) show family-wise Holm-adjusted p-values (p_H; all null, p_H ≥ 0.220; IR ≥ 1.50 is pooled sensitivity). "
        "Panels C1–C2 (Tier-2 exploratory, m = 12/matrix) show Benjamini–Hochberg FDR q-values (q); * q < 0.05, ** q < 0.01 (unadjusted nominal p-values are not starred).",
        ha="center", va="bottom", fontsize=7.2, color=OI["black"],
    )

    save_fig(fig, "figS2_effect_modifiers_interactions")


# =============================================================================
# ESM FIGURE S3 (2 panels A, B)
# =============================================================================
def make_figS3(fs, cm):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    plt.subplots_adjust(wspace=0.34)

    ctab = cm[cm["imbalance_ratio"] >= 3.0].sort_values("imbalance_ratio", ascending=False).reset_index(drop=True)

    ax = axes[0]
    routes = ["R0_NONE", "R0_CW", "E1", "E2"]
    cols_r = [OI["gray"], OI["teal"], OI["orange"], OI["vermilion"]]
    xr = np.arange(len(ctab))
    w = 0.18
    for k, (rname, col) in enumerate(zip(["auprc_R0_NONE", "auprc_R0_CW", "auprc_E1_f4", "auprc_E2_f4"], cols_r)):
        ax.bar(xr + (k - 1.5) * w, ctab[rname].to_numpy(), width=w, color=col, alpha=0.88, edgecolor=OI["black"], lw=0.55, label=routes[k])
    ax.scatter(xr, ctab["vol_auprc"].to_numpy(), marker="D", s=58, color=OI["blue"], edgecolor="white", lw=0.9, zorder=6, label="Shape-Volume Baseline")

    ax.set_xticks(xr)
    short_s3 = {"Colorectal-Liver-Metastases": "Colorectal-LM", "NSCLC-Radiogenomics": "NSCLC-Radio.", "Prostate-MRI-US-Biopsy": "Prostate-MRI"}
    ax.set_xticklabels([f"{short_s3.get(r.dataset_id, r.dataset_id)}\nIR={r.imbalance_ratio:.2f}\n" + r"$n_{\min}$" + f"={int(r.n_minority)}" for _, r in ctab.iterrows()], fontsize=7.2)
    ax.set_ylim(0.0, 0.66)
    ax.set_ylabel("Mean Test AUPRC (Full-4)")
    ax.set_title("A. Post-Hoc IR ≥ 3 Cohorts (n = 5): Routes vs. Volume", loc="left", pad=8)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False, fontsize=7.6)

    hcc_idx = ctab.index[ctab["dataset_id"] == "HCC-TACE-Seg"][0]
    ax.annotate("Volume > E2\n(0.263 vs 0.235)", xy=(hcc_idx, ctab.loc[hcc_idx, "vol_auprc"]),
                xytext=(hcc_idx, 0.39), ha="center", fontsize=7.0, color=OI["blue"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))
    pros_idx = ctab.index[ctab["dataset_id"] == "Prostate-MRI-US-Biopsy"][0]
    ax.annotate("Vol > R0_NONE\n(0.371 vs 0.360)", xy=(pros_idx, ctab.loc[pros_idx, "vol_auprc"]),
                xytext=(pros_idx, 0.50), ha="center", fontsize=7.0, color=OI["blue"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))

    ax = axes[1]
    loco = fs["ir3_loco"]
    loco_items = [
        ("All 5 cohorts (n = 5)", loco["all5"]["f4"], loco["all5"]["c3"]),
        ("Drop UCSF-PDGM", loco["drop_UCSF-PDGM"]["f4"], loco["drop_UCSF-PDGM"]["c3"]),
        ("Drop HCC-TACE-Seg", loco["drop_HCC-TACE-Seg"]["f4"], loco["drop_HCC-TACE-Seg"]["c3"]),
        ("Drop Colorectal-Liver-Met", loco["drop_Colorectal-Liver-Metastases"]["f4"], loco["drop_Colorectal-Liver-Metastases"]["c3"]),
        ("Drop NSCLC-Radiogen.", loco["drop_NSCLC-Radiogenomics"]["f4"], loco["drop_NSCLC-Radiogenomics"]["c3"]),
        ("Drop Prostate-MRI-US", loco["drop_Prostate-MRI-US-Biopsy"]["f4"], loco["drop_Prostate-MRI-US-Biopsy"]["c3"]),
    ]
    yl = np.arange(len(loco_items))[::-1]
    ax.axvline(0.0, color=OI["black"], ls="--", lw=0.9, zorder=1)
    off = 0.16

    for idx, (lab, df4, dc3) in enumerate(loco_items):
        yp = yl[idx]
        m4, lo4, hi4 = df4["mean"], df4["ci_t_95"][0], df4["ci_t_95"][1]
        m3, lo3, hi3 = dc3["mean"], dc3["ci_t_95"][0], dc3["ci_t_95"][1]
        ax.errorbar(m4, yp + off, xerr=[[m4 - lo4], [hi4 - m4]], fmt="s", color=OI["vermilion"], ms=5.4, elinewidth=1.4, capsize=3.0,
                    label="Full-4 (parametric 95% t-CI)" if idx == 0 else None)
        ax.errorbar(m3, yp - off, xerr=[[m3 - lo3], [hi3 - m3]], fmt="o", color=OI["blue"], ms=5.2, elinewidth=1.4, capsize=3.0,
                    label="Core-3 (parametric 95% t-CI)" if idx == 0 else None)
        p4_fmt = f"{df4['p_t']:.4f} (q6=0.117)" if idx == 0 else f"{df4['p_t']:.3f}"
        ax.text(0.044, yp + off, r"$p_t$" + f"={p4_fmt}, " + r"$p_W$" + f"={df4['p_wilcoxon']:.3f}", va="center", ha="left", fontsize=6.7, color=OI["vermilion"])
        ax.text(0.044, yp - off, r"$p_t$" + f"={dc3['p_t']:.3f}, " + r"$p_W$" + f"={dc3['p_wilcoxon']:.3f}", va="center", ha="left", fontsize=6.7, color=OI["blue"])

    ax.set_yticks(yl)
    ax.set_yticklabels([x[0] for x in loco_items], fontsize=7.8)
    ax.set_xlim(-0.015, 0.095)
    ax.set_xticks([-0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    ax.set_xlabel(r"$\Delta$AUPRC (E2 $-$ E1, Parametric 95% $t$-CI)")
    ax.set_title("B. Leave-One-Cohort-Out (LOCO) Fragility", loc="left", pad=8)
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=1, frameon=False, fontsize=7.6)

    save_fig(fig, "figS3_posthoc_ir3_diagnostics")


def main():
    fs, cm, df = load_data()
    make_fig1(fs, cm)
    make_fig2(fs, cm)
    make_fig3(fs, cm)
    make_fig4(fs)
    make_fig5(fs, cm, df)
    make_figS1()
    make_figS2(fs, df)
    make_figS3(fs, cm)
    print("All 8 aligned figures (16 files) generated successfully in", OUT_DIR)


if __name__ == "__main__":
    main()
