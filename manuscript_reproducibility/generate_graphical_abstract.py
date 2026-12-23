#!/usr/bin/env python3
"""Generate publication-grade Graphical Abstract (300 DPI PNG + vector PDF) for European Radiology Experimental."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
_DEFAULT_VDIR = OUT_DIR.parent / "trabajo" / "verified_stats_from_zip"
VDIR = Path(os.environ.get("V60_VERIFIED_DIR", str(_DEFAULT_VDIR)))
STATS_JSON = VDIR / "figure_stats.json"
TASKS_CSV = VDIR / "tasks_5328.csv"

OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "gray": "#666666",
    "lightgray": "#D9D9D9",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, fc, ec, lw=1.2):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)


def main() -> None:
    fs = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(TASKS_CSV)

    fig = plt.figure(figsize=(14.4, 5.8), facecolor="white")
    fig.suptitle(
        "Resampling Order vs. Class Weighting in Imbalanced Tabular Radiomics (37 Cohorts · 5,328 Nested-CV Tasks)",
        fontsize=12.4, fontweight="bold", color=OI["black"], y=0.975,
    )

    gs = GridSpec(2, 4, width_ratios=[1.05, 1.15, 1.15, 1.05], height_ratios=[1.0, 1.0],
                  left=0.02, right=0.98, top=0.89, bottom=0.10, wspace=0.28, hspace=0.42, figure=fig)

    # --- LEFT COLUMN: Study Design (spanning both rows) ---
    axL = fig.add_subplot(gs[:, 0])
    axL.set_xlim(0, 1)
    axL.set_ylim(0, 1)
    axL.axis("off")

    box(axL, 0.03, 0.03, 0.94, 0.94, "#F6FAFD", OI["blue"], lw=1.4)
    axL.text(0.50, 0.92, "1. Benchmark Design", ha="center", va="center",
             fontsize=10.5, fontweight="bold", color=OI["blue"])

    steps = [
        ("37 radMLBench Cohorts\n(commit f757f7b2)\n7,214 rows · 2,436 events\nIR 1.18–8.29 · p = 105–11,165", 0.71, 0.16, "#FFFFFF", OI["blue"]),
        ("Leakage-Free 5×15×3 CV\nInner 3-fold strictly inside\nOuter Train (nested_routes_v4.py)\n5,328 Slurm v60_full tasks", 0.48, 0.17, "#FFFFFF", OI["teal"]),
        ("4 Paired Routes Tested\n• R0_NONE (unweighted)\n• R0_CW (inverse class weight)\n• E1 (Select → Resample)\n• E2 (Resample → Select)", 0.19, 0.23, "#FFFFFF", OI["black"]),
    ]
    for txt, y0, h0, fc, ec in steps:
        box(axL, 0.08, y0, 0.84, h0, fc, ec, lw=1.0)
        axL.text(0.50, y0 + h0 / 2, txt, ha="center", va="center", fontsize=8.0, color=OI["black"], linespacing=1.28)

    axL.annotate("", xy=(0.50, 0.655), xytext=(0.50, 0.705), arrowprops=dict(arrowstyle="->", lw=1.3, color=OI["blue"]))
    axL.annotate("", xy=(0.50, 0.425), xytext=(0.50, 0.475), arrowprops=dict(arrowstyle="->", lw=1.3, color=OI["teal"]))
    axL.text(0.50, 0.10, "3 Selectors × 4 k × 4 Samplers × 3 Clfs\nAnalytic Prior-Shift Recalibration",
             ha="center", va="center", fontsize=7.6, color=OI["gray"], fontweight="bold")

    # --- CENTER TOP-LEFT: Discrimination (H1 & E1-R0_CW) ---
    ax1 = fig.add_subplot(gs[0, 1])
    c3 = fs["c3_contrasts"]
    f4 = fs["f4_contrasts"]
    labels1 = ["E1−R0_CW\n(Full-4)", "H1: E2−E1\n(Full-4)", "H1: E2−E1\n(Core-3)"]
    means1 = [f4["E1_minus_R0_CW"]["mean"], f4["E2_minus_E1"]["mean"], c3["E2_minus_E1"]["mean"]]
    cis1 = [f4["E1_minus_R0_CW"]["ci_boot_95"], f4["E2_minus_E1"]["ci_boot_95"], c3["E2_minus_E1"]["ci_boot_95"]]
    cols1 = [OI["vermilion"], OI["gray"], OI["blue"]]
    y1 = np.arange(3)
    ax1.axvline(0, color=OI["black"], ls="--", lw=0.9)
    for i in range(3):
        lo, hi = cis1[i]
        ax1.errorbar(means1[i], y1[i], xerr=[[means1[i] - lo], [hi - means1[i]]], fmt="o",
                     color=cols1[i], ms=5.5, elinewidth=1.6, capsize=3.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1, fontsize=7.6)
    ax1.set_xlim(-0.0055, 0.0055)
    ax1.set_ylim(-1.15, 2.55)
    ax1.set_xlabel("Paired ΔAUPRC (95% Boot CI)", fontsize=7.8)
    ax1.set_title("2A. Null Order (H1) & E1 < R0_CW", fontsize=9.0, fontweight="bold", loc="left", pad=6)
    ax1.grid(axis="x", ls=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(0.98, 0.05, "H1 p=0.639 (upper-bound I²_CV=91.5%)\nE1<R0_CW 31/37 (q=0.015; Δ=−0.0012)", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=6.4, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["lightgray"]))

    # --- CENTER TOP-RIGHT: Stability Collapse ---
    ax2 = fig.add_subplot(gs[0, 2])
    st = fs["stability"]
    s_labs = ["Core-3\nAll", "RUS", "ROS", "SMOTE"]
    s_vals = [st["c3"]["mean"], st["by_sampler"]["RUS"]["mean"], st["by_sampler"]["ROS"]["mean"], st["by_sampler"]["SMOTE"]["mean"]]
    s_cols = [OI["blue"], OI["vermilion"], OI["orange"], OI["teal"]]
    x2 = np.arange(4)
    ax2.axhline(0, color=OI["black"], lw=0.8)
    ax2.axvline(0.5, color=OI["lightgray"], ls=":", lw=1.0)
    bars2 = ax2.bar(x2, s_vals, width=0.58, color=s_cols, edgecolor=OI["black"], lw=0.6, alpha=0.9)
    for b, v in zip(bars2, s_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v - 0.008, f"{v:.3f}", ha="center", va="top", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labs, fontsize=7.5)
    ax2.set_ylim(-0.175, 0.015)
    ax2.set_ylabel("ΔΦ̂ (E2 − E1)", fontsize=7.8)
    ax2.set_title("2B. E2 Stability Collapse (37/37)", fontsize=9.0, fontweight="bold", loc="left", pad=6)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(0.98, 0.10, "Core-3: 37/37 worse\np = 5.8×10⁻¹³", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=6.9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["lightgray"]))

    # --- CENTER BOTTOM-LEFT: Prior-Shift Brier Recovery ---
    ax3 = fig.add_subplot(gs[1, 1])
    rec = fs["calibration"]["brier_recovery_pct"]
    r_labs = ["R0_CW", "E1", "E2"]
    r_vals = [rec["R0_CW"], rec["E1"], rec["E2"]]
    r_cols = [OI["teal"], OI["orange"], OI["vermilion"]]
    x3 = np.arange(3)
    ax3.axhline(100.0, color=OI["black"], ls="--", lw=0.9)
    bars3 = ax3.bar(x3, r_vals, width=0.52, color=r_cols, edgecolor=OI["black"], lw=0.6, alpha=0.9)
    for idx_b, (b, v) in enumerate(zip(bars3, r_vals)):
        if idx_b == 0:
            ax3.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=OI["black"])
        else:
            ax3.text(b.get_x() + b.get_width() / 2, v - 8.5, f"{v:.1f}%", ha="center", va="top", fontsize=7.3, fontweight="bold", color="white")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(r_labs, fontsize=8.0)
    ax3.set_ylim(0, 122)
    ax3.set_ylabel("Brier Recovery (%)", fontsize=7.8)
    ax3.set_title("2C. Prior-Shift Brier Recovery", fontsize=9.0, fontweight="bold", loc="left", pad=6)
    ax3.grid(axis="y", ls=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.text(0.98, 0.10, "E1 worse 37/37 (LR 33/37)\nSTRATOS (n=30, zero-FB):\n0.442 comb. (LR 0.500)", transform=ax3.transAxes,
             ha="right", va="bottom", fontsize=6.6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["lightgray"]))

    # --- CENTER BOTTOM-RIGHT: Compute & Volume Safeguard (dot-lollipop on log scale) ---
    ax4 = fig.add_subplot(gs[1, 2])
    c_labs = ["LR\n(G=4)", "SVM\n(G=12)", "RF\n(G=36)"]
    c_vals = [float(df[df["classifier"] == c]["wall_ms_E1"].mean() / 1000.0) for c in ["LR", "SVM", "RF"]]
    c_cols = [OI["teal"], OI["blue"], OI["vermilion"]]
    y4 = np.arange(3)
    for yv, wv, col in zip(y4, c_vals, c_cols):
        ax4.plot([1.0, wv], [yv, yv], color=col, lw=2.4, alpha=0.80, zorder=2)
        ax4.scatter([wv], [yv], color=col, s=64, edgecolor=OI["black"], lw=0.7, zorder=4)
        ax4.text(wv * 1.30, yv, f"{wv:.1f} s", va="center", ha="left", fontsize=7.2, fontweight="bold", color=OI["black"])
    ax4.set_xscale("log")
    ax4.set_xlim(1.0, 5000.0)
    ax4.set_ylim(-0.55, 2.55)
    ax4.set_yticks(y4)
    ax4.set_yticklabels(c_labs, fontsize=7.6)
    ax4.set_xlabel("Mean E1 Wall / Task (s, log)")
    ax4.set_title("2D. Compute & Volume Safeguard", fontsize=9.0, fontweight="bold", loc="left", pad=6)
    ax4.grid(axis="x", ls=":", alpha=0.45)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.text(0.98, 0.08, "LR 33.6× faster than RF\nVolume > all 4 in 9/30", transform=ax4.transAxes,
             ha="right", va="bottom", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["lightgray"]))

    # --- RIGHT COLUMN: Clinical / Methodological Take-Home ---
    axR = fig.add_subplot(gs[:, 3])
    axR.set_xlim(0, 1)
    axR.set_ylim(0, 1)
    axR.axis("off")

    box(axR, 0.03, 0.03, 0.94, 0.94, "#F4FBF8", OI["teal"], lw=1.4)
    axR.text(0.50, 0.92, "3. Practical Default", ha="center", va="center",
             fontsize=10.5, fontweight="bold", color=OI["teal"])

    recs = [
        ("R0_NONE or R0_CW + Prior Shift\nR0_NONE avoids raw distortion;\nR0_CW ≈ E1 on AUPRC, superior\nprior-shift Brier (LR 99.4%)", 0.67, 0.20, "#FFFFFF", OI["teal"]),
        ("Regularized LR + ANOVA / EN\nMarginal LR AUPRC 0.559 (0.561\nw/ ANOVA/EN) & slope 0.500 (n=30)\n33.6× faster than RF (9× smaller grid)", 0.43, 0.20, "#FFFFFF", OI["blue"]),
        ("Avoid Pre-Selection E2 & Audit\nAlways report AUPRC, STRATOS\nslope (ideal 1.0; obs. <0.5),\nand tumor-volume baseline", 0.19, 0.20, "#FFFFFF", OI["vermilion"]),
    ]
    for txt, y0, h0, fc, ec in recs:
        box(axR, 0.08, y0, 0.84, h0, fc, ec, lw=1.0)
        axR.text(0.50, y0 + h0 / 2, txt, ha="center", va="center", fontsize=7.5, color=OI["black"], linespacing=1.24)

    axR.text(0.50, 0.095, "Scope: BENCHMARK_ONLY (N=37)\nExternal: H-Next (RadiomicsHub + TCIA/Zenodo)",
             ha="center", va="center", fontsize=6.5, color=OI["gray"], fontweight="bold")

    png_path = OUT_DIR / "graphical_abstract.png"
    pdf_path = OUT_DIR / "graphical_abstract.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path.name} ({png_path.stat().st_size:,} B) and {pdf_path.name} ({pdf_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
