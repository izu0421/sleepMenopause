#!/usr/bin/env python3
"""
Remade Figure 1: Age-related divergence in sleep continuity and distress in women
(<40 vs >=40 years; population cohort, Yu 2023).

Inputs (original data):
  - additional_anlaysis_sleephubs/age_comparison_women_forestplot_data.csv
  - additional_anlaysis_sleephubs/age_comparison_women_descriptive_stats_data.csv

Fixes over original manuscript Figure 1:
  1. Removes the massive blank bottom whitespace artifact.
  2. Removes misleading red/blue cell shading on non-significant rows
     (Problem Noticeability, Daytime Interference, Daytime Sleepiness).
  3. Reports exact Mann-Whitney U P-values (fixing the manuscript's
     "Wilcoxon signed-rank" typo) alongside Hedges' g (95% CI).
  4. Matches the exact unified Nature visual language of Figures 5-7.

Outputs:
  - fig1_age_sleep_remade.pdf / .png / .svg
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
SH_DIR = os.path.join(BASE, "additional_anlaysis_sleephubs")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.4,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY  = "#1E293B"
SLATE = "#475569"
MUTED = "#64748B"
GREY  = "#CBD5E1"
LIGHT = "#E2E8F0"
BAND  = "#F8FAFC"
RED   = "#C83E4D"
RED_TINT  = "#FDF2F3"
BLUE_TINT = "#F0F5FA"
MINUS = "\u2212"

def fmt_p(p):
    if p < 1e-4:
        m, e = f"{p:.1e}".split("e")
        return f"{m}\u00d710$^{{{int(e)}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.3f}"

def fmt_g(x):
    return f"{MINUS}{abs(x):.2f}" if x < 0 else f"+{x:.2f}"

# ---- Load original data -----------------------------------------------------
fp = pd.read_csv(os.path.join(SH_DIR, "age_comparison_women_forestplot_data.csv"))
ds = pd.read_csv(os.path.join(SH_DIR, "age_comparison_women_descriptive_stats_data.csv"))

# Build SD lookup
sd_map = ds.set_index(["Variable", "Age_Group"])["SD"].to_dict()
n_map  = ds.set_index(["Variable", "Age_Group"])["N"].to_dict()
m_map  = ds.set_index(["Variable", "Age_Group"])["Mean"].to_dict()

NAME_MAP = {
    "ISI Score": "Insomnia Severity Index (ISI)",
    "Sleep Maintenance": "Sleep maintenance",
    "Early Waking": "Early morning waking",
    "Sleep Dissatisfaction": "Sleep dissatisfaction",
    "Worry/Distress": "Sleep-related worry / distress",
    "Problem Noticeability": "Problem noticeability",
    "Daytime Sleepiness": "Daytime sleepiness",
    "Daytime Interference": "Daytime interference",
}

# Keep clean descending order by Hedges' g (matching manuscript narrative)
fp = fp.sort_values("Hedges_g", ascending=False).reset_index(drop=True)

# ---- Figure layout (7.4 x 3.85 in — tight, crisp, ZERO wasted bottom space!) -
fig = plt.figure(figsize=(7.4, 3.85), facecolor="white")
# Left Panel A: clean aligned table; Right Panel B: Hedges' g forest plot + P column
axB = fig.add_axes([0.525, 0.210, 0.295, 0.605])
trB = axB.get_yaxis_transform()

# X coordinates relative to axB (left table extends into negative axes frac; right stats into >1)
X_VAR   = -1.68
X_LT40  = -0.60
X_GE40  = -0.20
X_GVAL  = 1.08
X_PVAL  = 1.48

hdr_y = -0.92
# Column headers
axB.text(X_VAR, hdr_y, "Sleep measure", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=7.3, color=NAVY)
axB.text(X_LT40, hdr_y, "Age <40 y\nMean \u00b1 SD (n)", transform=trB, ha="center", va="center",
         fontweight="bold", fontsize=6.7, color=NAVY, linespacing=1.12)
axB.text(X_GE40, hdr_y, "Age \u226540 y\nMean \u00b1 SD (n)", transform=trB, ha="center", va="center",
         fontweight="bold", fontsize=6.7, color=NAVY, linespacing=1.12)
axB.text(0.50, hdr_y, "Standardised difference\n(Hedges' g, 95% CI)", transform=trB, ha="center", va="center",
         fontweight="bold", fontsize=6.7, color=NAVY, linespacing=1.12)
axB.text(X_GVAL, hdr_y, "g", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=7.2, color=NAVY, style="italic")
axB.text(X_PVAL, hdr_y, "$P$ (MWU)", transform=trB, ha="right", va="center",
         fontweight="bold", fontsize=7.0, color=NAVY)

axB.plot([X_VAR - 0.02, 1.50], [hdr_y + 0.45, hdr_y + 0.45], transform=trB,
         color=NAVY, lw=0.75, clip_on=False)

# Vertical zero line stops cleanly at the horizontal header rule!
axB.plot([0, 0], [hdr_y + 0.45, len(fp) - 0.45], color=MUTED, lw=0.75, ls="--", zorder=1)

for i, r in fp.iterrows():
    v = r["Variable"]
    sig = r["P (Mann-Whitney)"] < 0.05
    # Subtle row shading only for significant rows (or alternating)
    if sig:
        axB.add_patch(Rectangle((X_VAR - 0.02, i - 0.44), 1.52 + abs(X_VAR), 0.88,
                                transform=trB, facecolor=RED_TINT if i % 2 == 0 else "#FFF7F8",
                                edgecolor="none", zorder=0, clip_on=False))
    elif i % 2 == 1:
        axB.add_patch(Rectangle((X_VAR - 0.02, i - 0.44), 1.52 + abs(X_VAR), 0.88,
                                transform=trB, facecolor=BAND, edgecolor="none",
                                zorder=0, clip_on=False))

    # Measure name
    axB.text(X_VAR, i, NAME_MAP.get(v, v), transform=trB, ha="left", va="center",
             fontsize=6.9, fontweight="bold" if sig else "normal",
             color=NAVY if sig else SLATE)

    # Mean +/- SD (n) columns
    m_lt, sd_lt, n_lt = m_map[(v, "Below 40")], sd_map[(v, "Below 40")], int(n_map[(v, "Below 40")])
    m_ge, sd_ge, n_ge = m_map[(v, "Above 40")], sd_map[(v, "Above 40")], int(n_map[(v, "Above 40")])

    # Soft tinted pill on >=40 ONLY when significantly worse (never on non-significant rows!)
    if sig:
        axB.add_patch(Rectangle((X_GE40 - 0.175, i - 0.34), 0.35, 0.68, transform=trB,
                                facecolor="#FADADD", edgecolor="none", zorder=1, clip_on=False))
        axB.add_patch(Rectangle((X_LT40 - 0.175, i - 0.34), 0.35, 0.68, transform=trB,
                                facecolor=BLUE_TINT, edgecolor="none", zorder=1, clip_on=False))

    axB.text(X_LT40, i, f"{m_lt:.2f} \u00b1 {sd_lt:.2f} ({n_lt})", transform=trB,
             ha="center", va="center", fontsize=6.2, color=NAVY if sig else SLATE, zorder=2)
    axB.text(X_GE40, i, f"{m_ge:.2f} \u00b1 {sd_ge:.2f} ({n_ge})", transform=trB,
             ha="center", va="center", fontsize=6.2, fontweight="bold" if sig else "normal",
             color=NAVY if sig else SLATE, zorder=2)

    # Forest point & 95% CI
    g, lo, hi = r["Hedges_g"], r["CI_Low"], r["CI_High"]
    axB.hlines(i, lo, hi, color=NAVY, lw=1.0, zorder=2)
    axB.scatter(g, i, s=36, facecolor=RED if sig else "white", edgecolor=NAVY, lw=0.75, zorder=3)

    # Numeric Hedges' g and exact Mann-Whitney P
    axB.text(X_GVAL, i, fmt_g(g), transform=trB, ha="left", va="center",
             fontsize=6.5, color=NAVY if sig else MUTED, fontweight="bold" if sig else "normal")
    axB.text(X_PVAL, i, fmt_p(r["P (Mann-Whitney)"]), transform=trB, ha="right", va="center",
             fontsize=6.5, color=NAVY if sig else MUTED,
             fontweight="bold" if r["P (Mann-Whitney)"] < 0.01 else "normal")

# Divider between significant (top 5) and non-significant (bottom 3)
axB.plot([X_VAR - 0.02, 1.50], [4.5, 4.5], transform=trB, color=GREY, lw=0.65, ls=":", clip_on=False)

axB.set_xlim(-0.35, 0.55)
axB.set_xticks([-0.25, 0.00, 0.25, 0.50])
axB.set_xticklabels([f"{MINUS}0.25", "0.00", "+0.25", "+0.50"])
axB.set_ylim(len(fp) - 0.45, hdr_y - 0.55)
axB.set_yticks([])
axB.spines["left"].set_visible(False)
axB.set_xlabel("Standardised mean difference, Hedges' $g$ (95% CI)\nBetter in \u226540 y \u2190   |   \u2192 Worse in \u226540 y",
               labelpad=4, fontsize=6.8)

# Legend cleanly at bottom-left (zero grey footnote or giant banner!)
leg_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.75, markersize=5.5, label="Mann\u2013Whitney $U$ $P$ < 0.05"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.75, markersize=5.5, label="Mann\u2013Whitney $U$ $P$ \u2265 0.05"),
]
fig.legend(handles=leg_h, loc="lower left", bbox_to_anchor=(0.025, 0.030),
           ncol=2, frameon=False, fontsize=6.3, handletextpad=0.35, columnspacing=1.0)

fig.text(0.020, 0.960, "A", fontsize=11.5, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.510, 0.960, "B", fontsize=11.5, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig1_age_sleep_remade")
