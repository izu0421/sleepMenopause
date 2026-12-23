#!/usr/bin/env python3
"""
Publication-grade figure: Multi-cohort female adrenal cortex steroidogenesis
(11 female donors, 40,496 cortical cells: 5 snRNA-seq + 6 scRNA-seq) integrated
with AlphaGenome 2 adrenal-cortex regulatory hits, highlighting VDR as a
preserved, druggable postmenopausal target.

Outputs:
  - remade_figures/fig_adrenal_female_validation.{pdf,png,svg}
  - remade_figures/a4_artboards/fig_adrenal_female_validation_a4.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
OUT_DIR = os.path.join(BASE, "remade_figures")
CACHE = os.path.join(OUT_DIR, "data_cache")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.4,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY   = "#1E293B"
SLATE  = "#475569"
MUTED  = "#64748B"
GREY   = "#CBD5E1"
LIGHT  = "#E2E8F0"
RED    = "#C83E4D"
DARKR  = "#9B2226"
ROSE   = "#E5989B"
BLUE   = "#2B5C8F"
TEAL   = "#1E7A66"
PLUM   = "#7E57A0"
AMBER  = "#D97724"
GOLD   = "#B45309"
MINUS  = "\u2212"

# Load tables
ov_lmm  = pd.read_csv(os.path.join(CACHE, "sc_lmer_results.tsv"), sep="\t")
ad_lmm  = pd.read_csv(os.path.join(CACHE, "adrenal_female_lmer_results.tsv"), sep="\t")
ad_pb   = pd.read_csv(os.path.join(CACHE, "adrenal_female_pseudobulk.csv"))

fig = plt.figure(figsize=(7.9, 7.6), facecolor="white")
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.15],
              width_ratios=[1.05, 1.05], left=0.11, right=0.96, top=0.945, bottom=0.075,
              hspace=0.38, wspace=0.31)

# =============================================================================
# PANEL A: Ovary theca interna collapse vs Adrenal ZR preservation
# =============================================================================
axA = fig.add_subplot(gs[0, 0])
ov_sub = ov_lmm[(ov_lmm["tissue"] == "Ovary") & (ov_lmm["cell_type"] == "theca_interna")].set_index("gene")
ad_bin = ad_lmm[(ad_lmm["cohort"] == "All_11F_binary") & (ad_lmm["zone"] == "ZR")].set_index("gene")
ad_per = ad_lmm[(ad_lmm["cohort"] == "All_11F_per10y") & (ad_lmm["zone"] == "ZR")].set_index("gene")

genes_A = ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1", "AKR1C3", "CYP11B1"]
yA = np.arange(len(genes_A))[::-1]
axA.axvline(0, color=MUTED, ls="--", lw=0.85, zorder=1)

for yi, g in zip(yA, genes_A):
    if g in ov_sub.index:
        b = float(ov_sub.loc[g, "beta_ge50_vs_lt50"])
        se = float(ov_sub.loc[g, "se"])
        sig = float(ov_sub.loc[g, "p_adj"]) < 0.05
        axA.hlines(yi + 0.16, b - 1.96*se, b + 1.96*se, color=PLUM, lw=1.4, zorder=2)
        axA.scatter(b, yi + 0.16, s=34, marker="o", facecolor=PLUM if sig else "white",
                    edgecolor=PLUM, lw=1.0, zorder=3)
    if g in ad_bin.index:
        b = float(ad_bin.loc[g, "beta"])
        se = float(ad_bin.loc[g, "se"])
        sig = float(ad_bin.loc[g, "p_value"]) < 0.05
        axA.hlines(yi - 0.16, b - 1.96*se, b + 1.96*se, color=RED, lw=1.4, zorder=2)
        axA.scatter(b, yi - 0.16, s=36, marker="s", facecolor=RED if sig else "white",
                    edgecolor=RED, lw=1.0, zorder=3)
        if g == "SULT2A1":
            axA.text(b - 1.96*se - 0.06, yi - 0.16, "P = 0.008", ha="right", va="center",
                     fontsize=6.4, fontweight="bold", color=RED)

axA.set_yticks(yA, [f"$\\it{{{g}}}$" for g in genes_A], fontsize=7.6)
axA.set_xlim(-2.25, 1.95)
axA.set_ylim(-2.65, 7.65)
axA.set_xticks([-2.0, -1.0, 0.0, 1.0])
axA.set_xticklabels([f"{MINUS}2.0", f"{MINUS}1.0", "0.0", "1.0"])
axA.set_xlabel("REML lmer effect, \u226550 vs <50 y (95% CI)", fontsize=7.3)
axA.set_title("Ovary collapse vs adrenal ZR preservation", fontsize=8.6, fontweight="bold", color=NAVY, loc="left", pad=6)
axA.text(-0.22, 1.08, "a", transform=axA.transAxes, fontsize=11, fontweight="bold", color=NAVY)
legA = [
    Line2D([], [], marker="o", color=PLUM, markerfacecolor=PLUM, markersize=5.0, lw=1.2, label="Ovary theca (n = 12, sig.)"),
    Line2D([], [], marker="s", color=RED, markerfacecolor=RED, markersize=5.0, lw=1.2, label="Adrenal ZR (n = 11, sig.)"),
    Line2D([], [], marker="s", color=SLATE, markerfacecolor="white", markersize=4.8, lw=1.0, label="Not significant"),
]
axA.legend(handles=legA, loc="lower left", ncol=1, frameon=False, fontsize=6.2, bbox_to_anchor=(0.0, 0.0))

# =============================================================================
# PANEL B: Selective adrenal SULT2A1 decline (adrenopause) across 11 females
# =============================================================================
axB = fig.add_subplot(gs[0, 1])
zr_sult = ad_pb[(ad_pb["zone"] == "ZR") & (ad_pb["gene"] == "SULT2A1")].copy()
study_style = {
    "ENCODE4":      ("o", BLUE,  "ENCODE4 (snRNA)"),
    "LeFloch2022":  ("D", TEAL,  "Le Floch 2022 (snRNA)"),
    "Kastriti2026": ("s", RED,   "Kastriti 2026 (scRNA)"),
    "Iwahashi2024": ("^", AMBER, "Iwahashi 2024 (scRNA)"),
}

for assay_name, col, ls_style in [("scRNA", RED, "-"), ("snRNA", BLUE, "--")]:
    sub = zr_sult[zr_sult["assay"] == assay_name]
    slope, intercept = np.polyfit(sub["age"], sub["mean_expr"], 1)
    xs = np.linspace(sub["age"].min() - 1.5, sub["age"].max() + 1.5, 50)
    axB.plot(xs, intercept + slope * xs, color=col, ls=ls_style, lw=1.5, alpha=0.85, zorder=2)

for _, r in zr_sult.iterrows():
    mk, col, _ = study_style[r["study"]]
    axB.scatter(r["age"], r["mean_expr"], marker=mk, s=50, facecolor=col, edgecolor=NAVY, lw=0.75, zorder=4)

axB.axvline(50, color=GREY, ls=":", lw=1.1, zorder=1)
axB.text(49.0, 0.07, "Age 50", fontsize=6.5, color=MUTED, ha="right", va="bottom")
axB.text(0.97, 0.96, f"Combined REML lmer:\n\u03b2 = {MINUS}0.245 / 10 y\nP = 2.1\u00d710$^{{-4}}$ (q = 0.0023)\nscRNA & snRNA both {MINUS}0.245 / 10 y",
         transform=axB.transAxes, ha="right", va="top", fontsize=6.3, fontweight="bold", color=NAVY,
         bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=GREY, lw=0.7))

axB.set_xlim(12, 68)
axB.set_ylim(0.0, 1.95)
axB.set_xlabel("Female donor age (years)", fontsize=7.3)
axB.set_ylabel("ZR donor mean $\\it{SULT2A1}$ (log1p CP10K)", fontsize=7.3)
axB.set_title("Selective adrenal $\\it{SULT2A1}$ decline (adrenopause)", fontsize=8.6, fontweight="bold", color=NAVY, loc="left", pad=6)
axB.text(-0.20, 1.08, "b", transform=axB.transAxes, fontsize=11, fontweight="bold", color=NAVY)
legB = [Line2D([], [], marker=mk, color="none", markerfacecolor=col, markeredgecolor=NAVY, markersize=5.2, label=lbl)
        for mk, col, lbl in study_style.values()]
axB.legend(handles=legB, loc="lower left", frameon=False, fontsize=6.1)

# =============================================================================
# PANEL C: Multi-donor (11F) AG2 adrenal-cortex hits across assays & age (VDR!)
# =============================================================================
axC = fig.add_subplot(gs[1, 0])

# Show verified T-increasing allele effects in the NEW 11-female multi-donor adrenal cortex
# PLUS assay-pure (snRNA 5F, scRNA 6F) and age-stratified (<50y, >=50y) dots!
ag_reg = [
    ("VDR",    "rs117913411", "ZF", +1.212, +1.301, +1.000, +1.085, +1.307, True,  "Vit. D nuclear rec."),
    ("PRLR",   "rs112694713", "ZG", +0.968, +0.967, +0.719, +0.919, +0.898, False, "Prolactin rec. (\u2193 ZF)"),
    ("SOAT1",  "rs2152318",   "ZG", +0.225, +0.184, +0.222, +0.200, +0.195, False, "Chol. esterification"),
    ("ADCY6",  "rs35801460",  "ZR", +0.094, +0.097, +0.059, +0.069, +0.103, False, "ACTH cAMP cyclase"),
    ("CYB5A",  "rs9319895",   "ZR", +0.010, +0.004, +0.011, +0.004, +0.006, False, "17,20-lyase cofactor"),
    ("FGF9",   "rs9506725",   "ZG", -0.374, -0.391, -0.291, -0.342, -0.363, False, "Cortical lineage FGF"),
]
zone_col_map = {"ZR": DARKR, "ZF": RED, "ZG": ROSE}
yC = np.arange(len(ag_reg))[::-1]

# Warm highlight band behind VDR (row 0)
axC.axhspan(yC[0] - 0.48, yC[0] + 0.46, facecolor="#FEF3C7", alpha=0.68, edgecolor="#F59E0B", lw=0.7, zorder=0)
axC.axvline(0, color=MUTED, ls="--", lw=0.85, zorder=1)
axC.hlines(yC, 0, [r[3] for r in ag_reg], color=GREY, lw=1.4, zorder=2)

for yi, (g, rs, zn, v11, vsn, vsc, vlt, vge, is_vdr, role) in zip(yC, ag_reg):
    col = zone_col_map[zn]
    # Small secondary markers showing <50y (teal) and >=50y (red) stability
    axC.scatter(vlt, yi + 0.14, s=16, marker="o", facecolor=TEAL, edgecolor=NAVY, lw=0.45, zorder=3)
    axC.scatter(vge, yi - 0.14, s=16, marker="s", facecolor=RED,  edgecolor=NAVY, lw=0.45, zorder=3)
    # Main 11-donor marker
    axC.scatter(v11, yi, s=70 if is_vdr else 44, marker="*" if is_vdr else "D",
                facecolor=GOLD if is_vdr else col, edgecolor=NAVY, lw=0.75, zorder=5)
    if is_vdr:
        axC.text(v11 - 0.10, yi - 0.23, "ZF (#1 hit: \u2191VDR \u2192 \u2191T; \u226550y: +1.31)", ha="right", va="center",
                 fontsize=5.8, fontweight="bold", color=GOLD)
    elif v11 >= 0:
        axC.text(max(v11, vlt, vge) + 0.08, yi, f"{zn} ({role})", ha="left", va="center",
                 fontsize=5.7, color=NAVY, fontweight="bold" if zn == "ZR" else "normal")
    else:
        axC.text(0.08, yi, f"{zn} ({role})", ha="left", va="center",
                 fontsize=5.7, color=NAVY)

# Compact multi-donor enrichment summary ribbon at top of Panel C
yb_bar = 6.22
x_scale_left, x_scale_w = -0.58, 2.22
for frac, x0_f, zlab, zc in [(0.40, 0.00, "ZF: 4/10", RED),
                             (0.40, 0.40, "ZG: 4/10", ROSE),
                             (0.20, 0.80, "ZR: 2", DARKR)]:
    axC.add_patch(Rectangle((x_scale_left + x0_f * x_scale_w, yb_bar - 0.24),
                            frac * x_scale_w, 0.48, facecolor=zc, edgecolor="white", lw=0.8, zorder=3))
    axC.text(x_scale_left + (x0_f + frac / 2.0) * x_scale_w, yb_bar, zlab,
             ha="center", va="center", fontsize=5.6, fontweight="bold",
             color="white" if zc != ROSE else NAVY, zorder=4)
axC.text(x_scale_left, yb_bar + 0.34, "11-female AG2: 10/26 T vs 1/19 ins. (OR = 11.3, P = 0.014):",
         ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)

axC.set_yticks(yC, [f"$\\it{{{r[0]}}}$" for r in ag_reg], fontsize=7.6)
axC.get_yticklabels()[0].set_color(GOLD)
axC.get_yticklabels()[0].set_fontweight("bold")
axC.set_xlim(-0.62, 1.75)
axC.set_ylim(-0.65, 6.95)
axC.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
axC.set_xticklabels([f"{MINUS}0.5", "0.0", "+0.5", "+1.0", "+1.5"])
axC.set_xlabel("11F AG2 effect for T-increasing allele (log FC)", fontsize=7.2)
axC.set_title("Multi-donor AG2 replication (r = 0.96 vs 1F)", fontsize=8.5, fontweight="bold", color=NAVY, loc="left", pad=6)
axC.text(-0.22, 1.06, "c", transform=axC.transAxes, fontsize=11, fontweight="bold", color=NAVY)
legC_mini = [
    Line2D([], [], marker="D", color="none", markerfacecolor=RED,  markeredgecolor=NAVY, markersize=4.2, label="11F pool"),
    Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=3.8, label="<50y"),
    Line2D([], [], marker="s", color="none", markerfacecolor=RED,  markeredgecolor=NAVY, markersize=3.8, label="\u226550y"),
]
axC.legend(handles=legC_mini, loc="lower right", ncol=3, frameon=False, fontsize=5.4, handletextpad=0.2, columnspacing=0.45)

# =============================================================================
# PANEL D: Postmenopausal preservation of VDR & AG2 regulators vs PRLR/SULT2A1 decline
# =============================================================================
axD = fig.add_subplot(gs[1, 1])

# Plot each target in its matched active cortical zone across all 11 females (<50 vs >=50)
reg_specs = [
    ("VDR",     "ZF", "VDR\n(ZF)",     "Preserved\n(P=0.70)", True),
    ("PRLR",    "ZF", "PRLR\n(ZF)",    "P = 0.022*",          False),
    ("SOAT1",   "ZR", "SOAT1\n(ZR)",   "NS",                  False),
    ("GRAMD1B", "ZR", "GRAMD1B\n(ZR)", "NS",                  False),
    ("CYB5A",   "ZR", "CYB5A\n(ZR)",   "NS",                  False),
    ("SULT2A1", "ZR", "SULT2A1\n(ZR)", "P = 2.1\u00d710$^{-4}$", False),
]
rng = np.random.default_rng(11)

# Subtle warm vertical band behind VDR (x = 0)
axD.axvspan(-0.46, 0.46, facecolor="#FEF3C7", alpha=0.65, edgecolor="#F59E0B", lw=0.7, zorder=0)

for xi, (g, zn, xlbl, p_lbl, is_vdr) in enumerate(reg_specs):
    sub = ad_pb[(ad_pb["gene"] == g) & (ad_pb["zone"] == zn)]
    for grp, xoff, col in [("<50", -0.17, TEAL), (">=50", +0.17, RED)]:
        gdf = sub[sub["age_group"] == grp]
        vals = gdf["mean_expr"].values
        axD.plot([xi + xoff, xi + xoff], np.percentile(vals, [25, 75]), color=col, lw=1.5, alpha=0.65, zorder=2)
        axD.plot([xi + xoff - 0.09, xi + xoff + 0.09], [np.median(vals)]*2, color=NAVY, lw=1.8, zorder=4)
        jit = rng.uniform(-0.04, 0.04, size=len(gdf))
        for ji, (_, dr) in enumerate(gdf.iterrows()):
            mk = "o" if dr["assay"] == "snRNA" else "s"
            axD.scatter(xi + xoff + jit[ji], dr["mean_expr"], marker=mk, s=30,
                        facecolor=col, edgecolor=NAVY, lw=0.6, zorder=3)
    ymax = sub["mean_expr"].max()
    tcol = GOLD if is_vdr else (RED if "P =" in p_lbl else MUTED)
    axD.text(xi, ymax + 0.18, p_lbl, ha="center", va="bottom",
             fontsize=5.9, fontweight="bold" if (is_vdr or "P =" in p_lbl) else "normal", color=tcol)

axD.set_xticks(range(len(reg_specs)))
axD.set_xticklabels([f"$\\it{{{r[0]}}}$\n({r[1]})" for r in reg_specs], fontsize=6.7)
axD.get_xticklabels()[0].set_color(GOLD)
axD.get_xticklabels()[0].set_fontweight("bold")
axD.set_xlim(-0.55, len(reg_specs) - 0.45)
axD.set_ylim(-0.12, 5.05)
axD.set_ylabel("Donor mean expression (log1p CP10K)", fontsize=7.3)
axD.set_title("Postmenopausal expression of AG2 targets (n = 11)", fontsize=8.6, fontweight="bold", color=NAVY, loc="left", pad=6)
axD.text(-0.20, 1.06, "d", transform=axD.transAxes, fontsize=11, fontweight="bold", color=NAVY)
legD = [
    Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=5.0, label="<50 y (n = 5)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=RED,  markeredgecolor=NAVY, markersize=5.0, label="\u226550 y (n = 6)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=GREY, markeredgecolor=NAVY, markersize=4.6, label="snRNA"),
    Line2D([], [], marker="s", color="none", markerfacecolor=GREY, markeredgecolor=NAVY, markersize=4.6, label="scRNA"),
]
axD.legend(handles=legD, loc="upper left", bbox_to_anchor=(0.15, 1.01), ncol=2, frameon=False,
           fontsize=5.8, handletextpad=0.25, columnspacing=0.6)

save_standalone_and_a4(fig, OUT_DIR, "fig_adrenal_female_validation")
print("Wrote clean 2x2 fig_adrenal_female_validation.{pdf,png,svg}")
