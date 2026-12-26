#!/usr/bin/env python3
"""
Remade Supplementary Figure 5: Single-cell & AlphaGenome 2 Data Audit,
Tissue-Level Biosynthesis, Donor-Level QC, and MR Convergence.

Panels (all built strictly from original data tables):
  A. Remade HPC/Tissue_testorsterone.pdf: tissue-level female androgen &
     testosterone biosynthetic capacity across all 30 producing tissues,
     separating de novo / multi-step tissues from peripheral AKR1C3 tissues.
  B. Donor-level pseudobulk QC of Breast HR+ luminal AKR1C3 (snRNA & scRNA),
     exposing the single-donor outlier P22 (98.2% expressing, mean = 3.00)
     that drove the cell-level log2FC = -5.31 artifact.
  C. AlphaGenome 2 Negative-Control & Robustness Audit:
     (left) Mean |log FC| per tissue for testosterone vs insomnia (confirming
            no baseline inflation in the 1-donor adrenal pool);
     (right) Adrenal-cortex enrichment across 4 analytical sensitivity tests.
  D. MR <-> AlphaGenome 2 Convergence: cell-conditioned testosterone SNPs that
     overlap the MR instrument set (female bioavailable / total testosterone,
     1000G EUR r2 < 0.01, from 01_run_mr_ukb_and_finngen_validation.R), plotting
     MR |beta_exposure| vs AlphaGenome 2 |log FC|. (2026-12: previously used the
     r2 < 0.3 LD-correlated instrument set, which has been dropped.)

Outputs:
  - suppl_fig5_sc_ag2_qc_remade.pdf / .png / .svg
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import binomtest, fisher_exact, mannwhitneyu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
AG_DIR = os.path.join(BASE, "alphagenome_variant_gene_celltype")
MR_CACHE_DIR = os.environ.get("MR_CACHE_DIR", "./cache/mr_validation")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.0,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.labelsize": 7.1,
    "xtick.labelsize": 6.1,
    "ytick.labelsize": 6.1,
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
BLUE  = "#2B5C8F"
TEAL  = "#2E7D6B"
PLUM  = "#7E57A0"
AMBER = "#D97724"

TISSUE_CLEAN = {
    "AdrenalGland": "Adrenal gland",
    "BoneMarrow": "Bone marrow",
    "CerebralCortex": "Cerebral cortex",
    "EntericNervousSystem": "Enteric nerv. sys.",
    "FallopianTube": "Fallopian tube",
    "LargeIntestine": "Large intestine",
    "LymphNode": "Lymph node",
    "OralMucosa": "Oral mucosa",
    "ParathyroidGland": "Parathyroid",
    "SalivaryGland": "Salivary gland",
    "SmallIntestine": "Small intestine",
}
TISSUE_COL = {"AdrenalGland": RED, "Hypothalamus": TEAL, "Ovary": PLUM, "Breast": BLUE}

# =============================================================================
# LOAD DATA
# =============================================================================
hpc_t = pd.read_csv(os.path.join(BASE, "HPC/HPC_female_final_androgen_testo_proges_only_Tissue.csv"))
hpc_t["pct"] = hpc_t["Celltype_Expressing_Count"] / hpc_t["Celltype_Count"]

pb = pd.read_csv(os.path.join(OUT_DIR, "data_cache/pseudobulk_ovary_breast.csv"))
pb_br = pb[(pb["tissue"] == "Breast") & (pb["gene"] == "AKR1C3") & (pb["n_cells"] >= 10)].copy()
lmm = pd.read_csv(os.path.join(OUT_DIR, "data_cache/sc_lmer_results.tsv"), sep="\t")
lmm_br = lmm[(lmm["tissue"] == "Breast") & (lmm["gene"] == "AKR1C3")].copy()

MD_DIR = os.path.join(OUT_DIR, "data_cache/ag2_multidonor")
ccn = pd.read_csv(os.path.join(MD_DIR, "cc_nominated_gene_multidonor.csv"))
ccs = pd.read_csv(os.path.join(MD_DIR, "cc_variant_summary_multidonor.csv"))
pred = pd.read_csv(os.path.join(AG_DIR, "variant_gene_celltype_predictions.csv"))
cc_all = pd.read_csv(os.path.join(MD_DIR, "cc_scores_multidonor.csv"))
# MR instruments (r2 < 0.01) exported by scripts/mr/01_run_mr_ukb_and_finngen_validation.R
harm = pd.concat([
    pd.read_csv(os.path.join(MR_CACHE_DIR, f"univ_harm_{tag}.tsv"), sep="\t")
      .rename(columns={f"beta_{tag}": "beta.exposure"})[["SNP", "beta.exposure"]]
      .assign(exposure=lbl)
    for tag, lbl in [("BioT", "Bioavailable T (F)"), ("TotalT", "Total T (F)")]
], ignore_index=True).dropna(subset=["beta.exposure"])

# =============================================================================
# FIGURE LAYOUT (7.8 x 8.9 in)
# =============================================================================
fig = plt.figure(figsize=(7.8, 8.9), facecolor="white")

# Row 1: Panel A (remade tissue-level androgen biosynthesis)
axA = fig.add_axes([0.195, 0.680, 0.665, 0.240])

# Row 2: Panel B (left: Breast AKR1C3 donor QC) & Panel C1/C2 (right: AG2 QC + Robustness)
axB1 = fig.add_axes([0.085, 0.375, 0.135, 0.180])
axB2 = fig.add_axes([0.275, 0.375, 0.135, 0.180])
axC1 = fig.add_axes([0.520, 0.375, 0.165, 0.180])
axC2 = fig.add_axes([0.800, 0.375, 0.175, 0.180])

# Row 3: Panel D (MR <-> AlphaGenome 2 convergence)
axD  = fig.add_axes([0.115, 0.080, 0.840, 0.195])

# =============================================================================
# PANEL A: Tissue-level androgen & testosterone biosynthesis (30 female tissues)
# =============================================================================
HORMONE_ORDER = [
    "Androgens (from cholesterol)",
    "Testosterone (from cholesterol)",
    "Testosterone (from pregnenolone)",
    "Testosterone (from 17a-hydroxy-pregnenolone)",
    "Testosterone (from DHEA)",
    "Testosterone (from progesterone)",
    "Testosterone (from 17a-hydroxy-progesterone)",
    "Testosterone (from androstenediol)",
    "Testosterone (from androstenedione)",
]
HORMONE_SHORT = {
    "Androgens (from cholesterol)": "Androgens (de novo)",
    "Testosterone (from cholesterol)": "T (from cholesterol)",
    "Testosterone (from pregnenolone)": "T (from pregnenolone)",
    "Testosterone (from 17a-hydroxy-pregnenolone)": "T (from 17\u03b1-OH-preg.)",
    "Testosterone (from DHEA)": "T (from DHEA)",
    "Testosterone (from progesterone)": "T (from progesterone)",
    "Testosterone (from 17a-hydroxy-progesterone)": "T (from 17\u03b1-OH-prog.)",
    "Testosterone (from androstenediol)": "T (from androstenediol)",
    "Testosterone (from androstenedione)": "T (from androstenedione)",
}

# Multi-step tissues first, then peripheral single-step sorted by Strength_Max
multi_t = ["Ovary", "AdrenalGland", "Kidney", "SmallIntestine", "LargeIntestine"]
periph_t = (hpc_t[~hpc_t["tissue"].isin(multi_t)]
            .groupby("tissue")["Strength_Max"].max()
            .sort_values(ascending=False).index.tolist())
t_order_A = multi_t + periph_t
xmapA = {t: i for i, t in enumerate(t_order_A)}
ymapA = {h: i for i, h in enumerate(HORMONE_ORDER)}

cmap_hpc = LinearSegmentedColormap.from_list("hpc_rose", ["#FDE8D7", "#E67E66", "#C83E4D", "#6C1D45", "#2B1033"])
axA.axvline(len(multi_t) - 0.5, color=NAVY, lw=0.8, ls="--", zorder=1)
axA.axhline(len(HORMONE_ORDER) - 1.5, color=GREY, lw=0.55, ls=":", zorder=1)

xs, ys, ss, cs = [], [], [], []
for _, r in hpc_t.iterrows():
    if r["tissue"] in xmapA and r["hormone_display"] in ymapA:
        xs.append(xmapA[r["tissue"]])
        ys.append(ymapA[r["hormone_display"]])
        ss.append(12 + 150 * min(r["pct"], 0.65))
        cs.append(r["Strength_Max"])

scA = axA.scatter(xs, ys, s=ss, c=cs, cmap=cmap_hpc, vmin=0.3, vmax=3.3,
                  edgecolor=NAVY, lw=0.35, zorder=3)
axA.set_xticks(range(len(t_order_A)))
axA.set_xticklabels([TISSUE_CLEAN.get(t, t) for t in t_order_A], rotation=48, ha="right", fontsize=5.5)
for lbl, t in zip(axA.get_xticklabels(), t_order_A):
    if t in ("Ovary", "AdrenalGland"):
        lbl.set_color(RED); lbl.set_fontweight("bold")
axA.set_yticks(range(len(HORMONE_ORDER)))
axA.set_yticklabels([HORMONE_SHORT[h] for h in HORMONE_ORDER], fontsize=5.8)
axA.set_xlim(-0.65, len(t_order_A) - 0.35)
axA.set_ylim(len(HORMONE_ORDER) - 0.4, -0.7)

trAx = axA.get_xaxis_transform()
axA.plot([-0.35, len(multi_t) - 0.65], [1.015, 1.015], transform=trAx, color=PLUM, lw=1.4, clip_on=False)
axA.text((len(multi_t) - 1) / 2, 1.032, "De novo /\nmulti-step", transform=trAx,
         ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PLUM, linespacing=1.0)
axA.plot([len(multi_t) - 0.35, len(t_order_A) - 0.65], [1.015, 1.015], transform=trAx, color=SLATE, lw=1.4, clip_on=False)
axA.text(len(multi_t) + (len(periph_t) - 1) / 2, 1.032, "Peripheral single-step conversion (AKR1C3)",
         transform=trAx, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=SLATE)

caxA = fig.add_axes([0.880, 0.790, 0.013, 0.120])
cbA = fig.colorbar(scA, cax=caxA)
cbA.outline.set_linewidth(0.45); cbA.ax.tick_params(labelsize=5.5, length=2)
cbA.set_label("Max strength", fontsize=5.8, labelpad=2)

szA_h = [Line2D([], [], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor=NAVY,
                markeredgewidth=0.4, markersize=np.sqrt(12 + 150 * f) * 0.70, label=f"{int(f*100)}%")
         for f in (0.10, 0.30, 0.60)]
leg_szA = fig.legend(handles=szA_h, title="% cell types\nproducing", title_fontsize=5.6,
                     loc="upper left", bbox_to_anchor=(0.870, 0.768), frameon=False,
                     fontsize=5.5, handletextpad=0.35, labelspacing=0.55)
leg_szA._legend_box.align = "left"

# =============================================================================
# PANEL B: Breast HR+ luminal AKR1C3 Donor-Level lmer QC (snRNA & scRNA)
# =============================================================================
rng = np.random.default_rng(7)
MINUS = "\u2212"
for axB, assay_name, subtitle in [(axB1, "snRNA", "snRNA (10 vs 5 donors)"),
                                  (axB2, "scRNA", "scRNA (99 vs 27 donors)")]:
    sub = pb_br[pb_br["assay"] == assay_name].copy()
    lt = sub[sub["menopause"] == "<50"]
    ge = sub[sub["menopause"] == ">=50"]
    lr_all = lmm_br[(lmm_br["assay"] == assay_name) & (lmm_br["note"] == "all_donors")].iloc[0]

    for xi, (df_g, col) in enumerate([(lt, TEAL), (ge, RED)]):
        vals = df_g["mean_expr"].values
        med = np.median(vals)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        axB.scatter(xi + jit, vals, s=16 if assay_name == "snRNA" else 8,
                    facecolor=col, edgecolor=NAVY if assay_name == "snRNA" else "none",
                    lw=0.45, alpha=0.85 if assay_name == "snRNA" else 0.55, zorder=3)
        axB.plot([xi - 0.24, xi + 0.24], [med, med], color=NAVY, lw=1.6, zorder=4)

    if assay_name == "snRNA":
        lr_ex = lmm_br[(lmm_br["assay"] == "snRNA") & (lmm_br["note"] == "excl_P22")].iloc[0]
        p22 = lt.sort_values("mean_expr", ascending=False).iloc[0]
        axB.annotate("Outlier P22\n(mean=3.00;\n98% of 3,104)",
                     xy=(0.04, p22["mean_expr"]), xytext=(0.35, 2.40),
                     fontsize=5.0, color=RED, fontweight="bold", ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", color=RED, lw=0.75))
        axB.set_ylim(-0.15, 3.35)
        axB.set_ylabel("Donor mean $\\it{AKR1C3}$\n(log-norm. expr.)", labelpad=2)
        axB.text(0.5, 0.50,
                 f"lmer (all): \u03b2={MINUS}{abs(lr_all.beta_ge50_vs_lt50):.2f}, $P$={lr_all.p_value:.2f}\n(donor ICC={lr_all.icc:.2f})\n"
                 f"Excl. P22: \u03b2=+{lr_ex.beta_ge50_vs_lt50:.2f}, $P$={lr_ex.p_value:.3f}",
                 transform=axB.transAxes, ha="center", va="top", fontsize=4.8,
                 color=NAVY, linespacing=1.18)
    else:
        axB.set_ylim(-0.02, 0.43)
        axB.text(0.5, 0.94,
                 f"lmer: \u03b2=+{lr_all.beta_ge50_vs_lt50:.2f} (SE {lr_all.se:.2f})\n$P$={lr_all.p_value:.2f}, df={int(lr_all.df)} (NS)",
                 transform=axB.transAxes, ha="center", va="top", fontsize=5.0,
                 color=NAVY, linespacing=1.18)

    axB.set_xticks([0, 1])
    axB.set_xticklabels(["<50 y", "\u226550 y"], fontsize=6.2)
    axB.set_xlim(-0.45, 1.45)
    axB.set_title(subtitle, fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=4)

# =============================================================================
# PANEL C1: AG2 Negative-Control Check (mean |LFC| across tissues by trait)
# =============================================================================
ccn["abs_raw"] = ccn["raw_score"].abs()
ccn["grp"] = np.where(ccn["source"].str.contains("testosterone"), "testosterone", "insomnia")
t_means = ccn.groupby(["tissue", "grp"])["abs_raw"].mean().unstack()
t_order_C1 = ["AdrenalGland", "Breast", "Ovary", "Hypothalamus"]
t_means = t_means.loc[t_order_C1]

yC1 = np.arange(len(t_order_C1))
bh = 0.35
axC1.barh(yC1 - bh / 2, t_means["testosterone"], height=bh, color=RED, edgecolor=NAVY, lw=0.45, label="Testosterone SNPs")
axC1.barh(yC1 + bh / 2, t_means["insomnia"], height=bh, color=GREY, edgecolor=NAVY, lw=0.45, label="Insomnia SNPs")
for i, t in enumerate(t_order_C1):
    vt, vi = t_means.loc[t, "testosterone"], t_means.loc[t, "insomnia"]
    axC1.text(vt + 0.002, i - bh / 2, f"{vt:.3f}", va="center", ha="left", fontsize=5.3, color=NAVY,
              fontweight="bold" if t == "AdrenalGland" else "normal")
    axC1.text(vi + 0.002, i + bh / 2, f"{vi:.3f}", va="center", ha="left", fontsize=5.3, color=SLATE)
axC1.set_yticks(yC1, [TISSUE_CLEAN.get(t, t) for t in t_order_C1], fontsize=5.9)
axC1.set_ylim(len(t_order_C1) - 0.4, -0.6)
axC1.set_xlim(0, 0.155)
axC1.set_xticks([0.00, 0.05, 0.10, 0.15])
axC1.set_xlabel("Mean |log FC| across pools (11F adrenal)", labelpad=2)
axC1.set_title("No adrenal baseline inflation\n(insomnia = negative control)",
               fontsize=6.5, fontweight="bold", color=NAVY, loc="left", pad=4, linespacing=1.12)
axC1.legend(loc="center right", bbox_to_anchor=(1.02, 0.40), frameon=False,
            fontsize=5.1, handlelength=0.9, handletextpad=0.25)

# =============================================================================
# PANEL C2: AG2 Sensitivity Analysis (4 robustness checks)
# =============================================================================
top_p = pred.sort_values("max_abs", ascending=False).drop_duplicates("rsid")
ccs_m = ccs.merge(top_p[["rsid", "max_abs"]].rename(columns={"max_abs": "tissue_lfc"}), on="rsid", how="left")

# 1. Primary (all 45)
t_all_s = ccs_m[ccs_m.grp == "testosterone"]; i_all_s = ccs_m[ccs_m.grp == "insomnia"]
k1t, n1t, k1i, n1i = int(t_all_s.adrenal_cortex.sum()), len(t_all_s), int(i_all_s.adrenal_cortex.sum()), len(i_all_s)
p1 = fisher_exact([[k1t, n1t - k1t], [k1i, n1i - k1i]]).pvalue

# 2. Matched top-19 by tissue LFC
t19 = t_all_s.sort_values("tissue_lfc", ascending=False).head(19)
k2t, n2t, k2i, n2i = int(t19.adrenal_cortex.sum()), 19, k1i, n1i
p2 = fisher_exact([[k2t, n2t - k2t], [k2i, n2i - k2i]]).pvalue

# 3. Gene-deduplicated
gd = ccs_m.sort_values("raw_score", key=lambda s: s.abs(), ascending=False).drop_duplicates(["grp", "nominated_gene"])
gt, gi = gd[gd.grp == "testosterone"], gd[gd.grp == "insomnia"]
k3t, n3t, k3i, n3i = int(gt.adrenal_cortex.sum()), len(gt), int(gi.adrenal_cortex.sum()), len(gi)
p3 = fisher_exact([[k3t, n3t - k3t], [k3i, n3i - k3i]]).pvalue

# 4. Unconstrained CC-best protein-coding gene
cc_pc = cc_all[cc_all["gene_type"] == "protein_coding"].copy()
cc_pc["abs_s"] = cc_pc["raw_score"].abs()
best_cc = cc_pc.sort_values("abs_s", ascending=False).drop_duplicates("rsid")
cmp = ccs_m[["rsid", "grp"]].merge(best_cc[["rsid", "cell_type"]], on="rsid")
cmp["ac"] = cmp["cell_type"].str.startswith("adrenal_cortex")
ct4, ci4 = cmp[cmp.grp == "testosterone"], cmp[cmp.grp == "insomnia"]
k4t, n4t, k4i, n4i = int(ct4.ac.sum()), len(ct4), int(ci4.ac.sum()), len(ci4)
p4 = fisher_exact([[k4t, n4t - k4t], [k4i, n4i - k4i]]).pvalue

sens_items = [
    ("Primary (all 45)", 100 * k1t / n1t, 100 * k1i / n1i, f"{k1t}/{n1t} vs {k1i}/{n1i}\n$P$={p1:.3f}"),
    ("Matched top-19 LFC", 100 * k2t / n2t, 100 * k2i / n2i, f"{k2t}/{n2t} vs {k2i}/{n2i}\n$P$={p2:.3f}"),
    ("Gene-deduplicated", 100 * k3t / n3t, 100 * k3i / n3i, f"{k3t}/{n3t} vs {k3i}/{n3i}\n$P$={p3:.3f}"),
    ("Unconstrained gene", 100 * k4t / n4t, 100 * k4i / n4i, f"{k4t}/{n4t} vs {k4i}/{n4i}\n$P$={p4:.3f}"),
]
yC2 = np.arange(len(sens_items))
axC2.axvline(8.0, color=NAVY, lw=0.7, ls="--", zorder=1)
for i, (lbl, pt, pi, txt) in enumerate(sens_items):
    axC2.barh(i - bh / 2, pt, height=bh, color=RED, edgecolor=NAVY, lw=0.45, zorder=2)
    axC2.barh(i + bh / 2, pi, height=bh, color=GREY, edgecolor=NAVY, lw=0.45, zorder=2)
    axC2.text(pt + 2.0, i, txt, va="center", ha="left", fontsize=5.1, color=NAVY, linespacing=1.05)

axC2.set_yticks(yC2, [s[0] for s in sens_items], fontsize=5.8)
axC2.set_ylim(len(sens_items) - 0.4, -0.6)
axC2.set_xlim(0, 92)
axC2.set_xticks([0, 20, 40, 60])
axC2.set_xlabel("Top cell type = adrenal cortex (%)", labelpad=2)
axC2.set_title("Adrenal enrichment robustness\n(Fisher exact test vs insomnia)",
               fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=4, linespacing=1.12)

# =============================================================================
# PANEL D: MR <-> AlphaGenome 2 Convergence (testosterone SNPs in the MR instrument set)
# =============================================================================
# Take max |beta.exposure| across Total T & Bioavailable T instruments (r2 < 0.01) for each overlapping SNP
mr_t = harm.copy()
mr_t["abs_bx"] = mr_t["beta.exposure"].abs()
mr_best = mr_t.sort_values("abs_bx", ascending=False).drop_duplicates("SNP")[["SNP", "abs_bx", "exposure"]]

t_cc = ccs[ccs["grp"] == "testosterone"].copy()
t_cc["abs_lfc"] = t_cc["raw_score"].abs()
ov = t_cc.merge(mr_best, left_on="rsid", right_on="SNP", how="inner")

axD.grid(color="#F1F5F9", lw=0.5, zorder=0)
axD.axhline(0.10, color=GREY, lw=0.65, ls="--", zorder=1)

# Highlight curated steroid/endocrine + OPRL1 pathway genes vs other MR-overlapping SNPs
PATHWAY_GENES_D = {
    "VDR", "PRLR", "GRAMD1B", "FGF9", "NR2F6", "CYP3A7", "OPRL1",
    "SOAT1", "ADCY6", "SLC22A11", "AKR1C2", "AKR1D1", "CYB5A"
}
ov["is_pathway"] = ov["nominated_gene"].isin(PATHWAY_GENES_D)

for _, r in ov.iterrows():
    col = TISSUE_COL[r["tissue"]]
    mk = "o" if r["adrenal_cortex"] else "s"
    if r["is_pathway"]:
        axD.scatter(r["abs_bx"], r["abs_lfc"], marker=mk, s=40 if r["adrenal_cortex"] else 32,
                    facecolor=col, edgecolor=NAVY, lw=0.7, zorder=4)
    else:
        axD.scatter(r["abs_bx"], r["abs_lfc"], marker=mk, s=22,
                    facecolor=col, edgecolor=SLATE, lw=0.4, alpha=0.35, zorder=2)

# Curated non-overlapping pathway gene labels placed in guaranteed open data-space slots
DATA_LABELS = {
    ("VDR",     "rs117913411"): (0.052, 1.67,   "left",  False),
    ("GRAMD1B", "rs75848431"):  (0.036, 0.78,   "left",  False),
    ("FGF9",    "rs9506725"):   (0.056, 0.45,   "left",  False),
    ("NR2F6",   "rs202200760"): (0.072, 0.24,   "left",  True),
    ("CYP3A7",  "rs45446698"):  (0.156, 0.152,  "right", False),
    ("SOAT1",   "rs2152318"):   (0.002, 0.72,   "left",  True),
    ("OPRL1",   "rs8126001"):   (0.002, 0.31,   "left",  True),
    ("ADCY6",   "rs35801460"):  (0.002, 0.068,  "left",  True),
    ("FGF9",    "rs9552597"):   (0.002, 0.029,  "left",  True),
    ("AKR1C2",  "rs36032941"):  (0.070, 0.058,  "left",  True),
    ("AKR1D1",  "rs1872930"):   (0.070, 0.027,  "left",  True),
    ("CYB5A",   "rs9319895"):   (0.028, 0.0096, "left",  False),
}
for _, r in ov[ov["is_pathway"]].sort_values("abs_lfc", ascending=False).iterrows():
    key = (r["nominated_gene"], r["rsid"])
    if key in DATA_LABELS:
        tx, ty, ha, use_arr = DATA_LABELS[key]
        kw = dict(arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=2)) if use_arr else {}
        axD.annotate(f"$\\it{{{r.nominated_gene}}}$ ({r.rsid})", xy=(r["abs_bx"], r["abs_lfc"]),
                     xytext=(tx, ty), textcoords="data",
                     ha=ha, va="center", fontsize=5.2,
                     color=RED if r["adrenal_cortex"] else NAVY,
                     fontweight="bold" if r["adrenal_cortex"] else "normal", **kw)

axD.set_yscale("log")
axD.set_xlim(0.0, ov["abs_bx"].max() * 1.12)
axD.set_ylim(0.007, 2.6)
axD.set_yticks([0.01, 0.05, 0.1, 0.5, 1.0])
axD.set_yticklabels(["0.01", "0.05", "0.10", "0.50", "1.00"])
axD.set_xlabel("Mendelian randomisation instrument effect on female testosterone (|$\u03b2_{\\mathrm{exposure}}$|, SD)", labelpad=3)
axD.set_ylabel("AlphaGenome 2 top\ncell-type |log FC| (log scale)", labelpad=3)
axD.set_title(f"MR \u2194 AlphaGenome 2 convergence ({len(ov)}/{len(t_cc)} testosterone SNPs in MR instrument set, $r^2$ < 0.01; steroid/endocrine & $\\it{{OPRL1}}$ loci highlighted)",
              fontsize=6.9, fontweight="bold", color=NAVY, loc="left", pad=5)

legD_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.55, markersize=5.0, label="Adrenal cortex (solid = pathway)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=BLUE, markeredgecolor=NAVY,
           markeredgewidth=0.55, markersize=4.6, label="Breast (solid = pathway)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=PLUM, markeredgecolor=NAVY,
           markeredgewidth=0.55, markersize=4.6, label="Ovary (solid = pathway)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor=SLATE,
           alpha=0.35, markersize=4.2, label="Other MR-overlapping loci (faded)"),
]
axD.legend(handles=legD_h, loc="lower right", ncol=2, frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.95, fontsize=5.35, handletextpad=0.25, columnspacing=0.7)

# ---- Bold panel letters (clean, zero global banner!) ------------------------
for tag, (xf, yf) in [("A", (0.015, 0.975)), ("B", (0.015, 0.595)),
                      ("C", (0.445, 0.595)), ("D", (0.015, 0.305))]:
    fig.text(xf, yf, tag, fontsize=11.5, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.048, 0.593, "Breast HR+ luminal $\\it{AKR1C3}$ donor QC",
         fontsize=7.1, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "suppl_fig5_sc_ag2_qc_remade")
