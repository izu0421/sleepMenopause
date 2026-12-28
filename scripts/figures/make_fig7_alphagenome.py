#!/usr/bin/env python3
"""
Remade Figure 7 (Pathway-Focused Edition):
AlphaGenome 2 cell-type-conditioned variant-to-gene mapping focused on
testosterone/steroidogenic, endocrine HPA-HPG, and sleep/arousal/RLS pathways
across 50 female Hormone Cell Atlas cell types.

Inputs (original data):
  - alphagenome_variant_gene_celltype/cc_nominated_gene.csv
  - alphagenome_variant_gene_celltype/cc_variant_summary.csv

Key design choices:
  1. Panel A1 retains the UNBIASED full-set adrenal-cortex enrichment test
     (n = 45: 12/26 testosterone vs 2/19 insomnia, Fisher OR = 7.3, P = 0.021)
     so statistical inference is strictly non-cherry-picked.
  2. Panel A2 shows the lineage double dissociation across the 20 curated
     pathway loci: steroid/endocrine loci (n = 13) concentrate in adrenal
     cortex (54% vs 0%, Fisher P = 0.045), whereas sleep/RLS loci (n = 7)
     concentrate in hypothalamus (43% [3/6 insomnia = 50%] vs 0%, P = 0.031).
  3. Panel B shows all 20 curated testosterone + sleep/RLS pathway variants
     grouped cleanly into 3 mechanistic modules (Endocrine/HPA-HPG, Steroid/
     androgen biosynthesis & metabolism, Sleep/arousal/RLS incl. T-GWAS bridge
     OPRL1), stripping unrelated background loci.
  4. Panel C renders the 20 pathway loci across all 50 biologically ordered
     female atlas cell types with module brackets and highlighted Adrenal
     cortex (4 zones) & Hypothalamus glia/neuron blocks.

Outputs:
  - fig7_alphagenome_remade.pdf / .png / .svg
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
from matplotlib.patches import Rectangle
from scipy.stats import binomtest, fisher_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
AG_DIR = os.path.join(BASE, "remade_figures/data_cache/ag2_multidonor")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.2,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY   = "#18181B"
SLATE  = "#4B5563"
MUTED  = "#88898A"
GREY   = "#CFCFD0"
LIGHT  = "#E5E7EB"
BAND   = "#F5F6F7"
RED    = "#DC262F"
ROSE   = "#F6B4B8"
BLUE   = "#16A9E8"
BLUE_D = "#0277BD"
TEAL   = "#16A9E8"
PLUM   = "#7C3AED"
AMBER  = "#7C3AED"
MINUS  = "\u2212"

TISSUE_COL = {
    "AdrenalGland": RED,
    "Hypothalamus": BLUE,
    "Ovary": PLUM,
    "Breast": MUTED,
}
TISSUE_LABEL = {
    "AdrenalGland": "Adrenal gland",
    "Hypothalamus": "Hypothalamus",
    "Ovary": "Ovary",
    "Breast": "Breast",
}

# Curated 20 testosterone + sleep/RLS pathway loci (rsid -> (module_id, module_label, short_role))
# Module 0: Endocrine / nuclear-receptor / HPA-HPG axis (6)
# Module 1: Steroid / androgen biosynthesis, transport & metabolism (7)
# Module 2: Sleep, arousal & restless legs syndrome (7: 1 T-GWAS bridge + 6 insomnia)
CURATED_PATHWAY = {
    "rs117913411": (0, "Endocrine / HPA\u2013HPG", "Vit. D nuclear rec."),
    "rs112694713": (0, "Endocrine / HPA\u2013HPG", "Prolactin receptor"),
    "rs9506725":   (0, "Endocrine / HPA\u2013HPG", "Steroid lineage FGF"),
    "rs202200760": (0, "Endocrine / HPA\u2013HPG", "Orphan nuclear rec."),
    "rs35801460":  (0, "Endocrine / HPA\u2013HPG", "ACTH/LH cAMP cyclase"),
    "rs9552597":   (0, "Endocrine / HPA\u2013HPG", "Steroid lineage FGF"),
    "rs75848431":  (1, "Steroid / androgen",       "Aster-B chol. import"),
    "rs45446698":  (1, "Steroid / androgen",       "Androgen hydroxylase"),
    "rs2152318":   (1, "Steroid / androgen",       "ACAT1 chol. esterif."),
    "rs35008345":  (1, "Steroid / androgen",       "OAT4 DHEA-S transp."),
    "rs36032941":  (1, "Steroid / androgen",       "3\u03b1-HSD (AKR1C2/3)"),
    "rs1872930":   (1, "Steroid / androgen",       "5\u03b2-red. clearance"),
    "rs9319895":   (1, "Steroid / androgen",       "17,20-lyase cofactor"),
    "rs8126001":   (2, "Sleep / arousal / RLS",    "Orexin/arousal (T-GWAS)"),
    "rs3774751":   (2, "Sleep / arousal / RLS",    "Neural axon guidance"),
    "rs4592425":   (2, "Sleep / arousal / RLS",    "M1 REM/arousal rec."),
    "rs12927162":  (2, "Sleep / arousal / RLS",    "RLS & insomnia locus"),
    "rs118166957": (2, "Sleep / arousal / RLS",    "RLS synaptic PTP"),
    "rs67501351":  (2, "Sleep / arousal / RLS",    "Habenular arousal GPCR"),
    "rs429358":    (2, "Sleep / arousal / RLS",    "Sleep fragm. / lipid"),
}
MOD_COLS = {0: RED, 1: PLUM, 2: BLUE_D}
MOD_NAMES = {
    0: "Endocrine /\nHPA\u2013HPG (n=6)",
    1: "Steroid &\nandrogen (n=7)",
    2: "Sleep, arousal\n& RLS (n=7)",
}

# Biologically meaningful ordering of all 50 pools (Adrenal -> Hypothalamus -> Ovary -> Breast)
BIO_COL_ORDER = [
    ("AdrenalGland", "adrenal_cortex_zona_fasciculata"),
    ("AdrenalGland", "adrenal_cortex_zona_reticularis"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell"),
    ("AdrenalGland", "adrenal_capsule_progenitor"),
    ("AdrenalGland", "adrenal_medulla_chromaffin_cell"),
    ("AdrenalGland", "endothelial_cell"),
    ("AdrenalGland", "fibroblast"),
    ("AdrenalGland", "macrophage"),
    ("Hypothalamus", "microglia"),
    ("Hypothalamus", "oligodendrocyte_precursor_cell"),
    ("Hypothalamus", "astrocyte"),
    ("Hypothalamus", "oligodendrocyte"),
    ("Hypothalamus", "ependymal_cell"),
    ("Hypothalamus", "anterior_GABAergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_Glutamatergic_neuron"),
    ("Hypothalamus", "middle_Glutamatergic_neuron"),
    ("Hypothalamus", "posterior_Glutamatergic_neuron"),
    ("Hypothalamus", "anterior_Cholinergic_neuron"),
    ("Hypothalamus", "macrophage"),
    ("Hypothalamus", "endothelial_cell"),
    ("Ovary", "theca_interna"),
    ("Ovary", "theca_stroma_cell"),
    ("Ovary", "granulosa_cell"),
    ("Ovary", "endothelial_cell_venous"),
    ("Ovary", "endothelial_cell_lymphatic"),
    ("Ovary", "vascular_smooth_muscle_cell"),
    ("Ovary", "t_cell"),
    ("Ovary", "natural_killer_cell"),
    ("Ovary", "dendritic_cell"),
    ("Ovary", "macrophage"),
    ("Ovary", "monocyte"),
    ("Breast", "luminal_cell_hormone_responsive"),
    ("Breast", "progenitor_secretory_luminal_cell"),
    ("Breast", "basal_myoepithelial_cell"),
    ("Breast", "adipocyte"),
    ("Breast", "fibroblast"),
    ("Breast", "endothelial_cell"),
    ("Breast", "endothelial_cell_lymphatic"),
    ("Breast", "pericyte"),
    ("Breast", "precyte_vascular_smooth_muscle_cell"),
    ("Breast", "vascular_smooth_muscle_cell"),
    ("Breast", "mast_cell"),
    ("Breast", "macrophage"),
    ("Breast", "dendritic_cell"),
    ("Breast", "natural_killer_cell"),
    ("Breast", "t_cell"),
    ("Breast", "b_cell"),
    ("Breast", "plasma_cell"),
]

PRETTY_CT = {
    "adrenal_cortex_zona_fasciculata": "Zona fasciculata",
    "adrenal_cortex_zona_reticularis": "Zona reticularis",
    "adrenal_cortex_zona_glomerulosa": "Zona glomerulosa",
    "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell": "ZG (aldosterone-prod.)",
    "adrenal_capsule_progenitor": "Capsule progenitor",
    "adrenal_medulla_chromaffin_cell": "Chromaffin cell",
    "luminal_cell_hormone_responsive": "Luminal (HR+)",
    "progenitor_secretory_luminal_cell": "Luminal progenitor",
    "basal_myoepithelial_cell": "Basal myoepithelial",
    "precyte_vascular_smooth_muscle_cell": "Pericyte / VSMC",
    "vascular_smooth_muscle_cell": "Vascular smooth muscle",
    "endothelial_cell": "Endothelial",
    "endothelial_cell_lymphatic": "Lymphatic endothelial",
    "endothelial_cell_venous": "Venous endothelial",
    "oligodendrocyte_precursor_cell": "OPC",
    "anterior_Cholinergic_neuron": "Anterior cholinergic",
    "anterior_GABAergic_neuron": "Anterior GABA neuron",
    "middle_GABAergic_neuron": "Middle GABA neuron",
    "middle_GABAergic_Glutamatergic_neuron": "Middle GABA/Glut",
    "middle_Glutamatergic_neuron": "Middle Glut neuron",
    "posterior_Glutamatergic_neuron": "Posterior Glut neuron",
    "theca_interna": "Theca interna",
    "theca_stroma_cell": "Theca stroma",
    "granulosa_cell": "Granulosa",
    "t_cell": "T cell",
    "b_cell": "B cell",
    "natural_killer_cell": "NK cell",
    "mast_cell": "Mast cell",
    "plasma_cell": "Plasma cell",
    "dendritic_cell": "Dendritic cell",
    "ependymal_cell": "Ependymal",
    "macrophage": "Macrophage",
    "monocyte": "Monocyte",
    "fibroblast": "Fibroblast",
    "adipocyte": "Adipocyte",
    "pericyte": "Pericyte",
    "astrocyte": "Astrocyte",
    "microglia": "Microglia",
    "oligodendrocyte": "Oligodendrocyte",
}

def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"$P$ = {m}\u00d710$^{{{int(e)}}}$"
    if p < 0.01:
        return f"$P$ = {p:.3f}"
    return f"$P$ = {p:.2f}"

# =============================================================================
# LOAD DATA
# =============================================================================
ccn = pd.read_csv(os.path.join(AG_DIR, "cc_nominated_gene_multidonor.csv"))
top = pd.read_csv(os.path.join(AG_DIR, "cc_variant_summary_multidonor.csv"))
top["abs_score"] = top["raw_score"].abs()

pools = ccn.drop_duplicates(["tissue", "cell_type"])
assert len(pools) == len(BIO_COL_ORDER), f"Pool count mismatch: {len(pools)} vs {len(BIO_COL_ORDER)}"
p0 = float(pools["cell_type"].str.startswith("adrenal_cortex").mean())  # 4/50 = 0.08

# Filter to the 20 curated pathway loci
cur = top[top["rsid"].isin(CURATED_PATHWAY)].copy()
cur["mod_id"]    = [CURATED_PATHWAY[r][0] for r in cur["rsid"]]
cur["mod_label"] = [CURATED_PATHWAY[r][1] for r in cur["rsid"]]
cur["role"]      = [CURATED_PATHWAY[r][2] for r in cur["rsid"]]

# Deterministic ordering within each module: adrenal_cortex / hypothalamus first, then |log FC|
def mod_row_key(r):
    if r["mod_id"] in (0, 1):
        pri = 0 if r["adrenal_cortex"] else (1 if r["tissue"] == "Ovary" else 2)
    else:
        pri = 0 if r["tissue"] == "Hypothalamus" else (1 if r["grp"] == "testosterone" else 2)
    return (r["mod_id"], pri, -r["abs_score"])

cur["_ord"] = cur.apply(mod_row_key, axis=1)
cur = cur.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
assert len(cur) == 20, f"Expected 20 curated loci, got {len(cur)}"

# =============================================================================
# FIGURE LAYOUT (7.9 x 9.3 in)
# =============================================================================
fig = plt.figure(figsize=(7.9, 8.85), facecolor="white")

# Panel A split into A1 (unbiased full-set enrichment) and A2 (pathway double dissociation)
axA1 = fig.add_axes([0.130, 0.800, 0.235, 0.138])
axA2 = fig.add_axes([0.130, 0.640, 0.235, 0.092])

# Panel B: lollipop of all 20 curated pathway loci grouped by biological module
axB  = fig.add_axes([0.558, 0.625, 0.418, 0.330])

# Panel C: full-width biologically structured heatmap of the 20 pathway loci
axC  = fig.add_axes([0.235, 0.140, 0.665, 0.385])

# =============================================================================
# PANEL A1: Unbiased full-set adrenal-cortex enrichment (all 45 variants)
# =============================================================================
rows_A1 = []
for g, lab in [("testosterone", "Testosterone\n(all 26)"), ("insomnia", "Insomnia\n(all 19)")]:
    t = top[top["grp"] == g]
    k = int(t["adrenal_cortex"].sum())
    N = len(t)
    pv = binomtest(k, N, p0, alternative="greater").pvalue
    rows_A1.append((lab, k, N, 100.0 * k / N, pv))

yA1 = np.array([1.0, 0.0])
# Segment the 12/26 Testosterone bar by exact cortical zone: 6 ZR (23.1%), 3 ZF (11.5%), 3 ZG (11.5%)
t_test = top[top["grp"] == "testosterone"]
n_t = len(t_test)
k_zr = int((t_test["cell_type"] == "adrenal_cortex_zona_reticularis").sum())
k_zf = int((t_test["cell_type"] == "adrenal_cortex_zona_fasciculata").sum())
k_zg = int(t_test["cell_type"].str.startswith("adrenal_cortex_zona_glomerulosa").sum())

# Draw Testosterone stacked zone bar at y=1.0
left_t = 0.0
for kz, zc, zlab in [(k_zr, "#991B1B", "ZR"), (k_zf, RED, "ZF"), (k_zg, "#F6B4B8", "ZG")]:
    w = 100.0 * kz / n_t
    axA1.barh(1.0, w, left=left_t, height=0.54, color=zc, edgecolor="white", lw=0.6, zorder=2)
    if w >= 6.0:
        axA1.text(left_t + w / 2.0, 1.0, f"{zlab}\n{kz}", va="center", ha="center",
                  fontsize=4.7, fontweight="bold", color="white" if zc != "#F6B4B8" else NAVY, linespacing=1.0)
    left_t += w
# Clean outer frame around the stacked testosterone bar
axA1.barh(1.0, left_t, height=0.54, facecolor="none", edgecolor=NAVY, lw=0.55, zorder=3)
_, k_t, N_t, pct_t, pv_t = rows_A1[0]
axA1.text(pct_t + 2.0, 1.0, f"{k_t}/{N_t} ({pct_t:.0f}%)\n{fmt_p(pv_t)}",
          va="center", ha="left", fontsize=5.8, color=NAVY, linespacing=1.12)

# Draw Insomnia bar at y=0.0 (place text clearly right of the 8% chance line)
_, k_i, N_i, pct_i, pv_i = rows_A1[1]
axA1.barh(0.0, pct_i, height=0.54, color=GREY, edgecolor=NAVY, lw=0.55, zorder=2)
axA1.text(max(pct_i + 2.0, 10.5), 0.0, f"{k_i}/{N_i} ({pct_i:.0f}%, 0 ZR)\n{fmt_p(pv_i)}",
          va="center", ha="left", fontsize=5.8, color=SLATE, linespacing=1.12)

axA1.axvline(100 * p0, color=NAVY, ls="--", lw=0.75, zorder=3)
axA1.text(100 * p0 + 1.5, -0.49, f"Chance ({100*p0:.0f}%)", ha="left", va="bottom",
          fontsize=5.5, color=NAVY, style="italic")

axA1.set_yticks(yA1, [r[0] for r in rows_A1], fontsize=6.3)
axA1.set_xlim(0, 82)
axA1.set_xticks([0, 20, 40, 60])
axA1.set_ylim(-0.56, 1.54)
axA1.set_xlabel("Top cell type = adrenal cortex (%)", labelpad=2.5)

tab_ac = pd.crosstab(top["grp"], top["adrenal_cortex"])
OR_ac, pf_ac = fisher_exact(tab_ac.values)
axA1.set_title(f"Unbiased full set (n = 45, 11F adrenal)\nFisher OR = {OR_ac:.1f}, {fmt_p(pf_ac)}",
               fontsize=6.7, fontweight="bold", color=NAVY, loc="left", pad=5, linespacing=1.15)

# =============================================================================
# PANEL A2: Pathway-curated lineage double dissociation (n = 20)
# =============================================================================
def lineage_cat(r):
    if r["adrenal_cortex"]:
        return "Adrenal cortex"
    if r["tissue"] == "AdrenalGland":
        return "Adrenal (other)"
    return TISSUE_LABEL[r["tissue"]]

cur["lin_cat"] = cur.apply(lineage_cat, axis=1)
LIN_ORDER = ["Adrenal cortex", "Adrenal (other)", "Hypothalamus", "Ovary", "Breast"]
LIN_COLS  = {
    "Adrenal cortex": RED,
    "Adrenal (other)": ROSE,
    "Hypothalamus": BLUE,
    "Ovary": PLUM,
    "Breast": MUTED,
}

se_sub = cur[cur["mod_id"].isin([0, 1])]
sl_sub = cur[cur["mod_id"] == 2]
k_se_ac, n_se = int(se_sub["adrenal_cortex"].sum()), len(se_sub)
k_sl_ac, n_sl = int(sl_sub["adrenal_cortex"].sum()), len(sl_sub)
pf_cur_ac = fisher_exact([[k_se_ac, n_se - k_se_ac], [k_sl_ac, n_sl - k_sl_ac]]).pvalue

k_se_hy = int((se_sub["tissue"] == "Hypothalamus").sum())
k_sl_hy = int((sl_sub["tissue"] == "Hypothalamus").sum())
pf_cur_hy = fisher_exact([[k_sl_hy, n_sl - k_sl_hy], [k_se_hy, n_se - k_se_hy]]).pvalue

yA2 = np.array([1.0, 0.0])
for yi, (sub, lab) in zip(yA2, [(se_sub, f"Steroid/endo.\n(n = {n_se})"),
                                (sl_sub, f"Sleep / RLS\n(n = {n_sl})")]):
    N = len(sub)
    left = 0.0
    for cat in LIN_ORDER:
        cnt = int((sub["lin_cat"] == cat).sum())
        pct = 100.0 * cnt / N
        if pct > 0:
            axA2.barh(yi, pct, left=left, height=0.58, color=LIN_COLS[cat],
                      edgecolor="white", lw=0.6, zorder=2)
            if pct >= 14:
                axA2.text(left + pct / 2.0, yi, f"{pct:.0f}%", va="center", ha="center",
                          fontsize=5.6, color="white", fontweight="bold")
        left += pct

axA2.set_yticks(yA2, [f"Steroid/endo.\n(n = {n_se})", f"Sleep / RLS\n(n = {n_sl})"], fontsize=6.2)
axA2.set_xlim(0, 100)
axA2.set_xticks([0, 25, 50, 75, 100])
axA2.set_ylim(-0.5, 1.5)
axA2.set_xlabel("Curated pathway top-lineage split (%)", labelpad=2.5)
axA2.set_title(f"Pathway dissociation (n = 20)\nAdrenal $P$={pf_cur_ac:.3f}; Hypo. $P$={pf_cur_hy:.3f}",
               fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=4, linespacing=1.15)

legA2_h = [Line2D([], [], marker="s", color="none", markerfacecolor=LIN_COLS[c],
                  markeredgecolor=NAVY, markeredgewidth=0.35, markersize=4.6, label=c)
           for c in LIN_ORDER]
fig.legend(handles=legA2_h, loc="upper left", bbox_to_anchor=(0.070, 0.595),
           ncol=2, frameon=False, fontsize=5.55, handletextpad=0.25, columnspacing=0.8,
           labelspacing=0.22)

# =============================================================================
# PANEL B: Lollipop of ALL 20 curated testosterone + sleep/RLS pathway loci
# =============================================================================
# Reverse so Module 0 is at top, Module 1 middle, Module 2 bottom, with crisp module gaps!
b_rows = []
y_pos_B = []
y_curr_B = 0.0
mod_spans_B = {}
# Build top-to-bottom order -> assign decreasing y so top is highest
cur_b = cur.copy()
for m in (0, 1, 2):
    sub_m = cur_b[cur_b["mod_id"] == m].sort_values("raw_score", ascending=True)
    # Wait: top-to-bottom inside each module sorted by |raw_score| descending looks cleaner!
    sub_m = cur_b[cur_b["mod_id"] == m].sort_values("abs_score", ascending=False)
    for _, r in sub_m.iterrows():
        b_rows.append(r)

b_df = pd.DataFrame(b_rows).reset_index(drop=True)
# Assign y from top (highest) to bottom (0) with 0.7-unit gap between modules
ys_B = []
y_cur = 0.0
for idx in range(len(b_df) - 1, -1, -1):
    if idx < len(b_df) - 1 and b_df.loc[idx, "mod_id"] != b_df.loc[idx + 1, "mod_id"]:
        y_cur += 0.75
    ys_B.append(y_cur)
    y_cur += 1.0
ys_B = np.array(ys_B[::-1])

# Subtle pale rose highlight band behind VDR (top row, #1 AG2 hit & druggable target)
vdr_idx = np.where(b_df["nominated_gene"].values == "VDR")[0]
if len(vdr_idx) > 0:
    yv = ys_B[vdr_idx[0]]
    axB.axhspan(yv - 0.45, yv + 0.45, facecolor="#FDE8E9", alpha=0.85, edgecolor=RED, lw=0.65, zorder=0)

# Subtle shaded band behind Module 1 (Steroid) for visual grouping
m1_idx = np.where(b_df["mod_id"].values == 1)[0]
axB.axhspan(ys_B[m1_idx[-1]] - 0.55, ys_B[m1_idx[0]] + 0.55, facecolor=BAND, edgecolor="none", zorder=0)

# Horizontal subtle dividers between modules
for m_prev, m_next in [(0, 1), (1, 2)]:
    y_hi = ys_B[b_df["mod_id"].values == m_prev][-1]
    y_lo = ys_B[b_df["mod_id"].values == m_next][0]
    axB.axhline(0.5 * (y_hi + y_lo), color=LIGHT, lw=0.75, ls="--", zorder=1)

axB.axvline(0, color=MUTED, lw=0.75, zorder=1)
axB.hlines(ys_B, 0, b_df["raw_score"], color=GREY, lw=1.0, zorder=2)

for i, r in b_df.iterrows():
    yi = ys_B[i]
    is_ins = (r["grp"] == "insomnia")
    is_vdr = (r["nominated_gene"] == "VDR")
    mk = "*" if is_vdr else ("D" if is_ins else "o")
    sz = 56 if is_vdr else (25 if is_ins else 29)
    col = RED if is_vdr else TISSUE_COL[r["tissue"]]
    axB.scatter(r["raw_score"], yi, marker=mk, s=sz, facecolor=col, edgecolor=NAVY, lw=0.6, zorder=3)
    ct_lbl = PRETTY_CT.get(r["cell_type"], r["cell_type"])
    x = r["raw_score"]
    if is_vdr:
        axB.text(x - 0.09, yi, "ZF (top target)", va="center", ha="right",
                 fontsize=5.5, color=RED, fontweight="bold")
        axB.text(0.08, yi, "\u2191VDR \u2192 \u2191T (active \u226550 y)", va="center", ha="left",
                 fontsize=5.15, color=RED, fontweight="bold")
    else:
        if r["nominated_gene"] == "APOE":
            axB.text(0.075, yi, ct_lbl, va="center", ha="left", fontsize=5.4, color=SLATE)
        else:
            dx = 0.075 if x >= 0 else -0.075
            axB.text(x + dx, yi, ct_lbl, va="center", ha="left" if x >= 0 else "right",
                     fontsize=5.4, color=NAVY if (r["adrenal_cortex"] or r["tissue"] == "Hypothalamus") else SLATE,
                     fontweight="bold" if (r["adrenal_cortex"] or r["tissue"] == "Hypothalamus") else "normal")

ylabels_B = [f"$\\it{{{r.nominated_gene}}}$  {r.rsid}" for _, r in b_df.iterrows()]
axB.set_yticks(ys_B, ylabels_B, fontsize=5.85)
for lbl, (_, r) in zip(axB.get_yticklabels(), b_df.iterrows()):
    if r["nominated_gene"] == "VDR":
        lbl.set_color(RED); lbl.set_fontweight("bold")
    elif r["grp"] == "insomnia":
        lbl.set_color(BLUE_D); lbl.set_fontweight("bold")
    elif r["nominated_gene"] == "OPRL1":
        lbl.set_color(PLUM); lbl.set_fontweight("bold")
    else:
        lbl.set_color(NAVY)

# Module headers softly placed on far-right inside Panel B
for m, mshort in [(0, "Endocrine / HPA\u2013HPG"), (1, "Steroid & androgen"), (2, "Sleep, arousal & RLS")]:
    m_ys = ys_B[b_df["mod_id"].values == m]
    dy_hdr = 0.62 if m == 0 else 0.30
    axB.text(0.99, m_ys[0] + dy_hdr, mshort, transform=axB.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=5.35, fontweight="bold", color=MOD_COLS[m])

axB.set_xlim(-2.35, 1.55)
axB.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
axB.set_xticklabels([f"{MINUS}2.0", f"{MINUS}1.5", f"{MINUS}1.0",
                     f"{MINUS}0.5", "0.0", "0.5", "1.0"])
axB.set_ylim(-0.85, ys_B[0] + 1.40)
axB.set_xlabel("Predicted ALT vs REF effect on pathway gene in top cell type (log FC)", labelpad=2.5)
axB.set_title("Curated testosterone, steroid & sleep/RLS pathway loci (n = 20)",
              fontsize=7.2, fontweight="bold", color=NAVY, loc="left", pad=6)

legB_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.65, markersize=4.6, label="Testosterone GWAS (n=14; purple = OPRL1)"),
    Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.65, markersize=4.2, label="Insomnia GWAS (n=6; blue label)"),
]
axB.legend(handles=legB_h, loc="lower left", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.96, fontsize=5.15, handletextpad=0.25,
           borderpad=0.3, labelspacing=0.2)

# =============================================================================
# PANEL C: Biologically structured heatmap of the 20 pathway loci across 50 pools
# =============================================================================
keep = cur.copy().reset_index(drop=True)
mat = (ccn[ccn["rsid"].isin(keep["rsid"])]
       .pivot_table(index="rsid", columns=["tissue", "cell_type"], values="z_across_celltypes")
       .loc[keep["rsid"], BIO_COL_ORDER])

cmap_z = LinearSegmentedColormap.from_list("div_pub", ["#0277BD", "#74CDF4", "#FFFFFF", "#F49398", "#DC262F"])
im = axC.imshow(mat.values, cmap=cmap_z, vmin=-4.0, vmax=4.0, aspect="auto", interpolation="none")

# Highlight each variant's top cell type with crisp open circle
for i, r in keep.iterrows():
    j = BIO_COL_ORDER.index((r["tissue"], r["cell_type"]))
    axC.scatter(j, i, s=14, facecolor="none", edgecolor=NAVY, lw=0.85, zorder=4)

# Dashed focus boxes:
# 1. Adrenal cortex (cols 0..3) across Endocrine + Steroid rows (0..12)
n_m0 = int((keep["mod_id"] == 0).sum())
n_m1 = int((keep["mod_id"] == 1).sum())
n_m2 = int((keep["mod_id"] == 2).sum())
n_se_rows = n_m0 + n_m1

axC.add_patch(Rectangle((-0.48, -0.48), 3.96, n_se_rows - 0.04, facecolor="none",
                        edgecolor=NAVY, lw=0.85, ls="--", zorder=5))
# 2. Hypothalamus glia/neurons (cols 9..21) across Sleep/RLS rows (13..19)
axC.add_patch(Rectangle((8.52, n_se_rows - 0.48), 12.96, n_m2 - 0.04, facecolor="none",
                        edgecolor=BLUE_D, lw=0.85, ls="--", zorder=5))

# Tissue header ribbons and clean vertical white separators
tissues_col = [t for t, _ in BIO_COL_ORDER]
TISSUE_TEXT_COL = {"AdrenalGland": RED, "Hypothalamus": BLUE_D, "Ovary": PLUM, "Breast": SLATE}
for t in ("AdrenalGland", "Hypothalamus", "Ovary", "Breast"):
    idxs = [i for i, x in enumerate(tissues_col) if x == t]
    x0, width = idxs[0] - 0.5, len(idxs)
    axC.add_patch(Rectangle((x0, -1.45), width, 0.72, facecolor=TISSUE_COL[t],
                            edgecolor="white", lw=0.6, clip_on=False))
    axC.text(np.mean(idxs), -1.68, TISSUE_LABEL[t], ha="center", va="bottom",
             fontsize=6.5, fontweight="bold", color=TISSUE_TEXT_COL[t])
    if idxs[0] > 0:
        axC.axvline(x0, color="white", lw=1.8, zorder=4)

axC.text(1.5, -1.09, "Cortex", ha="center", va="center", fontsize=5.2,
         color="white", fontweight="bold", zorder=6)

# Horizontal white dividers between the 3 pathway modules
axC.axhline(n_m0 - 0.5, color="white", lw=2.2, zorder=4)
axC.axhline(n_se_rows - 0.5, color="white", lw=2.8, zorder=4)

# Clean column ticks
axC.set_xticks(range(len(BIO_COL_ORDER)))
axC.set_xticklabels([PRETTY_CT.get(ct, ct) for _, ct in BIO_COL_ORDER],
                    rotation=90, ha="center", fontsize=5.55)
for lbl, (t, ct) in zip(axC.get_xticklabels(), BIO_COL_ORDER):
    if ct.startswith("adrenal_cortex"):
        lbl.set_color(RED); lbl.set_fontweight("bold")
    elif t == "Hypothalamus" and ct in ("microglia", "oligodendrocyte_precursor_cell"):
        lbl.set_color(BLUE_D); lbl.set_fontweight("bold")
    else:
        lbl.set_color(NAVY)

# Clean row ticks: italic gene + functional role!
axC.set_yticks(range(len(keep)))
axC.set_yticklabels([f"$\\it{{{r.nominated_gene}}}$  ({r.role})" for _, r in keep.iterrows()],
                    fontsize=5.75)
for lbl, (_, r) in zip(axC.get_yticklabels(), keep.iterrows()):
    if r["grp"] == "insomnia":
        lbl.set_color(BLUE_D)
    elif r["nominated_gene"] == "OPRL1":
        lbl.set_color(PLUM)
    else:
        lbl.set_color(NAVY)

for s in axC.spines.values():
    s.set_visible(False)
axC.tick_params(length=0, pad=2.5)

# Clean left-side vertical brackets for the 3 pathway modules
trC = axC.get_yaxis_transform()
mod_bounds = [
    (0, n_m0, MOD_NAMES[0], MOD_COLS[0]),
    (n_m0, n_se_rows, MOD_NAMES[1], MOD_COLS[1]),
    (n_se_rows, len(keep), MOD_NAMES[2], MOD_COLS[2]),
]
for lo, hi, lab, gcol in mod_bounds:
    axC.plot([-0.285, -0.285], [lo - 0.28, hi - 0.72], transform=trC,
             color=gcol, lw=2.1, solid_capstyle="butt", clip_on=False)
    axC.text(-0.298, (lo + hi - 1) / 2.0, lab, transform=trC,
             rotation=90, ha="right", va="center", fontsize=5.85, fontweight="bold",
             color=gcol, linespacing=1.02)

axC.set_xlim(-0.5, len(BIO_COL_ORDER) - 0.5)
axC.set_ylim(len(keep) - 0.5, -1.55)

# Colorbar & clean key on right of heatmap
cax = fig.add_axes([0.916, 0.275, 0.013, 0.145])
cb = fig.colorbar(im, cax=cax, ticks=[-4, -2, 0, 2, 4])
cb.outline.set_linewidth(0.45)
cb.ax.set_yticklabels([f"{MINUS}4", f"{MINUS}2", "0", "+2", "+4"])
cb.ax.tick_params(labelsize=5.7, length=2.2)
cb.set_label("Within-variant $z$-score\nacross 50 cell types", fontsize=5.8, labelpad=3)

fig.text(0.913, 0.440, "\u25cb Top cell type\n   (max |LFC|)", fontsize=5.4,
         color=NAVY, ha="left", va="bottom", linespacing=1.2)

# ---- Bold panel letters (clean, zero grey footnotes or banner!) -------------
for tag, (xf, yf) in [("a", (0.015, 0.985)), ("b", (0.405, 0.985)), ("c", (0.015, 0.548))]:
    fig.text(xf, yf, tag, fontsize=11.5, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig7_alphagenome_remade")
