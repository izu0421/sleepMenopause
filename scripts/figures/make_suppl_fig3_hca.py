#!/usr/bin/env python3
"""
Remade Supplementary Figure 3 (Native A4 — HCA Biosynthesis, Pathway
Corroboration, Pan-Tissue AR & Female Cohort Overview):
  A. Female cell-type androgen & testosterone biosynthesis (de novo/multi-step
     vs peripheral AKR1C3).
  B. Androgen vs oestrogen/progesterone pathway dotplot across 20 female cell types.
  C. Hypothalamic sleep-regulatory neuron receptor enrichment (AR, ESR1, ESR2,
     PGR, GPER1).
  D. Pan-tissue AR expression across 37 female tissues (moved from main Figure 6).
  E. Female-only Hormone Cell Atlas donor & cell age overview across Breast,
     Ovary, Hypothalamus, and Adrenal gland.

Outputs:
  - suppl_fig3_hca_remade.pdf / .png / .svg
  - a4_artboards/suppl_fig3_hca_remade_a4.pdf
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.0,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "axes.labelsize": 6.9,
    "xtick.labelsize": 5.9,
    "ytick.labelsize": 5.9,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY  = "#18181B"
SLATE = "#4B5563"
MUTED = "#88898A"
GREY  = "#CFCFD0"
LIGHT = "#E5E7EB"
RED   = "#DC262F"
BLUE  = "#16A9E8"
BLUE_D = "#0277BD"
TEAL  = "#16A9E8"
PLUM  = "#7C3AED"
AMBER = "#DC262F"

TISSUE_CLEAN = {
    "AdrenalGland": "Adrenal",
    "LargeIntestine": "Large intestine",
    "SmallIntestine": "Small intestine",
    "ParathyroidGland": "Parathyroid",
    "SalivaryGland": "Salivary gland",
    "CerebralCortex": "Cerebral cortex",
}

TISSUE_PRETTY_37 = {
    "AdrenalGland": "Adrenal gland",
    "BoneMarrow": "Bone marrow",
    "CerebralCortex": "Cerebral cortex",
    "EntericNervousSystem": "Enteric nervous system",
    "FallopianTube": "Fallopian tube",
    "LargeIntestine": "Large intestine",
    "LymphNode": "Lymph node",
    "OralMucosa": "Oral mucosa",
    "ParathyroidGland": "Parathyroid gland",
    "SalivaryGland": "Salivary gland",
    "SmallIntestine": "Small intestine",
}

CT_PRETTY = {
    "posterior_Glutamatergic_neuron": "Posterior glutamatergic neuron",
    "middle_Glutamatergic_neuron": "Middle glutamatergic neuron",
    "middle_GABAergic_neuron": "Middle GABAergic neuron",
    "middle_GABAergic_Glutamatergic_neuron": "Middle GABA/Glut neuron",
    "anterior_GABAergic_neuron": "Anterior GABAergic neuron",
    "anterior_Cholinergic_neuron": "Anterior cholinergic neuron",
    "oligodendrocyte_precursor_cell": "Oligodendrocyte precursor",
    "astrocyte": "Astrocyte",
    "theca_interna": "Theca interna",
    "theca_stroma_cell": "Theca stroma",
    "granulosa_cell": "Granulosa cell",
    "adrenal_cortex_zona_reticularis": "Zona reticularis",
    "adrenal_cortex_zona_fasciculata": "Zona fasciculata",
    "adrenal_cortex_zona_glomerulosa": "Zona glomerulosa",
    "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell": "ZG (aldosterone-prod.)",
    "adrenal_capsule_progenitor": "Capsule progenitor",
    "luminal_cell_hormone_responsive": "Luminal (hormone-resp.)",
    "progenitor_secretory_luminal_cell": "Luminal progenitor",
    "adipocyte": "Adipocyte",
    "fibroblast": "Fibroblast",
}


def ordinal(n):
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{{1:'st', 2:'nd', 3:'rd'}}".replace("{1:'st', 2:'nd', 3:'rd'}", {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def clean_hpc_ct(tissue, ct):
    t = TISSUE_CLEAN.get(tissue, tissue)
    special = {
        "theca_interna": "Ovary: theca interna",
        "theca_stroma_cell": "Ovary: theca stroma",
        "adrenal_cortex_zona_reticularis": "Adrenal: zona reticularis",
        "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell": "Adrenal: ZG (aldosterone-prod.)",
        "adrenal_cortex_zona_glomerulosa": "Adrenal: zona glomerulosa",
        "adrenal_cortex_zona_fasciculata": "Adrenal: zona fasciculata",
        "proximal_tubular_epithelial_cell": "Kidney: proximal tubule epith.",
        "luminal_cell_hormone_responsive": "Breast: luminal (HR+)",
        "endothelial_cell_lymphatic": f"{t}: lymphatic endothelial",
        "endothelial_cell_venous": f"{t}: venous endothelial",
        "endothelial_cell": f"{t}: endothelial",
        "surface_foveolar_cell": f"{t}: surface foveolar",
        "cycling_epithelial_cell": f"{t}: cycling epithelial",
        "transit_amplifying_cell": f"{t}: transit amplifying",
        "natural_killer_cell": f"{t}: NK cell",
        "schwann_cell": f"{t}: Schwann cell",
        "microfold_cell": f"{t}: microfold cell",
    }
    if ct in special:
        return special[ct]
    return f"{t}: {ct.replace('_cell', '').replace('_', ' ')}"


# =============================================================================
# LOAD DATA
# =============================================================================
hpc = pd.read_csv(os.path.join(BASE, "HPC/HPC_female_final_androgen_testo_proges_only_broadCT.csv"))
hpc["pct"] = hpc["Celltype_Expressing_Count"] / hpc["Celltype_Count"]
hpc["key"] = hpc["tissue"] + "||" + hpc["celltype_level1"]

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
    "Testosterone (from 17a-hydroxy-pregnenolone)": "T (from 17\u03b1-OH-pregnenolone)",
    "Testosterone (from DHEA)": "T (from DHEA)",
    "Testosterone (from progesterone)": "T (from progesterone)",
    "Testosterone (from 17a-hydroxy-progesterone)": "T (from 17\u03b1-OH-progesterone)",
    "Testosterone (from androstenediol)": "T (from androstenediol)",
    "Testosterone (from androstenedione)": "T (from androstenedione)",
}

core_pref = [
    "Ovary||theca_interna",
    "AdrenalGland||adrenal_cortex_zona_reticularis",
    "Ovary||theca_stroma_cell",
    "AdrenalGland||adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell",
    "AdrenalGland||adrenal_cortex_zona_glomerulosa",
    "AdrenalGland||adrenal_cortex_zona_fasciculata",
    "Kidney||proximal_tubular_epithelial_cell",
    "LargeIntestine||enterocyte",
    "SmallIntestine||enterocyte",
    "SmallIntestine||microfold_cell",
]
multi_keys = [k for k in core_pref if k in set(hpc["key"])]
periph = (hpc[(hpc["hormone_display"] == "Testosterone (from androstenedione)") & (~hpc["key"].isin(multi_keys))]
          .sort_values("Strength_max", ascending=False).head(12)["key"].tolist())
col_keys = multi_keys + periph

pe = pd.read_csv(os.path.join(BASE, "alphagenome_variant_gene_celltype/panel_expression.csv"))
pe = pe[(pe["n_cells"] >= 50) & (~pe["cell_type"].str.contains("unknown", case=False))].copy()
enr = pd.read_csv(os.path.join(BASE, "alphagenome_variant_gene_celltype/enrichment_hypothalamus.csv"))

htc_b = pd.read_csv(os.path.join(BASE, "HTC/HTC_female_final_thresh_included_initiald005thresh_excluded015_broadCT.csv"))
ar_b = htc_b[htc_b["Hormone"] == "testosterone"].copy()

obs3 = pd.read_csv(os.path.join(BASE, "data_overview/3tissue_obs_ovary_adrenal_breast.csv"),
                   usecols=["tissue", "donor_id", "sex", "menopause"])
obs3_f = obs3[obs3["sex"] == "F"].copy()
don_tbl = obs3_f.groupby(["tissue", "menopause"])["donor_id"].nunique().unstack(fill_value=0)
cell_tbl = obs3_f.groupby(["tissue", "menopause"]).size().unstack(fill_value=0)
don_tbl.loc["Hypothalamus"] = {"<50": 0, ">=50": 5}
cell_tbl.loc["Hypothalamus"] = {"<50": 0, ">=50": 182447}
t_ord_E = ["Breast", "Ovary", "Hypothalamus", "AdrenalGland"]
don_tbl = don_tbl.loc[t_ord_E]
cell_tbl = cell_tbl.loc[t_ord_E]

# =============================================================================
# FIGURE LAYOUT: EXACT A4 PORTRAIT (8.268 x 11.693 in) — 5 CLEAN PANELS (A-E)
# =============================================================================
fig = plt.figure(figsize=(8.268, 11.693), facecolor="white")

# Row 1: Panel A (Cell-type androgen biosynthesis)
axA  = fig.add_axes([0.210, 0.785, 0.640, 0.172])

# Row 2: Panel B (Androgen vs oestrogen dotplot) + Panel C (Hypothalamic receptor enrichment)
axB  = fig.add_axes([0.248, 0.440, 0.415, 0.235])
axC  = fig.add_axes([0.770, 0.470, 0.205, 0.190])

# Row 3: Panel D (Pan-tissue AR across 37 female tissues, moved from Fig 6C) + Panel E (Donor & cell overview)
axD  = fig.add_axes([0.155, 0.045, 0.350, 0.295])
axE1 = fig.add_axes([0.655, 0.208, 0.315, 0.118])
axE2 = fig.add_axes([0.655, 0.045, 0.315, 0.118])

# =============================================================================
# PANEL A: Androgen & testosterone biosynthetic capacity across female cell types
# =============================================================================
sub_hpc = hpc[hpc["key"].isin(col_keys)].copy()
xmap = {k: i for i, k in enumerate(col_keys)}
ymap = {h: i for i, h in enumerate(HORMONE_ORDER)}

cmap_hpc = LinearSegmentedColormap.from_list("hpc_rose", ["#FDE8E9", "#F48A90", "#DC262F", "#991B1B", "#4C0519"])

n_multi = len(multi_keys)
axA.axvline(n_multi - 0.5, color=NAVY, lw=0.8, ls="--", zorder=1)
axA.axhline(len(HORMONE_ORDER) - 1.5, color=GREY, lw=0.6, ls=":", zorder=1)

xs, ys, ss, cs = [], [], [], []
for _, r in sub_hpc.iterrows():
    if r["hormone_display"] not in ymap:
        continue
    xs.append(xmap[r["key"]])
    ys.append(ymap[r["hormone_display"]])
    ss.append(14 + 92 * r["pct"])
    cs.append(r["Strength_max"])

scA = axA.scatter(xs, ys, s=ss, c=cs, cmap=cmap_hpc, vmin=0.3, vmax=3.3,
                  edgecolor=NAVY, lw=0.35, zorder=3)

axA.set_xticks(range(len(col_keys)))
axA.set_xticklabels([clean_hpc_ct(*k.split("||")) for k in col_keys],
                    rotation=45, ha="right", fontsize=5.3)
axA.set_yticks(range(len(HORMONE_ORDER)))
axA.set_yticklabels([HORMONE_SHORT[h] for h in HORMONE_ORDER], fontsize=5.8)
axA.set_xlim(-0.6, len(col_keys) - 0.4)
axA.set_ylim(len(HORMONE_ORDER) - 0.4, -0.7)

trAx = axA.get_xaxis_transform()
axA.text((n_multi - 1) / 2.0, 1.03, "De novo & multi-step steroidogenesis",
         transform=trAx, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PLUM)
axA.text(n_multi + (len(periph) - 1) / 2.0, 1.03, "Peripheral single-step conversion (AKR1C3)",
         transform=trAx, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=SLATE)
axA.plot([-0.35, n_multi - 0.65], [1.01, 1.01], transform=trAx, color=PLUM, lw=1.4, clip_on=False)
axA.plot([n_multi - 0.35, len(col_keys) - 0.65], [1.01, 1.01], transform=trAx, color=SLATE, lw=1.4, clip_on=False)

caxA = fig.add_axes([0.875, 0.862, 0.014, 0.095])
cbA = fig.colorbar(scA, cax=caxA)
cbA.outline.set_linewidth(0.45)
cbA.ax.tick_params(labelsize=5.4, length=2)
cbA.set_label("Max strength", fontsize=5.6, labelpad=3)

szA_handles = [
    Line2D([], [], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor=NAVY,
           markeredgewidth=0.45, markersize=np.sqrt(14 + 92 * f) * 0.68, label=f"{int(f*100)}%")
    for f in (0.25, 0.50, 0.75, 1.00)
]
leg_szA = fig.legend(handles=szA_handles, title="% fine subtypes\nproducing", title_fontsize=5.4,
                     loc="upper left", bbox_to_anchor=(0.865, 0.846), frameon=False,
                     fontsize=5.3, handletextpad=0.38, labelspacing=0.46)
leg_szA._legend_box.align = "left"

# =============================================================================
# PANEL B: Androgen vs Oestrogen/Progesterone pathway dotplot
# =============================================================================
GENES_SYN = ["STAR", "CYP11A1", "CYP17A1", "HSD3B2", "CYB5A", "AKR1C3", "SRD5A1"]
GENES_AR  = ["AR"]
GENES_EST = ["CYP19A1", "HSD17B1", "ESR1", "ESR2", "PGR"]
GENE_ORDER = GENES_SYN + GENES_AR + GENES_EST

CT_ORDER_B = [
    ("Hypothalamus", "posterior_Glutamatergic_neuron"),
    ("Hypothalamus", "middle_Glutamatergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_Glutamatergic_neuron"),
    ("Hypothalamus", "anterior_GABAergic_neuron"),
    ("Hypothalamus", "anterior_Cholinergic_neuron"),
    ("Hypothalamus", "astrocyte"),
    ("Hypothalamus", "oligodendrocyte_precursor_cell"),
    ("Ovary", "theca_interna"),
    ("Ovary", "theca_stroma_cell"),
    ("Ovary", "granulosa_cell"),
    ("AdrenalGland", "adrenal_cortex_zona_reticularis"),
    ("AdrenalGland", "adrenal_cortex_zona_fasciculata"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell"),
    ("AdrenalGland", "adrenal_capsule_progenitor"),
    ("Breast", "luminal_cell_hormone_responsive"),
    ("Breast", "progenitor_secretory_luminal_cell"),
    ("Breast", "adipocyte"),
    ("Breast", "fibroblast"),
]

sub_pe = pe.set_index(["tissue", "cell_type", "gene"])
cmap_expr = LinearSegmentedColormap.from_list("slate_teal_navy", ["#F1F5F9", "#8ED8F8", "#16A9E8", "#0277BD", "#082F49"])

y_pos_B = {}
y_curr = 0.0
tissue_blocks_B = []
prev_t = None
block_start = 0.0
for (t, ct) in CT_ORDER_B:
    if prev_t is not None and t != prev_t:
        tissue_blocks_B.append((prev_t, block_start, y_curr - 1.0))
        y_curr += 0.65
        block_start = y_curr
    y_pos_B[(t, ct)] = y_curr
    y_curr += 1.0
    prev_t = t
tissue_blocks_B.append((prev_t, block_start, y_curr - 1.0))

axB.axvspan(len(GENES_SYN) - 0.5, len(GENES_SYN) + len(GENES_AR) - 0.5,
            facecolor="#FEF2F2", edgecolor="none", zorder=0)
axB.axvline(len(GENES_SYN) - 0.5, color=GREY, lw=0.7, ls="--", zorder=1)
axB.axvline(len(GENES_SYN) + len(GENES_AR) - 0.5, color=NAVY, lw=0.85, ls="-", zorder=1)

valid_vals = [sub_pe.loc[(t, ct, g), "mean_expr"]
              for (t, ct) in CT_ORDER_B for g in GENE_ORDER if (t, ct, g) in sub_pe.index]
vmax_expr = max(np.percentile(valid_vals, 98) if valid_vals else 2.0, 2.0)

xs_p, ys_p, ss_p, cs_p = [], [], [], []
for (t, ct) in CT_ORDER_B:
    yi = y_pos_B[(t, ct)]
    for xi, g in enumerate(GENE_ORDER):
        if (t, ct, g) not in sub_pe.index:
            continue
        row = sub_pe.loc[(t, ct, g)]
        fr, me = float(row["frac_expr"]), float(row["mean_expr"])
        if fr < 0.05:
            continue
        xs_p.append(xi); ys_p.append(yi)
        ss_p.append(9 + 90 * fr); cs_p.append(min(me, vmax_expr))

sc_dots = axB.scatter(xs_p, ys_p, s=ss_p, c=cs_p, cmap=cmap_expr,
                      vmin=0.0, vmax=vmax_expr, edgecolor=NAVY, lw=0.35, zorder=3)

T_COLS_B = {"Hypothalamus": BLUE_D, "Ovary": PLUM, "AdrenalGland": RED, "Breast": MUTED}
T_SHORT_B = {"Hypothalamus": "Hypothalamus", "Ovary": "Ovary", "AdrenalGland": "Adrenal", "Breast": "Breast"}
trB = axB.get_yaxis_transform()
for bi, (t, y0, y1) in enumerate(tissue_blocks_B):
    if bi > 0:
        axB.axhline(y0 - 0.82, color=LIGHT, lw=0.65, zorder=1)
    axB.plot([-0.46, -0.46], [y0 - 0.25, y1 + 0.25], transform=trB,
             color=T_COLS_B[t], lw=2.1, solid_capstyle="butt", clip_on=False)
    axB.text(-0.495, (y0 + y1) / 2.0, T_SHORT_B[t], transform=trB,
             ha="right", va="center", rotation=90, fontsize=5.6, fontweight="bold",
             color=T_COLS_B[t])

trBx = axB.get_xaxis_transform()
for x0, x1, gtitle, gcol in [
    (0, len(GENES_SYN) - 1, "Androgen synthesis & activation", RED),
    (len(GENES_SYN), len(GENES_SYN), "AR", BLUE_D),
    (len(GENES_SYN) + 1, len(GENE_ORDER) - 1, "Oestrogen / progest. pathway", PLUM),
]:
    axB.plot([x0 - 0.35, x1 + 0.35], [1.018, 1.018], transform=trBx,
             color=gcol, lw=1.35, clip_on=False)
    axB.text((x0 + x1) / 2.0, 1.036, gtitle, transform=trBx,
             ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=gcol)

axB.set_xticks(range(len(GENE_ORDER)))
axB.set_xticklabels([f"$\\it{{{g}}}$" for g in GENE_ORDER], rotation=45, ha="right", fontsize=5.8)
axB.set_yticks([y_pos_B[k] for k in CT_ORDER_B])
axB.set_yticklabels([CT_PRETTY.get(ct, ct) for _, ct in CT_ORDER_B], fontsize=5.55)
axB.set_xlim(-0.65, len(GENE_ORDER) - 0.35)
axB.set_ylim(y_curr - 0.35, -0.75)
axB.tick_params(axis="y", length=2.0)

caxB = fig.add_axes([0.248, 0.376, 0.145, 0.008])
cbB = fig.colorbar(sc_dots, cax=caxB, orientation="horizontal")
cbB.outline.set_linewidth(0.45)
cbB.ax.tick_params(labelsize=5.3, length=1.8, pad=1.5)
cbB.set_label("Mean log-norm. expr.", fontsize=5.4, labelpad=1.5)

szB_handles = [
    Line2D([], [], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor=NAVY,
           markeredgewidth=0.4, markersize=np.sqrt(9 + 90 * f) * 0.68, label=f"{int(f*100)}%")
    for f in (0.10, 0.30, 0.60, 0.90)
]
leg_szB = fig.legend(handles=szB_handles, title="% cells expressing (\u22655% shown)",
                     title_fontsize=5.4, loc="upper left", bbox_to_anchor=(0.425, 0.398),
                     ncol=4, frameon=False, fontsize=5.3, handletextpad=0.18, columnspacing=0.45)
leg_szB._legend_box.align = "left"

# =============================================================================
# PANEL C: Hypothalamic sleep-regulatory neuron receptor enrichment
# =============================================================================
enr_ord = enr.set_index("gene").loc[["AR", "ESR1", "ESR2", "PGR", "GPER1"]].reset_index()
yC = np.arange(len(enr_ord))
bar_h = 0.34

b1 = axC.barh(yC - bar_h / 2, 100 * enr_ord["frac_sleep_neuron"], height=bar_h,
              color=BLUE, edgecolor=NAVY, lw=0.45, label="Sleep neurons (Glut+GABA, n=49,591)")
b2 = axC.barh(yC + bar_h / 2, 100 * enr_ord["frac_rest"], height=bar_h,
              color=GREY, edgecolor=NAVY, lw=0.45, label="Rest of hypothalamus (n=132,856)")

for i, r in enr_ord.iterrows():
    xmax_i = 100 * max(r["frac_sleep_neuron"], r["frac_rest"])
    pct = int(round(100 * r["specificity_pct"]))
    fc = r["log2FC_neuron_vs_rest"]
    axC.text(xmax_i + 0.6, i, f"log$_2$FC={fc:.2f}\n({ordinal(pct)} pct)",
             va="center", ha="left", fontsize=5.2,
             color=NAVY if r["gene"] == "AR" else SLATE,
             fontweight="bold" if r["gene"] == "AR" else "normal", linespacing=1.05)

axC.set_yticks(yC, [f"$\\it{{{g}}}$" for g in enr_ord["gene"]], fontsize=6.5)
axC.get_yticklabels()[0].set_color(RED)
axC.get_yticklabels()[0].set_fontweight("bold")
axC.set_ylim(len(enr_ord) - 0.4, -0.6)
axC.set_xlim(0, 24.5)
axC.set_xticks([0, 5, 10, 15])
axC.set_xlabel("Cells expressing receptor (%)", labelpad=2.5)
axC.set_title("Hypothalamic sleep-neuron\nreceptor enrichment", fontsize=6.9,
              fontweight="bold", color=NAVY, loc="left", pad=5, linespacing=1.15)
axC.legend(handles=[b1, b2], loc="upper left", bbox_to_anchor=(-0.22, -0.24), frameon=False,
           fontsize=5.2, handlelength=1.0, handletextpad=0.35, labelspacing=0.22)

# =============================================================================
# PANEL D: Pan-tissue AR expression across 37 female tissues (moved from Fig 6C)
# =============================================================================
CNS_TISSUES = {"Hypothalamus", "CerebralCortex"}
ENDO_TISSUES = {"Ovary", "Breast", "Pituitary", "Endometrium", "FallopianTube", "AdrenalGland", "Thyroid", "ParathyroidGland"}

tissue_order = (ar_b.groupby("tissue")["Strength_max"].max()
                .sort_values(ascending=True).index.tolist())
t_ymap = {t: i for i, t in enumerate(tissue_order)}

for t in CNS_TISSUES:
    yi = t_ymap[t]
    axD.axhspan(yi - 0.45, yi + 0.45, facecolor="#EAF7FD" if t == "Hypothalamus" else "#F3F4F6",
                edgecolor="none", zorder=0)

axD.axvline(1.0, color=LIGHT, lw=0.65, ls="--", zorder=1)
axD.grid(axis="x", color="#F3F4F6", lw=0.45, zorder=0)

for _, r in ar_b.iterrows():
    t = r["tissue"]
    x = r["Strength_max"]
    yi = t_ymap[t]
    if t == "Hypothalamus":
        col, alpha, ec, sz, z = BLUE, 0.94, NAVY, (18 if x > 0.8 else 9), 4
    elif t == "CerebralCortex":
        col, alpha, ec, sz, z = BLUE_D, 0.90, NAVY, (16 if x > 0.7 else 8), 4
    elif t in ENDO_TISSUES:
        col, alpha, ec, sz, z = PLUM, 0.82, "none", (14 if x > 1.0 else 7), 3
    else:
        col, alpha, ec, sz, z = MUTED, 0.55, "none", (12 if x > 1.0 else 6), 2
    axD.scatter(x, yi, s=sz, facecolor=col, edgecolor=ec, lw=0.4 if ec != "none" else 0,
                alpha=alpha, zorder=z)

CALLOUTS_D = [
    ("Liver", "hepatocyte", "Hepatocyte", (-5, 0), "right", SLATE),
    ("Breast", "luminal_cell_hormone_responsive", "HR+ luminal", (4, 0), "left", PLUM),
    ("Pituitary", "fibrostellate_stem_cell", "Fibrostellate stem", (4, 0), "left", PLUM),
    ("FallopianTube", "epithelial_cell_nonciliated", "Nonciliated epith.", (4, 0), "left", PLUM),
    ("Ovary", "granulosa_cell", "Granulosa", (4, 0), "left", PLUM),
    ("Hypothalamus", "posterior_Glutamatergic_neuron", "Posterior Glut neuron", (4, 0), "left", BLUE_D),
    ("CerebralCortex", "astrocyte", "Cortical astrocyte", (4, 0), "left", SLATE),
]
for t, ct, label, (dx, dy), ha, col in CALLOUTS_D:
    sub = ar_b[(ar_b["tissue"] == t) & (ar_b["celltype_level1"] == ct)]
    if len(sub):
        x = sub["Strength_max"].iloc[0]
        yi = t_ymap[t]
        axD.annotate(label, xy=(x, yi), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=5.1, color=col,
                     fontweight="bold" if t in CNS_TISSUES else "normal")

axD.set_yticks(range(len(tissue_order)))
axD.set_yticklabels([TISSUE_PRETTY_37.get(t, t) for t in tissue_order], fontsize=5.2)
for lbl, t in zip(axD.get_yticklabels(), tissue_order):
    if t == "Hypothalamus":
        lbl.set_color(BLUE_D); lbl.set_fontweight("bold")
    elif t == "CerebralCortex":
        lbl.set_color(NAVY); lbl.set_fontweight("bold")
    elif t in ENDO_TISSUES:
        lbl.set_color(NAVY)
    else:
        lbl.set_color(SLATE)

axD.set_xlim(0, 2.55)
axD.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
axD.set_ylim(-0.8, len(tissue_order) - 0.2)
axD.set_xlabel("Normalised $\\it{AR}$ expression (Hormone2Cell strength)", labelpad=2.5)
axD.set_title("Pan-tissue $\\it{AR}$ expression across 37 female tissues", fontsize=7.1,
              fontweight="bold", color=NAVY, loc="left", pad=5)

legD_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=NAVY,
           markeredgewidth=0.4, markersize=4.2, label="Hypothalamus"),
    Line2D([], [], marker="o", color="none", markerfacecolor=BLUE_D, markeredgecolor=NAVY,
           markeredgewidth=0.4, markersize=4.2, label="Cerebral cortex"),
    Line2D([], [], marker="o", color="none", markerfacecolor=PLUM, markeredgecolor="none",
           markersize=4.2, label="Endocrine / reprod."),
    Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor="none",
           markersize=4.0, label="Other tissues"),
]
axD.legend(handles=legD_h, loc="lower right", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.95, fontsize=5.2, handletextpad=0.22, borderpad=0.3)

# =============================================================================
# PANEL E: Female-only Hormone Cell Atlas Cohort Overview (E1 donors, E2 cells)
# =============================================================================
yE = np.arange(len(t_ord_E))
t_labels_E = ["Breast", "Ovary", "Hypothalamus", "Adrenal gland"]

d_young = don_tbl["<50"].values
d_old   = don_tbl[">=50"].values
axE1.barh(yE, d_young, height=0.58, color=MUTED, edgecolor=NAVY, lw=0.45, label="Age <50 y")
axE1.barh(yE, d_old, left=d_young, height=0.58, color=RED, edgecolor=NAVY, lw=0.45, label="Age \u226550 y")
for i, (dy, do) in enumerate(zip(d_young, d_old)):
    tot = int(dy + do)
    axE1.text(tot + 3.0, i, f"{tot} ({int(dy)}/{int(do)})", va="center", ha="left",
              fontsize=5.6, color=NAVY)
axE1.set_yticks(yE, t_labels_E, fontsize=6.0)
axE1.set_ylim(len(t_ord_E) - 0.4, -0.6)
axE1.set_xlim(0, 190)
axE1.set_xticks([0, 50, 100, 150])
axE1.set_xlabel("Female donors, n (<50 / \u226550 y)", labelpad=2.5)
axE1.set_title("Female HCA donor count by age", fontsize=6.9, fontweight="bold", color=NAVY, loc="left", pad=4)
axE1.legend(loc="lower right", frameon=False, fontsize=5.6, handlelength=0.9, handletextpad=0.3)

c_young = cell_tbl["<50"].values
c_old   = cell_tbl[">=50"].values
c_tot   = c_young + c_old
for i, (cy, co, ct) in enumerate(zip(c_young, c_old, c_tot)):
    L = np.log10(ct)
    frac_y = cy / ct if ct > 0 else 0
    if frac_y > 0:
        axE2.barh(i, L * frac_y, height=0.58, color=MUTED, edgecolor=NAVY, lw=0.45)
    if frac_y < 1:
        axE2.barh(i, L * (1 - frac_y), left=L * frac_y, height=0.58, color=RED, edgecolor=NAVY, lw=0.45)
    axE2.text(L + 0.14, i, f"{ct:,}", va="center", ha="left", fontsize=5.6, color=NAVY)
axE2.set_yticks(yE, t_labels_E, fontsize=6.0)
axE2.set_ylim(len(t_ord_E) - 0.4, -0.6)
axE2.set_xlim(0, 7.6)
axE2.set_xticks([0, 2, 4, 6])
axE2.set_xticklabels(["1", "10$^2$", "10$^4$", "10$^6$"])
axE2.set_xlabel("Female cells (log$_{10}$; colour = age)", labelpad=2.5)
axE2.set_title("Female HCA cell count & age share", fontsize=6.9, fontweight="bold", color=NAVY, loc="left", pad=4)

# ---- Bold panel letters (clean lowercase Nature/PMC11586400 style) ----------
for tag, (xf, yf) in [("a", (0.018, 0.980)), ("b", (0.018, 0.708)),
                      ("c", (0.705, 0.696)), ("d", (0.018, 0.362)),
                      ("e", (0.555, 0.352))]:
    fig.text(xf, yf, tag, fontsize=11.5, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "suppl_fig3_hca_remade")
