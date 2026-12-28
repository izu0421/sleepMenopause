#!/usr/bin/env python3
"""
Remade Supplementary Figure 4 (Pathway-Focused Edition):
Clean publication alluvial/flow diagram linking curated Testosterone,
Steroidogenic/Endocrine, and Sleep/Arousal/RLS GWAS variants (n = 20) ->
AlphaGenome 2 nominated pathway genes -> cell-conditioned top Hormone Cell
Atlas cell types.

Inputs:
  - alphagenome_variant_gene_celltype/cc_variant_summary.csv

Outputs:
  - suppl_fig4_ag2_flow_remade.pdf / .png / .svg
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
AG_DIR = os.path.join(BASE, "remade_figures/data_cache/ag2_multidonor")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.2,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY  = "#18181B"
SLATE = "#4B5563"
MUTED = "#88898A"
LIGHT = "#E5E7EB"
RED   = "#DC262F"
BLUE  = "#16A9E8"
BLUE_D = "#0277BD"
TEAL  = "#16A9E8"
PLUM  = "#7C3AED"
AMBER = "#7C3AED"
MINUS = "\u2212"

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
MOD_COLS = {0: RED, 1: PLUM, 2: BLUE_D}

# Exact same 20 curated pathway loci as Figure 7
CURATED_PATHWAY = {
    "rs117913411": (0, "Endocrine / HPA\u2013HPG", "Vit. D rec."),
    "rs112694713": (0, "Endocrine / HPA\u2013HPG", "Prolactin rec."),
    "rs9506725":   (0, "Endocrine / HPA\u2013HPG", "Steroid FGF"),
    "rs9552597":   (0, "Endocrine / HPA\u2013HPG", "Steroid FGF"),
    "rs35801460":  (0, "Endocrine / HPA\u2013HPG", "ACTH cAMP"),
    "rs202200760": (0, "Endocrine / HPA\u2013HPG", "Orphan NR"),
    "rs2152318":   (1, "Steroid / androgen",       "ACAT1 chol."),
    "rs9319895":   (1, "Steroid / androgen",       "Lyase cofac."),
    "rs75848431":  (1, "Steroid / androgen",       "Aster-B chol."),
    "rs45446698":  (1, "Steroid / androgen",       "Androg. OH"),
    "rs35008345":  (1, "Steroid / androgen",       "DHEA-S OAT4"),
    "rs36032941":  (1, "Steroid / androgen",       "3\u03b1-HSD"),
    "rs1872930":   (1, "Steroid / androgen",       "5\u03b2-red."),
    "rs8126001":   (2, "Sleep / arousal / RLS",    "Orexin (T)"),
    "rs118166957": (2, "Sleep / arousal / RLS",    "RLS PTP"),
    "rs67501351":  (2, "Sleep / arousal / RLS",    "Arousal GPCR"),
    "rs429358":    (2, "Sleep / arousal / RLS",    "Sleep/lipid"),
    "rs3774751":   (2, "Sleep / arousal / RLS",    "Axon guid."),
    "rs4592425":   (2, "Sleep / arousal / RLS",    "M1 REM/arous."),
    "rs12927162":  (2, "Sleep / arousal / RLS",    "RLS locus"),
}

PRETTY_CT = {
    "adrenal_cortex_zona_fasciculata": "Adrenal: zona fasciculata",
    "adrenal_cortex_zona_reticularis": "Adrenal: zona reticularis",
    "adrenal_cortex_zona_glomerulosa": "Adrenal: zona glomerulosa",
    "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell": "Adrenal: ZG (aldosterone-prod.)",
    "microglia": "Hypothalamus: microglia",
    "oligodendrocyte_precursor_cell": "Hypothalamus: OPC",
    "t_cell": "T cell",
    "mast_cell": "Breast: mast cell",
    "basal_myoepithelial_cell": "Breast: basal myoepithelial",
    "macrophage": "Breast: macrophage",
    "luminal_cell_hormone_responsive": "Breast: luminal (HR+)",
    "fibroblast": "Breast: fibroblast",
    "dendritic_cell": "Breast: dendritic cell",
}

def ct_full_label(tissue, ct):
    t_short = "Adrenal" if tissue == "AdrenalGland" else tissue
    if ct == "t_cell":
        return f"{t_short}: T cell"
    if ct == "macrophage":
        return f"{t_short}: macrophage"
    if ct == "endothelial_cell":
        return f"{t_short}: endothelial"
    if ct == "vascular_smooth_muscle_cell":
        return f"{t_short}: vascular smooth muscle"
    return PRETTY_CT.get(ct, f"{t_short}: {ct.replace('_', ' ')}")

def draw_ribbon(ax, x0, y0, x1, y1, h0, h1, color, alpha=0.40):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0 - h0 / 2),
        (xm, y0 - h0 / 2), (xm, y1 - h1 / 2), (x1, y1 - h1 / 2),
        (x1, y1 + h1 / 2),
        (xm, y1 + h1 / 2), (xm, y0 + h0 / 2), (x0, y0 + h0 / 2),
        (x0, y0 - h0 / 2),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none",
                           alpha=alpha, zorder=2))

# ---- Load and order the 20 curated pathway loci (11-female multi-donor AG2) -
top = pd.read_csv(os.path.join(AG_DIR, "cc_variant_summary_multidonor.csv"))
top["abs_score"] = top["raw_score"].abs()
df = top[top["rsid"].isin(CURATED_PATHWAY)].copy()
df["mod_id"] = [CURATED_PATHWAY[r][0] for r in df["rsid"]]
df["role"]   = [CURATED_PATHWAY[r][2] for r in df["rsid"]]
df["ct_full"] = [ct_full_label(t, c) for t, c in zip(df["tissue"], df["cell_type"])]

# Exact crossing-minimized row order (within the 3 biological modules) and matching right-column order!
LEFT_RSID_ORDER = [
    # Module 0: Endocrine / HPA-HPG (6)
    "rs117913411",  # VDR -> Adrenal ZF
    "rs112694713",  # PRLR -> Adrenal ZF
    "rs9506725",    # FGF9 -> Adrenal ZR
    "rs35801460",   # ADCY6 -> Adrenal ZR
    "rs9552597",    # FGF9 -> Adrenal ZR
    "rs202200760",  # NR2F6 -> Ovary T cell
    # Module 1: Steroid & androgen (7)
    "rs2152318",    # SOAT1 -> Adrenal ZG
    "rs9319895",    # CYB5A -> Adrenal ZG (aldo)
    "rs75848431",   # GRAMD1B -> Breast mast cell
    "rs45446698",   # CYP3A7 -> Breast basal myoepith.
    "rs36032941",   # AKR1C2 -> Breast fibroblast
    "rs1872930",    # AKR1D1 -> Breast dendritic cell
    "rs35008345",   # SLC22A11 -> Breast luminal (HR+)
    # Module 2: Sleep, arousal & RLS (7)
    "rs67501351",   # GPR139 -> Breast luminal (HR+)
    "rs8126001",    # OPRL1 -> Breast macrophage
    "rs118166957",  # PTPRD -> Breast T cell
    "rs429358",     # APOE -> Breast T cell
    "rs4592425",    # CHRM1 -> Hypothalamus OPC
    "rs12927162",   # TOX3 -> Hypothalamus OPC
    "rs3774751",    # SEMA3F -> Hypothalamus microglia
]
rs_rank = {rs: idx for idx, rs in enumerate(LEFT_RSID_ORDER)}
df["_ord"] = df["rsid"].map(rs_rank)
df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

# Right-column order follows first appearance top-to-bottom (keeps Adrenal cortex grouped & near-zero crossings!)
ct_order = []
for ct in df["ct_full"]:
    if ct not in ct_order:
        ct_order.append(ct)
# Keep all top Adrenal cortex zones adjacent at top, followed by Ovary: T cell (minimal crossings!)
if "Ovary: T cell" in ct_order:
    ct_order.remove("Ovary: T cell")
    top_adr = [i for i, c in enumerate(ct_order) if c.startswith("Adrenal:") and "macrophage" not in c]
    ins_at = (max(top_adr) + 1) if top_adr else 1
    ct_order.insert(ins_at, "Ovary: T cell")

# ---- Figure layout (7.8 x 6.4 in) -------------------------------------------
fig, ax = plt.subplots(figsize=(7.8, 6.4), facecolor="white")
fig.subplots_adjust(left=0.03, right=0.98, top=0.91, bottom=0.06)
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.02, 1.05)
ax.axis("off")

X_VAR  = 0.160
X_GENE = 0.440
X_CT   = 0.725
BOX_W  = 0.015

# Assign y positions for left/middle rows with clean gaps between the 3 pathway modules
n_rows = len(df)
n_m0 = int((df["mod_id"] == 0).sum())
n_m1 = int((df["mod_id"] == 1).sum())
n_m2 = int((df["mod_id"] == 2).sum())

ys_left = np.linspace(0.935, 0.065, n_rows)
ys_left[n_m0:] -= 0.014
ys_left[n_m0 + n_m1:] -= 0.018

ct_counts = df.groupby("ct_full").size().to_dict()
ct_tissue = df.drop_duplicates("ct_full").set_index("ct_full")["tissue"].to_dict()

pad_gap = 0.014
usable_h = (0.945 - 0.035) - pad_gap * (len(ct_order) - 1)
unit_h = usable_h / n_rows

ct_spans = {}
cursor = 0.945
for ct in ct_order:
    h = ct_counts[ct] * unit_h
    y_top = cursor
    y_bot = cursor - h
    ct_spans[ct] = (y_bot, y_top, 0.5 * (y_bot + y_top), h)
    cursor = y_bot - pad_gap

ct_slot_cur = {ct: ct_spans[ct][1] for ct in ct_order}

# Column headers
for xh, ha, title in [(X_VAR, "right", "GWAS lead variant"),
                      (X_GENE, "center", "AlphaGenome 2 pathway gene\n(role & log FC)"),
                      (X_CT + 0.02, "left", "Top cell-conditioned\natlas cell type")]:
    ax.text(xh, 0.992, title, ha=ha, va="bottom", fontsize=7.2, fontweight="bold",
            color=NAVY, linespacing=1.15)

# Left pathway-module vertical bars
mod_groups = [
    (0, n_m0 - 1, f"Endocrine /\nHPA\u2013HPG ({n_m0})", RED),
    (n_m0, n_m0 + n_m1 - 1, f"Steroid &\nandrogen ({n_m1})", PLUM),
    (n_m0 + n_m1, n_rows - 1, f"Sleep, arousal\n& RLS ({n_m2})", BLUE_D),
]
for i0, i1, g_lbl, g_col in mod_groups:
    y_hi = ys_left[i0] + 0.012
    y_lo = ys_left[i1] - 0.012
    ax.plot([0.036, 0.036], [y_lo, y_hi], color=g_col, lw=2.2, solid_capstyle="butt")
    ax.text(0.026, 0.5 * (y_hi + y_lo), g_lbl, rotation=90, ha="right", va="center",
            fontsize=6.0, fontweight="bold", color=g_col, linespacing=1.05)

# Draw rows & Bezier ribbons
ribbon_h = 0.021
for i, r in df.iterrows():
    yl = ys_left[i]
    t_col = TISSUE_COL[r["tissue"]]
    m_col = MOD_COLS[r["mod_id"]]

    # Variant bar & rsID
    ax.add_patch(FancyBboxPatch((X_VAR, yl - ribbon_h / 2), BOX_W, ribbon_h,
                                boxstyle="round,pad=0.001", facecolor=m_col,
                                edgecolor=NAVY, lw=0.4, zorder=4))
    ax.text(X_VAR - 0.008, yl, r["rsid"], ha="right", va="center", fontsize=6.2,
            color=PLUM if r["nominated_gene"] == "OPRL1" else (BLUE_D if r["grp"] == "insomnia" else NAVY),
            fontweight="bold" if r["nominated_gene"] == "OPRL1" else "normal")

    # Ribbon: Variant -> Gene
    draw_ribbon(ax, X_VAR + BOX_W, yl, X_GENE - 0.102, yl, ribbon_h * 0.72, ribbon_h * 0.72,
                color=m_col, alpha=0.22)

    # Gene pill box (italic gene + short role + signed log FC)
    sign = "+" if r["raw_score"] > 0 else MINUS
    fc_txt = f"{sign}{abs(r['raw_score']):.2f}"
    ax.add_patch(FancyBboxPatch((X_GENE - 0.102, yl - 0.014), 0.212, 0.028,
                                boxstyle="round,pad=0.002", facecolor="#F8FAFC",
                                edgecolor=t_col, lw=0.65, zorder=4))
    ax.text(X_GENE - 0.094, yl, f"$\\it{{{r['nominated_gene']}}}$", ha="left", va="center",
            fontsize=6.2, fontweight="bold", color=NAVY, zorder=5)
    ax.text(X_GENE + 0.018, yl, r["role"], ha="center", va="center",
            fontsize=5.35, color=SLATE, zorder=5)
    ax.text(X_GENE + 0.104, yl, fc_txt, ha="right", va="center",
            fontsize=5.75, color=RED if r["raw_score"] < 0 else BLUE_D, fontweight="bold", zorder=5)

    # Ribbon: Gene -> Cell type
    ct = r["ct_full"]
    y_slot_top = ct_slot_cur[ct]
    y_slot_mid = y_slot_top - unit_h / 2.0
    ct_slot_cur[ct] -= unit_h
    draw_ribbon(ax, X_GENE + 0.110, yl, X_CT, y_slot_mid, ribbon_h * 0.72, unit_h * 0.84,
                color=t_col, alpha=0.40 if r["adrenal_cortex"] or r["tissue"] == "Hypothalamus" else 0.23)

# Right-hand cell-type nodes & labels
for ct in ct_order:
    y_bot, y_top, y_mid, h = ct_spans[ct]
    t = ct_tissue[ct]
    t_col = TISSUE_COL[t]
    cnt = ct_counts[ct]
    ax.add_patch(FancyBboxPatch((X_CT, y_bot), BOX_W, h,
                                boxstyle="round,pad=0.001", facecolor=t_col,
                                edgecolor=NAVY, lw=0.5, zorder=4))
    cnt_str = f"  ({cnt})" if cnt > 1 else ""
    ax.text(X_CT + BOX_W + 0.010, y_mid, f"{ct}{cnt_str}", ha="left", va="center",
            fontsize=6.35, fontweight="bold" if t in ("AdrenalGland", "Hypothalamus") else "normal",
            color=NAVY)

# Compact bottom legend (no redundant top banner)
leg_h = [Line2D([], [], marker="s", color="none", markerfacecolor=TISSUE_COL[t],
                markeredgecolor=NAVY, markeredgewidth=0.45, markersize=5.0, label=TISSUE_LABEL[t])
         for t in ("AdrenalGland", "Ovary", "Breast", "Hypothalamus")]
fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.52, 0.008), ncol=4,
           frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=1.2)

save_standalone_and_a4(fig, OUT_DIR, "suppl_fig4_ag2_flow_remade")
