#!/usr/bin/env python3
"""
Remade Figure 6 (Native A4 — Projected 11-Female Adrenal UMAP + Side-by-Side B & C):
  Row 1 — Panel A: Female 3-organ endocrine-brain schematic (Ovary, Adrenal gland,
          Hypothalamus; no breast) + 3 real multi-donor female UMAPs, with all 10
          additional normal female adrenal donors projected onto the HCA reference UMAP.
  Row 2 — Panel B (Ovary theca interna, n = 12) & Panel C (Adrenal zona reticularis,
          n = 11 females across 4 studies) side-by-side on the same row.
  Row 3 — Panel D: Top AR-expressing neuronal subtypes (neurons only) in female
          hypothalamus (top 10) & cerebral cortex (top 10).

Outputs:
  - fig6_single_cell_remade.pdf / .png / .svg
  - a4_artboards/fig6_single_cell_remade_a4.pdf
"""
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle, Ellipse, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
OUT_DIR = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 6.9,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "axes.labelsize": 6.8,
    "xtick.labelsize": 5.9,
    "ytick.labelsize": 5.9,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY   = "#18181B"
SLATE  = "#4B5563"
MUTED  = "#88898A"
GREY   = "#CFCFD0"
LIGHT  = "#E5E7EB"
RED    = "#DC262F"
CORAL  = "#EE6B72"
AMBER  = "#F6B4B8"
BLUE   = "#16A9E8"
BLUE_D = "#0277BD"
TEAL   = "#16A9E8"
MINT   = "#8ED8F8"
PLUM   = "#7C3AED"
LAV    = "#DDD6FE"
ROSE_P = "#A78BFA"
MINUS  = "\u2212"


def clean_brain_neuron(tissue, raw_ct):
    s = raw_ct.replace(f"{tissue}____", "")
    if tissue == "Hypothalamus":
        s = re.sub(r"^C\d+-\d+\s+", "", s)
        return f"Hyp: {s}"
    parts = s.split("_____")
    name = parts[0]
    region = parts[1] if len(parts) > 1 else ""
    region = region.replace("Primary motor cortex", "M1")
    name = name.replace("L2negative3", "L2\u20133").replace("L3negative5", "L3\u20135")
    name = name.replace("PEnk", "PENK")
    name = name.replace("neuron_inhibitory_", "Inh. ")
    name = name.replace("neuron_excitatory_", "Exc. ")
    name = name.replace("_", " ")
    return f"Ctx: {name} ({region})" if region else f"Ctx: {name}"


def fmt_p_lmm(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"$P$={m}\u00d710$^{{{int(e)}}}$"
    if p < 0.01:
        return f"$P$={p:.3f}"
    return f"$P$={p:.2f}"


def fmt_beta(b):
    sign = "+" if b > 0 else MINUS
    return f"\u03b2={sign}{abs(b):.2f}"


def draw_female_organ_schematic(ax):
    """Draw a sleek pure-vector 3-organ female endocrine-brain axis schematic (no breast)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    cx = 0.41

    ax.add_patch(Ellipse((cx, 0.845), width=0.22, height=0.20, facecolor="#F3F4F6",
                         edgecolor="#9CA3AF", lw=0.9, zorder=1))

    verts = [
        (cx - 0.052, 0.758),
        (cx - 0.052, 0.715), (cx - 0.085, 0.700), (cx - 0.185, 0.672),
        (cx - 0.245, 0.652), (cx - 0.252, 0.560), (cx - 0.238, 0.455),
        (cx - 0.210, 0.455), (cx - 0.190, 0.550), (cx - 0.168, 0.575),
        (cx - 0.162, 0.490), (cx - 0.135, 0.415), (cx - 0.132, 0.360),
        (cx - 0.132, 0.290), (cx - 0.215, 0.225), (cx - 0.210, 0.115),
        (cx - 0.205, 0.070), (cx - 0.195, 0.045), (cx - 0.185, 0.035),
        (cx + 0.185, 0.035),
        (cx + 0.195, 0.045), (cx + 0.205, 0.070), (cx + 0.210, 0.115),
        (cx + 0.215, 0.225), (cx + 0.132, 0.290), (cx + 0.132, 0.360),
        (cx + 0.135, 0.415), (cx + 0.162, 0.490), (cx + 0.168, 0.575),
        (cx + 0.190, 0.550), (cx + 0.210, 0.455), (cx + 0.238, 0.455),
        (cx + 0.252, 0.560), (cx + 0.245, 0.652), (cx + 0.185, 0.672),
        (cx + 0.085, 0.700), (cx + 0.052, 0.715), (cx + 0.052, 0.758),
        (cx - 0.052, 0.758),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor="#F3F4F6",
                           edgecolor="#9CA3AF", lw=0.9, zorder=1))

    # Brain + Hypothalamus (BLUE)
    ax.add_patch(Ellipse((cx - 0.032, 0.870), 0.095, 0.090, facecolor="#D6F0FC",
                         edgecolor=BLUE, lw=0.65, zorder=2))
    ax.add_patch(Ellipse((cx + 0.032, 0.870), 0.095, 0.090, facecolor="#D6F0FC",
                         edgecolor=BLUE, lw=0.65, zorder=2))
    ax.add_patch(Circle((cx, 0.838), 0.036, facecolor=BLUE, edgecolor="white", lw=0.7, alpha=0.30, zorder=3))
    ax.add_patch(Circle((cx, 0.838), 0.020, facecolor=BLUE, edgecolor=NAVY, lw=0.6, zorder=4))

    # Adrenal glands atop kidneys (RED)
    for sgn in (-1, 1):
        kx = cx + sgn * 0.068
        ky = 0.395
        ax.add_patch(Ellipse((kx, ky), 0.056, 0.078, angle=sgn * 12,
                             facecolor="#E5E7EB", edgecolor="#9CA3AF", lw=0.55, zorder=2))
        tri = Path([
            (kx - 0.028, ky + 0.028),
            (kx + sgn * 0.004, ky + 0.068),
            (kx + 0.028, ky + 0.028),
            (kx - 0.028, ky + 0.028),
        ], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY])
        ax.add_patch(PathPatch(tri, facecolor=RED, edgecolor=NAVY, lw=0.55, zorder=4))

    # Ovaries + uterus (PLUM)
    ut = Path([
        (cx - 0.036, 0.215), (cx + 0.036, 0.215),
        (cx + 0.014, 0.145), (cx - 0.014, 0.145),
        (cx - 0.036, 0.215),
    ], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY])
    ax.add_patch(PathPatch(ut, facecolor="#EDE9FE", edgecolor="#A78BFA", lw=0.55, zorder=2))
    for sgn in (-1, 1):
        ox = cx + sgn * 0.088
        oy = 0.195
        ax.plot([cx + sgn * 0.034, ox - sgn * 0.015], [0.210, oy + 0.010],
                color="#A78BFA", lw=0.85, zorder=2)
        ax.add_patch(Ellipse((ox, oy), 0.060, 0.042, angle=-sgn * 15,
                             facecolor=PLUM, edgecolor=NAVY, lw=0.55, zorder=4))
        ax.add_patch(Circle((ox - sgn * 0.008, oy), 0.009, facecolor="#F3E8FF",
                            edgecolor="none", zorder=5))

    arr = FancyArrowPatch((0.160, 0.215), (0.160, 0.840),
                          connectionstyle="arc3,rad=-0.16",
                          arrowstyle="-|>,head_length=3.8,head_width=2.3",
                          color=NAVY, lw=0.9, zorder=5)
    ax.add_patch(arr)
    ax.text(0.028, 0.525, "Endocrine T\n\u2192 Brain AR", rotation=90,
            ha="center", va="center", fontsize=5.5, fontweight="bold",
            color=NAVY, linespacing=1.15)

    callouts = [
        ((cx + 0.024, 0.838), (0.635, 0.860), "Hypothalamus", "AR+ sleep neurons",  BLUE_D),
        ((cx + 0.094, 0.442), (0.635, 0.455), "Adrenal",      "Cortical androgens", RED),
        ((cx + 0.118, 0.195), (0.635, 0.190), "Ovary",        "De novo synthesis",  PLUM),
    ]
    for (x0, y0), (x1, y1), title, sub, col in callouts:
        ax.plot([x0, x1 - 0.02], [y0, y1], color=col, lw=0.8, ls="-", zorder=4)
        ax.scatter(x1 - 0.02, y1, s=11, facecolor=col, edgecolor="none", zorder=5)
        ax.text(x1, y1 + 0.012, title, ha="left", va="bottom",
                fontsize=6.1, fontweight="bold", color=col)
        ax.text(x1, y1 - 0.006, sub, ha="left", va="top",
                fontsize=5.1, color=SLATE)


# =============================================================================
# LOAD DATA
# =============================================================================
umap_df = pd.read_csv(os.path.join(OUT_DIR, "data_cache/hca_4tissue_umap.csv"))
adr_proj_umap = pd.read_csv(os.path.join(OUT_DIR, "data_cache/adrenal_11donor_projected_umap.csv"))

# Ovary theca interna (n = 12 donors)
pb = pd.read_csv(os.path.join(OUT_DIR, "data_cache/pseudobulk_ovary_breast.csv"))
pb_ti = pb[(pb["tissue"] == "Ovary") & (pb["cell_type"] == "theca_interna") & (pb["n_cells"] >= 10)].copy()
lmm = pd.read_csv(os.path.join(OUT_DIR, "data_cache/sc_lmer_results.tsv"), sep="\t")
lmm_ti = lmm[(lmm["tissue"] == "Ovary") & (lmm["cell_type"] == "theca_interna") & (lmm["note"] == "all_donors")].set_index("gene")
GENES_OV = ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2"]

# Adrenal zona reticularis (n = 11 females across 4 studies)
ad_pb = pd.read_csv(os.path.join(OUT_DIR, "data_cache/adrenal_female_pseudobulk.csv"))
ad_zr = ad_pb[ad_pb["zone"] == "ZR"].copy()
ad_lmm = pd.read_csv(os.path.join(OUT_DIR, "data_cache/adrenal_female_lmer_results.tsv"), sep="\t")
ad_bin = ad_lmm[(ad_lmm["cohort"] == "All_11F_binary") & (ad_lmm["zone"] == "ZR")].set_index("gene")

# Brain AR+ neurons only
htc_f = pd.read_csv(os.path.join(BASE, "HTC/HTC_female_final_thresh_included_initiald005thresh_excluded015.csv"))
ar_f = htc_f[htc_f["Hormone"] == "testosterone"].copy()
hyp_neurons = ar_f[(ar_f["tissue"] == "Hypothalamus") &
                   (ar_f["Celltype_unique"].str.contains("GLU|GABA|Cholin", case=False, regex=True))].sort_values("Strength", ascending=False).head(10).copy()
ctx_neurons = ar_f[(ar_f["tissue"] == "CerebralCortex") &
                   (ar_f["Celltype_unique"].str.contains("____neuron_", regex=False))].sort_values("Strength", ascending=False).head(10).copy()
brain_sub = pd.concat([hyp_neurons, ctx_neurons], ignore_index=True).sort_values("Strength", ascending=True).reset_index(drop=True)

# =============================================================================
# FIGURE LAYOUT: EXACT A4 PORTRAIT (8.268 x 11.693 in) — 3 BALANCED ROWS
#   Row 1 (Panel A): 3-organ schematic + 3 multi-donor UMAPs (Adrenal projected!)
#   Row 2 (Panels B & C side-by-side): Ovary theca interna + Adrenal ZR lmer
#   Row 3 (Panel D): Top AR-expressing brain neurons only
# =============================================================================
fig = plt.figure(figsize=(8.268, 11.693), facecolor="white")

# Row 1 (Panel A)
axA_org = fig.add_axes([0.028, 0.725, 0.265, 0.238])
axU_ov  = fig.add_axes([0.318, 0.778, 0.206, 0.162])
axU_ad  = fig.add_axes([0.547, 0.778, 0.206, 0.162])
axU_hy  = fig.add_axes([0.776, 0.778, 0.206, 0.162])

# Row 2 (Panels B & C side-by-side on the SAME row)
axB = fig.add_axes([0.092, 0.445, 0.390, 0.215])
axC = fig.add_axes([0.568, 0.445, 0.412, 0.215])

# Row 3 (Panel D: Top AR+ brain neuronal subtypes)
axD = fig.add_axes([0.320, 0.052, 0.654, 0.285])

# =============================================================================
# PANEL A: 3-Organ Schematic + 3 Real Multi-Donor UMAPs (Adrenal = 11F Projected)
# =============================================================================
draw_female_organ_schematic(axA_org)

SLEEP_NEURONS = {
    "posterior_Glutamatergic_neuron", "middle_Glutamatergic_neuron",
    "middle_GABAergic_neuron", "middle_GABAergic_Glutamatergic_neuron",
    "anterior_GABAergic_neuron", "anterior_Cholinergic_neuron",
}


def finish_umap_frame(axU, title, sub_txt, accent, leg_items):
    axU.set_xticks([]); axU.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        axU.spines[sp].set_visible(True)
        axU.spines[sp].set_color(LIGHT)
        axU.spines[sp].set_linewidth(0.75)
    axU.plot([0, 1], [1.0, 1.0], transform=axU.transAxes, color=accent, lw=2.1,
             solid_capstyle="butt", clip_on=False)
    axU.text(0.0, 1.028, title, transform=axU.transAxes, ha="left", va="bottom",
             fontsize=6.8, fontweight="bold", color=accent)
    axU.text(1.0, 1.028, sub_txt, transform=axU.transAxes, ha="right", va="bottom",
             fontsize=4.9, color=SLATE)
    axU.annotate("", xy=(0.22, 0.06), xytext=(0.045, 0.06), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.14",
                                 color=NAVY, lw=0.6, mutation_scale=7.5))
    axU.annotate("", xy=(0.045, 0.23), xytext=(0.045, 0.06), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.14",
                                 color=NAVY, lw=0.6, mutation_scale=7.5))
    axU.text(0.135, 0.015, "UMAP1", transform=axU.transAxes, ha="center", va="bottom",
             fontsize=4.3, color=SLATE)
    axU.text(0.014, 0.145, "UMAP2", transform=axU.transAxes, ha="left", va="center",
             rotation=90, fontsize=4.3, color=SLATE)
    axU.legend(handles=leg_items, loc="upper left", bbox_to_anchor=(-0.03, -0.02),
               frameon=False, fontsize=5.15, handletextpad=0.18, labelspacing=0.14,
               borderpad=0.08, ncol=1)


# 1) Ovary UMAP
for axU, t_key, title, sub_txt, accent, groups in [
    (axU_ov, "Ovary", "Ovary", "122.5k cells (n=13)", PLUM, [
        ("Theca interna", {"theca_interna"}, PLUM, 2.1, 4),
        ("Granulosa",     {"granulosa_cell"}, ROSE_P, 1.4, 3),
        ("Theca stroma",  {"theca_stroma_cell"}, LAV, 0.85, 2),
    ]),
    (axU_hy, "Hypothalamus", "Hypothalamus", "182.4k nuclei (n=5)", BLUE_D, [
        ("AR+ sleep neurons", SLEEP_NEURONS, BLUE, 1.4, 4),
        ("Microglia & OPC",   {"microglia", "oligodendrocyte_precursor_cell"}, MINT, 1.25, 3),
    ]),
]:
    sub = umap_df[umap_df["tissue"] == t_key]
    xlo, xhi = np.percentile(sub["umap1"], [0.5, 99.5])
    ylo, yhi = np.percentile(sub["umap2"], [0.5, 99.5])
    xpad, ypad = 0.08 * (xhi - xlo), 0.08 * (yhi - ylo)
    hl_all = set().union(*[g[1] for g in groups])
    bg = sub[~sub["cell_type"].isin(hl_all)]
    axU.scatter(bg["umap1"], bg["umap2"], s=0.75, c="#DDE3EA", edgecolor="none",
                alpha=0.55, rasterized=True, zorder=1)
    for lbl, ct_set, col, sz, zo in sorted(groups, key=lambda x: x[4]):
        fg = sub[sub["cell_type"].isin(ct_set)]
        axU.scatter(fg["umap1"], fg["umap2"], s=sz, c=col, edgecolor="none",
                    alpha=0.88, rasterized=True, zorder=zo)
    axU.set_xlim(xlo - xpad, xhi + xpad)
    axU.set_ylim(ylo - ypad, yhi + ypad)
    leg_i = [Line2D([], [], marker="o", color="none", markerfacecolor=col,
                    markeredgecolor="none", markersize=3.8, label=lbl)
             for lbl, _, col, _, _ in groups]
    finish_umap_frame(axU, title, sub_txt, accent, leg_i)

# 2) Adrenal UMAP: HCA female reference silhouette + 10 projected normal female donors!
ref_ad = adr_proj_umap[adr_proj_umap["source"] == "HCA_ref"]
prj_ad = adr_proj_umap[adr_proj_umap["source"] == "Projected_10F"]
xlo, xhi = np.percentile(ref_ad["umap1"], [0.5, 99.5])
ylo, yhi = np.percentile(ref_ad["umap2"], [0.5, 99.5])
xpad, ypad = 0.08 * (xhi - xlo), 0.08 * (yhi - ylo)

# Faint HCA reference contour/silhouette underneath
axU_ad.scatter(ref_ad["umap1"], ref_ad["umap2"], s=1.0, c="#D5DCE4", edgecolor="none",
               alpha=0.45, rasterized=True, zorder=1)
# Non-cortical projected cells in very soft grey
prj_bg = prj_ad[~prj_ad["zone"].isin(["ZR", "ZF", "ZG"])]
axU_ad.scatter(prj_bg["umap1"], prj_bg["umap2"], s=0.55, c="#CBD5E1", edgecolor="none",
               alpha=0.40, rasterized=True, zorder=2)
# Projected cortical zones (10 additional female donors: ENCODE4, Kastriti 2026, Iwahashi 2024)
for z_code, col, sz, zo in [("ZG", AMBER, 1.15, 3), ("ZF", CORAL, 1.05, 4), ("ZR", RED, 1.35, 5)]:
    sub_z = prj_ad[prj_ad["zone"] == z_code]
    axU_ad.scatter(sub_z["umap1"], sub_z["umap2"], s=sz, c=col, edgecolor="none",
                   alpha=0.82, rasterized=True, zorder=zo)
axU_ad.set_xlim(xlo - xpad, xhi + xpad)
axU_ad.set_ylim(ylo - ypad, yhi + ypad)

leg_ad = [
    Line2D([], [], marker="o", color="none", markerfacecolor=RED,     markeredgecolor="none", markersize=3.8, label="Zona reticularis (10 proj.)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=CORAL,   markeredgecolor="none", markersize=3.8, label="Zona fasciculata (10 proj.)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=AMBER,   markeredgecolor="none", markersize=3.8, label="Zona glomerulosa (10 proj.)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="#CBD5E1", markeredgecolor="none", markersize=3.5, label="HCA ref. (n=1) & stroma"),
]
finish_umap_frame(axU_ad, "Adrenal gland", "73.1k cells (n=11; 10 proj.)", RED, leg_ad)

# =============================================================================
# PANEL B (Row 2 Left): Ovary Theca Interna Collapse (n = 12)
# =============================================================================
ROLES_OV = ["Chol.\nimport", "Side-\nchain", "17\u03b1-OH", "Cofactor", "3\u03b2-HSD"]
rng_b = np.random.default_rng(42)
PMID_SHAPES = {36599970: "o", 31320652: "s", 36543131: "^"}

for xi, g in enumerate(GENES_OV):
    sub = pb_ti[pb_ti["gene"] == g]
    lt = sub[sub["menopause"] == "<50"]
    ge = sub[sub["menopause"] == ">=50"]
    lr = lmm_ti.loc[g]
    beta_lmm = float(lr["beta_ge50_vs_lt50"])
    p_lmm = float(lr["p_value"])

    for grp_df, xoff, col in [(lt, -0.18, MUTED), (ge, +0.18, RED)]:
        vals = grp_df["mean_expr"].values
        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        axB.plot([xi + xoff, xi + xoff], [q25, q75], color=col, lw=1.25, alpha=0.65, zorder=2)
        axB.plot([xi + xoff - 0.11, xi + xoff + 0.11], [med, med], color=NAVY, lw=1.6, zorder=4)
        jit = rng_b.uniform(-0.05, 0.05, size=len(grp_df))
        for j_idx, (_, dr) in enumerate(grp_df.iterrows()):
            mk = PMID_SHAPES.get(int(dr["PMID"]), "o")
            axB.scatter(xi + xoff + jit[j_idx], dr["mean_expr"], marker=mk, s=22,
                        facecolor=col, edgecolor=NAVY, lw=0.45, alpha=0.92, zorder=3)

    ymax_g = max(sub["mean_expr"].max(), 0.28)
    axB.text(xi, ymax_g + 0.16, f"{fmt_beta(beta_lmm)}\n{fmt_p_lmm(p_lmm)}",
             ha="center", va="bottom", fontsize=5.2, fontweight="bold",
             color=RED, linespacing=1.08)

axB.set_xticks(range(len(GENES_OV)))
axB.set_xticklabels([f"$\\it{{{g}}}$\n{role}" for g, role in zip(GENES_OV, ROLES_OV)],
                    fontsize=5.8, linespacing=1.05)
axB.set_xlim(-0.55, len(GENES_OV) - 0.45)
axB.set_ylim(-0.14, 4.35)
axB.set_yticks([0, 1, 2, 3, 4])
axB.set_ylabel("Donor mean expression\n(log-norm. in theca interna)", labelpad=3)
axB.set_title("Ovary theca interna: de novo collapse (n = 12)",
              fontsize=7.3, fontweight="bold", color=PLUM, loc="left", pad=7)

legB_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY,
           markeredgewidth=0.5, markersize=4.4, label="<50 y (Guahmich, n=4)"),
    Line2D([], [], marker="^", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.5, markersize=4.4, label="\u226550 y (Lengyel, n=3)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.5, markersize=4.2, label="\u226550 y (Fan, n=5)"),
    Line2D([], [], color=NAVY, lw=1.55, label="Median (IQR); REML lmer"),
]
axB.legend(handles=legB_h, loc="upper left", bbox_to_anchor=(-0.06, -0.18),
           ncol=2, frameon=False, fontsize=5.3, handletextpad=0.25, columnspacing=1.0,
           labelspacing=0.22)

# =============================================================================
# PANEL C (Row 2 Right): Adrenal Zona Reticularis (n = 11 females, 4 studies)
# =============================================================================
GENES_C = ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1"]
ROLES_C = ["Chol.\nimport", "Side-\nchain", "17\u03b1-OH", "Cofactor", "3\u03b2-HSD", "DHEA-S\nsulfation"]
ASSAY_SHAPES = {"snRNA": "o", "scRNA": "s"}

axC.axvspan(4.52, 5.52, facecolor="#FDF2F3", edgecolor="none", zorder=0)
axC.axvline(4.52, color=GREY, lw=0.85, ls="--", zorder=1)

rng_c = np.random.default_rng(77)
for xi, g in enumerate(GENES_C):
    sub = ad_zr[ad_zr["gene"] == g]
    lt = sub[sub["age_group"] == "<50"]
    ge = sub[sub["age_group"] == ">=50"]
    lr_b = ad_bin.loc[g]
    beta_b = float(lr_b["beta"])
    p_b    = float(lr_b["p_value"])

    for grp_df, xoff, col in [(lt, -0.18, MUTED), (ge, +0.18, RED)]:
        vals = grp_df["mean_expr"].values
        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        axC.plot([xi + xoff, xi + xoff], [q25, q75], color=col, lw=1.25, alpha=0.65, zorder=2)
        axC.plot([xi + xoff - 0.11, xi + xoff + 0.11], [med, med], color=NAVY, lw=1.6, zorder=4)
        jit = rng_c.uniform(-0.05, 0.05, size=len(grp_df))
        for j_idx, (_, dr) in enumerate(grp_df.iterrows()):
            mk = ASSAY_SHAPES.get(dr["assay"], "o")
            axC.scatter(xi + xoff + jit[j_idx], dr["mean_expr"], marker=mk, s=22,
                        facecolor=col, edgecolor=NAVY, lw=0.45, alpha=0.92, zorder=3)

    ymax_g = max(sub["mean_expr"].max(), 0.4)
    if g == "SULT2A1":
        axC.text(xi, ymax_g + 0.24, f"{fmt_beta(beta_b)}\n{fmt_p_lmm(p_b)}",
                 ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                 color=RED, linespacing=1.08)
    else:
        axC.text(xi, ymax_g + 0.22, f"NS\n({fmt_p_lmm(p_b)})",
                 ha="center", va="bottom", fontsize=5.0, color=MUTED, linespacing=1.06)

axC.set_xticks(range(len(GENES_C)))
axC.set_xticklabels([f"$\\it{{{g}}}$\n{role}" for g, role in zip(GENES_C, ROLES_C)],
                    fontsize=5.55, linespacing=1.05)
axC.get_xticklabels()[-1].set_color(RED)
axC.get_xticklabels()[-1].set_fontweight("bold")
axC.set_xlim(-0.55, len(GENES_C) - 0.45)
axC.set_ylim(-0.18, 6.15)
axC.set_yticks([0, 2, 4, 6])
axC.set_ylabel("Donor mean expression\n(log1p CP10K in adrenal ZR)", labelpad=3)
axC.set_title("Adrenal ZR: de novo preserved, $\\it{SULT2A1}$ declines (n = 11)",
              fontsize=7.1, fontweight="bold", color=RED, loc="left", pad=7)

legC_h = [
    Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY,
           markeredgewidth=0.5, markersize=4.4, label="<50 y (n=5)"),
    Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.5, markersize=4.4, label="\u226550 y (n=6)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.65, markersize=4.4, label="snRNA (ENCODE4, Le Floch)"),
    Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.65, markersize=4.2, label="scRNA (Kastriti, Iwahashi)"),
]
axC.legend(handles=legC_h, loc="upper left", bbox_to_anchor=(-0.06, -0.18),
           ncol=2, frameon=False, fontsize=5.3, handletextpad=0.25, columnspacing=1.0,
           labelspacing=0.22)

# =============================================================================
# PANEL D (Row 3): Top AR-expressing NEURONAL subtypes (Hypothalamus & Cortex)
# =============================================================================
yD = np.arange(len(brain_sub))
bar_cols = [BLUE if t == "Hypothalamus" else MUTED for t in brain_sub["tissue"]]
axD.grid(axis="x", color="#F3F4F6", lw=0.5, zorder=0)
axD.barh(yD, brain_sub["Strength"], height=0.68, color=bar_cols, edgecolor=NAVY,
         lw=0.45, alpha=0.94, zorder=2)

for i, r in brain_sub.iterrows():
    if i >= len(brain_sub) - 4:
        col_txt = BLUE_D if r["tissue"] == "Hypothalamus" else SLATE
        axD.text(r["Strength"] + 0.015, i, f"{r['Strength']:.2f}", va="center", ha="left",
                 fontsize=5.4, fontweight="bold", color=col_txt)

labels_D = [clean_brain_neuron(r["tissue"], r["Celltype_unique"]) for _, r in brain_sub.iterrows()]
axD.set_yticks(yD, labels_D, fontsize=5.4)
for lbl, t in zip(axD.get_yticklabels(), brain_sub["tissue"]):
    if t == "Hypothalamus":
        lbl.set_color(BLUE_D); lbl.set_fontweight("bold")
    else:
        lbl.set_color(NAVY)

axD.set_xlim(0, 1.22)
axD.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2])
axD.set_ylim(-0.7, len(brain_sub) - 0.3)
axD.set_xlabel("Normalised $\\it{AR}$ expression (Hormone2Cell strength)", labelpad=3)
axD.set_title("Top $\\it{AR}$-expressing neuronal subtypes in female hypothalamus (top 10) & cerebral cortex (top 10)",
              fontsize=7.3, fontweight="bold", color=NAVY, loc="left", pad=5)

legD_h = [
    Line2D([], [], marker="s", color="none", markerfacecolor=BLUE, markeredgecolor=NAVY,
           markeredgewidth=0.45, markersize=5.0, label="Hypothalamus (neurons)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY,
           markeredgewidth=0.45, markersize=5.0, label="Cerebral cortex (neurons)"),
]
axD.legend(handles=legD_h, loc="lower right", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.95, fontsize=5.8, handletextpad=0.3, borderpad=0.35)

# ---- Bold panel letters (clean lowercase Nature/PMC11586400 style) ----------
for tag, (xf, yf) in [("a", (0.015, 0.978)), ("b", (0.015, 0.692)),
                      ("c", (0.498, 0.692)), ("d", (0.015, 0.365))]:
    fig.text(xf, yf, tag, fontsize=11.2, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig6_single_cell_remade")
