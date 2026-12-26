#!/usr/bin/env python3
"""
Remade Figure 5 (Single-row 3-panel A + B + C, full A4 width):
  - Panel A: Clean Mendelian randomisation (MR) study-design schematic showing
             germline SNP instruments bypassing confounders, with exact GWAS
             sample sizes for female exposures (Ruth et al. 2020) and both
             insomnia outcome cohorts (FinnGen R13 & UKB Female).
  - Panel B: Two-sample MR forest plot + aligned table on liability SD scale
             (1000G EUR, r² < 0.001, 10 Mb, P < 5e-8, female exposures):
             FinnGen R13, FinnGen R13 MVMR adjusted for SHBG (bioavailable T),
             UKB Female (MRlap-corrected), and meta-analysis.
  - Panel C: SNP-level scatter for Bioavailable T (F) -> FinnGen R13 Insomnia
             (SNP count and leave-one-out summary read from the result tables).

All estimates are read from the pipeline outputs (no hard-coded results);
the meta-analysis is taken from mr_r13_meta.tsv (04_run_r13_coloc_mvmr_ldsc.py).

Outputs: fig5_mr_remade.{pdf,png,svg} and a4_artboards/fig5_mr_remade_a4.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, FancyArrowPatch, FancyBboxPatch, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE      = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
CACHE_DIR = os.path.join(BASE, "remade_figures/data_cache")
RAW_CACHE = os.environ.get("MR_CACHE_DIR", "./cache/mr_validation")
R13_CACHE = os.environ.get("MR_R13_CACHE_DIR", "./cache/mr_r13")
OUT_DIR   = os.path.join(BASE, "remade_figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 6.6,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "axes.labelsize": 6.3,
    "xtick.labelsize": 5.6,
    "ytick.labelsize": 5.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY   = "#1E293B"
SLATE  = "#475569"
MUTED  = "#64748B"
GREY   = "#CBD5E1"
LIGHT  = "#E2E8F0"
BAND   = "#F8FAFC"
RED    = "#C83E4D"
BLUE   = "#2B5C8F"
TEAL   = "#2E7D6B"
PLUM   = "#7E57A0"
MINUS  = "\u2212"


def fmt_num(x, dec=3):
    s = f"{abs(x):.{dec}f}"
    return (MINUS + s) if x < 0 else s


def fmt_ci(b, lo, hi, dec=3):
    return f"{fmt_num(b, dec)} ({fmt_num(lo, dec)} to {fmt_num(hi, dec)})"


def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times 10^{{{int(e)}}}$"
    if p < 0.05:
        return f"{p:.3f}"
    return f"{p:.2f}"


def draw_ci_point(ax, x, y, lo, hi, fill_color, edge_color=NAVY, marker="s", size=22, lw=0.88):
    ax.hlines(y, lo, hi, color=NAVY, lw=lw, zorder=2)
    ax.scatter(x, y, marker=marker, s=size, facecolor=fill_color, edgecolor=edge_color, lw=0.58, zorder=3)


# ---- Load validated FinnGen R13 & UKB Female tables -------------------------
r13_fwd  = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_forward.tsv"), sep="\t")
r13_loo  = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_loo.tsv"), sep="\t")
r13_mv   = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_mvmr.tsv"), sep="\t")
meta     = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_meta.tsv"), sep="\t").set_index("exposure")
u_bio_13 = pd.read_csv(os.path.join(R13_CACHE, "univ_harm_BioT_FG_R13.tsv"), sep="\t")

LOGOR_TO_LIAB = float(meta["logor_to_liab"].iloc[0])  # threshold-model log-OR -> liability SD


def build_exposure_rows(exp_name, tag):
    r_fg_all = r13_fwd[(r13_fwd["exposure"] == exp_name) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                       (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")].iloc[0]
    m = meta.loc[exp_name]
    b_fg, se_fg = m["b_fg13_liab"], m["se_fg13_liab"]
    b_uk, se_uk = m["b_ukb_liab"], m["se_ukb_liab"]
    b_meta, se_meta, p_meta = m["b_meta_liab"], m["se_meta_liab"], m["p_meta"]

    rows = [
        dict(label="FinnGen R13 (IVW)", nsnp=int(r_fg_all["nsnp"]),
             b=b_fg, lo=b_fg - 1.96 * se_fg, hi=b_fg + 1.96 * se_fg, pval=r_fg_all["pval"],
             shape="s", is_meta=False),
    ]
    if tag == "BioT":
        r_fg_nos = r13_fwd[(r13_fwd["exposure"] == exp_name) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                           (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "Excl. chr17 SHBG +-2Mb") &
                           (r13_fwd["method"] == "IVW")].iloc[0]
        b_fn = r_fg_nos["b"] * LOGOR_TO_LIAB; se_fn = r_fg_nos["se"] * LOGOR_TO_LIAB
        rows.append(dict(label="FinnGen (excl. chr17 SHBG)", nsnp=int(r_fg_nos["nsnp"]),
                         b=b_fn, lo=b_fn - 1.96 * se_fn, hi=b_fn + 1.96 * se_fn, pval=r_fg_nos["pval"],
                         shape="s", is_meta=False))
        r_mv = r13_mv[(r13_mv["model"] == "BioT_SHBG") & (r13_mv["exposure"] == "BioT")].iloc[0]
        b_mv = r_mv["b"] * LOGOR_TO_LIAB; se_mv = r_mv["se"] * LOGOR_TO_LIAB
        rows.append(dict(label="FinnGen MVMR (adj. SHBG)", nsnp=int(r_mv["K"]),
                         b=b_mv, lo=b_mv - 1.96 * se_mv, hi=b_mv + 1.96 * se_mv, pval=r_mv["pval"],
                         shape="s", is_meta=False))
    rows.extend([
        dict(label="UKB Female (MRlap)", nsnp=int(m["nsnp_ukb"]),
             b=b_uk, lo=b_uk - 1.96 * se_uk, hi=b_uk + 1.96 * se_uk, pval=m["p_ukb"],
             shape="o", is_meta=False),
        dict(label="Combined meta-analysis", nsnp=None,
             b=b_meta, lo=b_meta - 1.96 * se_meta, hi=b_meta + 1.96 * se_meta, pval=p_meta,
             shape="D", is_meta=True),
    ])
    return rows


# ---- Single-row A4-width 3-panel canvas (8.268 x 3.85 in) -------------------
fig = plt.figure(figsize=(8.268, 3.85), facecolor="white")

# Panel A: MR DAG schematic with exact GWAS Ns [0.012..0.228]
axS = fig.add_axes([0.012, 0.075, 0.216, 0.845])
# Panel B: Forest axis at [0.432..0.548], labels left [0.246..0.422], table right [0.558..0.728]
axB = fig.add_axes([0.432, 0.210, 0.116, 0.695])
# Panel C: SNP scatter cleanly on the same row [0.800..0.988]
axC = fig.add_axes([0.800, 0.210, 0.188, 0.625])

# =============================================================================
# PANEL A: MR DAG SCHEMATIC (germline SNPs -> Exposure -> Outcome; Confounders)
# =============================================================================
axS.set_xlim(0, 1); axS.set_ylim(0, 1); axS.axis("off")

# 3 crisp grey SNP boxes across the top (centred over the Exposure box x = 0.02..0.78 -> cx = 0.40)
snp_cx = [0.145, 0.400, 0.655]
snp_lbls = [r"SNP$_1$", r"SNP$_2$", r"SNP$_n$"]
snp_w, snp_h, snp_y = 0.215, 0.088, 0.865

for sx, slbl in zip(snp_cx, snp_lbls):
    axS.add_patch(FancyBboxPatch(
        (sx - snp_w / 2, snp_y), snp_w, snp_h,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor="#7F8C9A", edgecolor="none", zorder=3,
    ))
    axS.text(sx, snp_y + snp_h / 2, slbl, ha="center", va="center",
             fontsize=6.1, fontweight="bold", color="white", zorder=4)

# Thin delicate orthogonal arrows from SNP1, SNP2, SNPn into Exposure box top (y = 0.728)
exp_top = 0.730
def thin_arrow(x0, y0, x1, y1):
    axS.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=7.5,
        color=MUTED, lw=0.80, shrinkA=0, shrinkB=0, zorder=2,
    ))

# SNP1 elbow
axS.plot([0.145, 0.145, 0.265], [snp_y - 0.008, 0.798, 0.798], color=MUTED, lw=0.80, zorder=2)
thin_arrow(0.265, 0.798, 0.265, exp_top)
# SNP2 straight
thin_arrow(0.400, snp_y - 0.008, 0.400, exp_top)
# SNPn elbow
axS.plot([0.655, 0.655, 0.535], [snp_y - 0.008, 0.798, 0.798], color=MUTED, lw=0.80, zorder=2)
thin_arrow(0.535, 0.798, 0.535, exp_top)

# Exposure box (crimson red, UK Biobank female hormones + exact GWAS Ns)
exp_x, exp_y, exp_w, exp_h = 0.03, 0.485, 0.74, 0.238
axS.add_patch(FancyBboxPatch(
    (exp_x, exp_y), exp_w, exp_h,
    boxstyle="round,pad=0.008,rounding_size=0.025",
    facecolor=RED, edgecolor="none", zorder=3,
))
axS.text(exp_x + exp_w / 2, exp_y + exp_h - 0.038, "UK Biobank female GWAS",
         ha="center", va="center", fontsize=5.85, fontweight="bold", color="white", zorder=4)
axS.text(exp_x + exp_w / 2, exp_y + 0.118, "Bioavail. T (N = 188,507)",
         ha="center", va="center", fontsize=5.35, color="#FFF1F2", zorder=4)
axS.text(exp_x + exp_w / 2, exp_y + 0.058, "Total T (N = 230,454)",
         ha="center", va="center", fontsize=5.35, color="#FFF1F2", zorder=4)

# Thick vertical MR arrow (matching attached reference style!)
axS.add_patch(FancyArrow(
    0.400, 0.466, 0.0, -0.155,
    width=0.145, head_width=0.255, head_length=0.056,
    length_includes_head=True, facecolor="#8C96A2", edgecolor="none", zorder=3,
))
axS.text(0.400, 0.405, "MR", ha="center", va="center",
         fontsize=6.9, fontweight="bold", color="white", zorder=4)

# Outcome box (clean blue, BOTH Insomnia GWAS cohorts + exact Ns)
out_x, out_y, out_w, out_h = 0.03, 0.045, 0.74, 0.250
axS.add_patch(FancyBboxPatch(
    (out_x, out_y), out_w, out_h,
    boxstyle="round,pad=0.008,rounding_size=0.025",
    facecolor=BLUE, edgecolor="none", zorder=3,
))
axS.text(out_x + out_w / 2, out_y + out_h - 0.038, "Insomnia GWAS",
         ha="center", va="center", fontsize=6.0, fontweight="bold", color="white", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.150, "FinnGen R13 (N = 483,667)",
         ha="center", va="center", fontsize=5.35, fontweight="bold", color="#EFF6FF", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.100, "50,165 cases / 433,501 ctrl",
         ha="center", va="center", fontsize=5.0, color="#DBEAFE", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.042, "UKB Female (N = 193,987)",
         ha="center", va="center", fontsize=5.35, fontweight="bold", color="#EFF6FF", zorder=4)

# Right-side vertical Confounders box + delicate orthogonal arrows to Exposure & Outcome
cnf_x, cnf_y, cnf_w, cnf_h = 0.855, 0.240, 0.132, 0.305
axS.add_patch(FancyBboxPatch(
    (cnf_x, cnf_y), cnf_w, cnf_h,
    boxstyle="round,pad=0.006,rounding_size=0.022",
    facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=0.65, zorder=3,
))
axS.text(cnf_x + cnf_w / 2, cnf_y + cnf_h / 2, "Confounders",
         ha="center", va="center", rotation=-90,
         fontsize=5.7, fontweight="bold", color=SLATE, zorder=4)

# Top bracket from Confounders into Exposure right edge
axS.plot([cnf_x + cnf_w / 2, cnf_x + cnf_w / 2], [cnf_y + cnf_h + 0.008, exp_y + exp_h / 2],
         color=MUTED, lw=0.80, zorder=2)
thin_arrow(cnf_x + cnf_w / 2, exp_y + exp_h / 2, exp_x + exp_w + 0.012, exp_y + exp_h / 2)

# Bottom bracket from Confounders into Outcome right edge
axS.plot([cnf_x + cnf_w / 2, cnf_x + cnf_w / 2], [cnf_y - 0.008, out_y + out_h / 2],
         color=MUTED, lw=0.80, zorder=2)
thin_arrow(cnf_x + cnf_w / 2, out_y + out_h / 2, out_x + out_w + 0.012, out_y + out_h / 2)

# =============================================================================
# PANEL B: Forest plot + aligned table (strict EUR r² < 0.001, liability SD)
# =============================================================================
trB = axB.get_yaxis_transform()
# In axB axes-x coordinates (width = 0.116 of fig, left = 0.432):
# fig_x = 0.432 + x_ax * 0.116
LEFT_HDR = -1.62   # fig_x = 0.244
LEFT_SUB = -1.55   # fig_x = 0.252
COL_SNPS = 1.24    # fig_x = 0.576 (right-aligned)
COL_CI   = 1.35    # fig_x = 0.589 (left-aligned)
COL_P    = 2.40    # fig_x = 0.710 (left-aligned)
RULE_END = 2.66    # fig_x = 0.741

EXPOSURES = [
    ("Bioavailable T (F)", "BioT",   "Bioavailable T (female)"),
    ("Total T (F)",        "TotalT", "Total T (female)"),
]

row_specs = []
band_spans = []
y = 0.0
for exp_idx, (exp_key, tag, exp_label) in enumerate(EXPOSURES):
    y_start = y - 0.44
    row_specs.append(("header", y, exp_label, None, tag))
    y += 0.84
    for r in build_exposure_rows(exp_key, tag):
        row_specs.append(("data", y, r["label"], r, tag))
        y += 0.82
    y_end = y - 0.36
    if exp_idx == 0:
        band_spans.append((y_start, y_end))
    y += 0.38

for y0, y1 in band_spans:
    rect = Rectangle((LEFT_HDR - 0.04, y0), RULE_END - LEFT_HDR + 0.08, y1 - y0, transform=trB,
                     facecolor=BAND, edgecolor="none", zorder=0, clip_on=False)
    axB.add_patch(rect)

hdr_y = -0.95
axB.text(LEFT_HDR, hdr_y, "Exposure / Outcome", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_SNPS, hdr_y, "SNPs", transform=trB, ha="right", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_CI, hdr_y, "Liability SD (95% CI)", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_P, hdr_y, "$P$", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.plot([LEFT_HDR - 0.04, RULE_END], [hdr_y + 0.42, hdr_y + 0.42], transform=trB,
         color=NAVY, lw=0.68, clip_on=False)

axB.axvline(0, color=MUTED, lw=0.68, ls="--", zorder=1)

for kind, yi, label, r, tag in row_specs:
    if kind == "header":
        axB.text(LEFT_HDR, yi, label, transform=trB, ha="left", va="center",
                 fontweight="bold", fontsize=6.0, color=RED if tag == "BioT" else NAVY)
    else:
        pval = r["pval"]
        is_meta = r["is_meta"]
        sig = pval < 0.05
        fill = (RED if tag == "BioT" else TEAL) if sig else "white"
        sz = 23 if is_meta else 18
        draw_ci_point(axB, r["b"], yi, r["lo"], r["hi"], fill_color=fill,
                      edge_color=NAVY, marker=r["shape"], size=sz, lw=0.90 if is_meta else 0.80)
        axB.text(LEFT_SUB, yi, label, transform=trB, ha="left", va="center",
                 fontsize=5.45, color=NAVY if is_meta else SLATE,
                 fontweight="bold" if is_meta else "normal")
        axB.text(COL_SNPS, yi, f"{r['nsnp']}" if r["nsnp"] is not None else "\u2014",
                 transform=trB, ha="right", va="center", fontsize=5.4, color=SLATE)
        axB.text(COL_CI, yi, fmt_ci(r["b"], r["lo"], r["hi"]), transform=trB, ha="left", va="center",
                 fontsize=5.4, color=NAVY, fontweight="bold" if is_meta and sig else "normal")
        axB.text(COL_P, yi, fmt_p(pval), transform=trB, ha="left", va="center",
                 fontsize=5.4, color=RED if (sig and tag == "BioT") else (NAVY if sig else MUTED),
                 fontweight="bold" if sig else "normal")

_ext = max([abs(r["lo"]) for k, _, _, r, _ in row_specs if k == "data"] +
           [abs(r["hi"]) for k, _, _, r, _ in row_specs if k == "data"] + [0.10])
_lim = float(np.ceil(_ext / 0.05) * 0.05) + 0.015
axB.set_xlim(-_lim, _lim)
_ticks = np.arange(-np.floor(_lim / 0.05) * 0.05, np.floor(_lim / 0.05) * 0.05 + 1e-9, 0.05)
axB.set_xticks(_ticks)
axB.set_xticklabels([fmt_num(t, 2) if abs(t) > 1e-9 else "0.00" for t in _ticks], fontsize=5.3)
axB.set_ylim(y - 0.15, hdr_y - 0.55)
axB.set_yticks([])
axB.spines["left"].set_visible(False)
axB.set_xlabel("Liability SD per SD exposure\n\u2190 Lower insomnia (protective)",
               fontsize=5.8, labelpad=3)

legB_handles = [
    Line2D([], [], marker="s", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="FinnGen R13 (protective, $P$ < 0.05)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="UKB Female (MRlap)"),
    Line2D([], [], marker="D", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="Meta-analysis"),
]
fig.legend(handles=legB_handles, loc="lower left", bbox_to_anchor=(0.240, 0.012),
           frameon=False, fontsize=5.3, ncol=4, handletextpad=0.22, columnspacing=0.82)

# =============================================================================
# PANEL C: SNP Scatter — Bioavailable T (F) -> FinnGen R13 Insomnia
# =============================================================================
sub_fg = u_bio_13.dropna(subset=["beta_BioT", "se_BioT", "beta_FG_R13", "se_FG_R13"]).copy()
flip_fg = sub_fg["beta_BioT"] < 0
sub_fg.loc[flip_fg, ["beta_BioT", "beta_FG_R13"]] *= -1
is_shbg_fg = (sub_fg["chr"].astype(str) == "17") & (sub_fg["pos"] >= 5.5e6) & (sub_fg["pos"] <= 9.5e6)

axC.axhline(0, color=GREY, lw=0.6, zorder=1)
h_non = sub_fg[~is_shbg_fg]
axC.errorbar(h_non["beta_BioT"], h_non["beta_FG_R13"],
             xerr=1.96 * h_non["se_BioT"], yerr=1.96 * h_non["se_FG_R13"],
             fmt="none", ecolor="#E5E9F0", elinewidth=0.35, zorder=1)
axC.scatter(h_non["beta_BioT"], h_non["beta_FG_R13"],
            s=7.5, color=SLATE, alpha=0.58, lw=0, zorder=2)

h_sh = sub_fg[is_shbg_fg]
axC.scatter(h_sh["beta_BioT"], h_sh["beta_FG_R13"],
            s=20, facecolor=TEAL, edgecolor=NAVY, lw=0.58, zorder=4)

b_fg_ivw  = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")]["b"].iloc[0])
b_fg_nosh = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "Excl. chr17 SHBG +-2Mb") & (r13_fwd["method"] == "IVW")]["b"].iloc[0])
b_fg_wm   = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "Weighted median")]["b"].iloc[0])

xmax_c = sub_fg["beta_BioT"].max() * 1.08
xs_c = np.array([0.0, xmax_c])
axC.plot(xs_c, b_fg_ivw * xs_c,  color=RED,  ls="-",  lw=1.35, zorder=5)
axC.plot(xs_c, b_fg_nosh * xs_c, color=PLUM, ls="--", lw=1.20, zorder=5)
axC.plot(xs_c, b_fg_wm * xs_c,   color=TEAL, ls="-.", lw=1.10, zorder=4)

axC.set_xlim(0, xmax_c)
_ylim = max(0.075, float(np.nanmax(np.abs(sub_fg["beta_FG_R13"]))) * 1.10)
axC.set_ylim(-_ylim, _ylim)
_yt = np.arange(-np.floor(_ylim / 0.03) * 0.03, np.floor(_ylim / 0.03) * 0.03 + 1e-9, 0.03)
axC.set_yticks(_yt)
axC.set_yticklabels([fmt_num(t, 2) if abs(t) > 1e-9 else "0.00" for t in _yt])
axC.set_xlabel("SNP effect on bioavailable T (SD)", fontsize=5.9, labelpad=3)
axC.set_ylabel("SNP effect on FinnGen R13\ninsomnia (log-odds)", fontsize=5.9, labelpad=2.5)
_loo = r13_loo[r13_loo["exposure"] == "Bioavailable T (F)"]
_n_loo_sig = int((_loo["p"] < 0.05).sum())
axC.set_title(f"Bioavailable T \u2192 FinnGen R13\n({len(sub_fg)} SNPs, LOO {_n_loo_sig}/{len(_loo)} P < 0.05)",
              fontsize=6.1, fontweight="bold", color=NAVY, loc="left", pad=5, linespacing=1.18)

legC = [
    Line2D([], [], color=RED,  ls="-",  lw=1.30, label="IVW (all SNPs)"),
    Line2D([], [], color=PLUM, ls="--", lw=1.20, label="IVW (excl. chr17 SHBG)"),
    Line2D([], [], color=TEAL, ls="-.", lw=1.10, label="Weighted median"),
    Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY,
           markersize=4.0, label="chr17 SHBG SNP"),
]
axC.legend(handles=legC, loc="upper right", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.92, fontsize=5.0, handlelength=1.35, borderpad=0.25, labelspacing=0.18)

# ---- Bold panel letters (single row: A, B, C) -------------------------------
fig.text(0.008, 0.968, "A", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.242, 0.968, "B", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.752, 0.968, "C", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig5_mr_remade")
