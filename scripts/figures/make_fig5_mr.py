#!/usr/bin/env python3
"""
Remade Figure 5 (A4 width, two rows):
  - Panel A: Mendelian randomisation (MR) study-design schematic: germline SNP
             instruments, female exposures (Ruth et al. 2020) and both insomnia
             outcome cohorts (FinnGen R13 and UK Biobank female), with GWAS Ns.
  - Panel B: SNP-level scatters for bioavailable T (female) -> FinnGen R13
             insomnia and -> UK Biobank female insomnia (IVW, weighted median and,
             for UK Biobank, MRlap slopes; Q_i outliers marked).
  - Panel C: Forest plot + aligned table on the liability-SD scale for
             bioavailable and total T: FinnGen R13 (IVW, weighted median, MR-Egger,
             MR-PRESSO, MVMR adjusted for SHBG), UK Biobank female (IVW, weighted
             median, MR-Egger, MRlap) and the FinnGen IVW + UKB MRlap meta-analysis.

FinnGen log-ORs are converted to liability SD with the threshold model and UK
Biobank linear estimates are divided by the outcome SD per exposure SD
(both factors from mr_r13_meta.tsv, 04_run_r13_coloc_mvmr_ldsc.py).
All estimates are read from the pipeline outputs (no hard-coded results).
LDSC, multivariable MR (incl. BMI), reverse MR and leave-one-out panels are in
Supplementary Figure 6.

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
from matplotlib.ticker import MaxNLocator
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
ORANGE = "#D97724"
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



# ---- Load result tables ------------------------------------------------------
r13_fwd   = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_forward.tsv"), sep="\t")
r13_mv    = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_mvmr.tsv"), sep="\t")
univ      = pd.read_csv(os.path.join(CACHE_DIR, "mr_validation_univariable.tsv"), sep="\t")
mrl       = pd.read_csv(os.path.join(CACHE_DIR, "mr_validation_mrlap.tsv"), sep="\t")
meta      = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_meta.tsv"), sep="\t").set_index("exposure")
u_bio_13  = pd.read_csv(os.path.join(R13_CACHE, "univ_harm_BioT_FG_R13.tsv"), sep="\t")
u_bio_ukb = pd.read_csv(os.path.join(RAW_CACHE, "univ_harm_BioT.tsv"), sep="\t")

LOGOR_TO_LIAB = float(meta["logor_to_liab"].iloc[0])  # threshold-model log-OR -> liability SD


def fg_row(exp_name, method):
    hit = r13_fwd[(r13_fwd["exposure"] == exp_name) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                  (r13_fwd["subset"] == "All") & (r13_fwd["method"] == method)]
    return hit.iloc[0] if len(hit) else None


def ukb_row(exp_name, method):
    return univ[(univ["exposure"] == exp_name) & (univ["outcome"] == "UKB Insomnia (Female)") &
                (univ["subset"] == "All") & (univ["method"] == method)].iloc[0]


# ---- Canvas (A4 width x 6.9 in) ----------------------------------------------
FIG_H = 6.9
fig = plt.figure(figsize=(8.268, FIG_H), facecolor="white")
# Panel A schematic keeps its physical size (1.79 x 3.25 in)
axS  = fig.add_axes([0.012, 1 - 0.030 - 3.25 / FIG_H, 0.216, 3.25 / FIG_H])
# Panel B scatters
axB1 = fig.add_axes([0.335, 0.585, 0.265, 0.355])
axB2 = fig.add_axes([0.715, 0.585, 0.265, 0.355])
# Panel C forest axes (labels to the left, table to the right of each)
FW = 0.125
axC1 = fig.add_axes([0.160, 0.085, FW, 0.355])
axC2 = fig.add_axes([0.660, 0.085, FW, 0.355])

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
axS.text(exp_x + exp_w / 2, exp_y + 0.118, "Bioavailable T (N = 188,507)",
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
axS.text(out_x + out_w / 2, out_y + 0.100, "50,165 cases / 433,501 controls",
         ha="center", va="center", fontsize=5.0, color="#DBEAFE", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.042, "UK Biobank female (N = 193,987)",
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
# PANEL B: SNP-level scatters — Bioavailable T (F) -> FinnGen R13 and UKB female
# =============================================================================
def scatter_panel(ax, sub, ycol, lines, title, ylabel, outliers=None, ytick_step=None):
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    reg = sub if outliers is None else sub[~outliers]
    ax.errorbar(reg["beta_BioT"], reg[ycol], xerr=1.96 * reg["se_BioT"], yerr=1.96 * reg["se_" + ycol[5:]],
                fmt="none", ecolor="#E5E9F0", elinewidth=0.35, zorder=1)
    ax.scatter(reg["beta_BioT"], reg[ycol], s=7.5, color=SLATE, alpha=0.58, lw=0, zorder=2)
    if outliers is not None and outliers.any():
        ax.scatter(sub[outliers]["beta_BioT"], sub[outliers][ycol], s=20, facecolor="none",
                   edgecolor=ORANGE, lw=0.9, zorder=4)
    xmax = sub["beta_BioT"].max() * 1.08
    xs = np.array([0.0, xmax])
    for slope, color, ls, lw, _ in lines:
        ax.plot(xs, slope * xs, color=color, ls=ls, lw=lw, zorder=5)
    ax.set_xlim(0, xmax)
    ylim = float(np.nanmax(np.abs(sub[ycol]))) * 1.10
    ax.set_ylim(-ylim, ylim)
    if ytick_step:
        yt = np.arange(-np.floor(ylim / ytick_step) * ytick_step, np.floor(ylim / ytick_step) * ytick_step + 1e-9, ytick_step)
        ax.set_yticks(yt)
        ax.set_yticklabels([fmt_num(t, 2) if abs(t) > 1e-9 else "0.00" for t in yt])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlabel("SNP effect on bioavailable T (SD)", fontsize=5.9, labelpad=3)
    ax.set_ylabel(ylabel, fontsize=5.9, labelpad=2.5)
    ax.set_title(title, fontsize=6.1, fontweight="bold", color=NAVY, loc="left", pad=5)
    handles = [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for _, c, ls, lw, lab in lines]
    if outliers is not None and outliers.any():
        handles.append(Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=ORANGE,
                              markeredgewidth=0.9, markersize=4.0, label="Outlier ($Q_i$ > 10.83)"))
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT,
              framealpha=0.92, fontsize=5.0, handlelength=1.35, borderpad=0.25, labelspacing=0.18)


# FinnGen R13 (all SNPs with FinnGen data, aligned to the BioT-increasing allele)
sub_fg = u_bio_13.dropna(subset=["beta_BioT", "se_BioT", "beta_FG_R13", "se_FG_R13"]).copy()
flip = sub_fg["beta_BioT"] < 0
sub_fg.loc[flip, ["beta_BioT", "beta_FG_R13"]] *= -1
scatter_panel(
    axB1, sub_fg, "beta_FG_R13",
    [(fg_row("Bioavailable T (F)", "IVW")["b"], RED, "-", 1.35, "IVW"),
     (fg_row("Bioavailable T (F)", "Weighted median")["b"], TEAL, "-.", 1.10, "Weighted median")],
    f"FinnGen R13 insomnia ({len(sub_fg)} SNPs)", "SNP effect on insomnia (log-odds)", ytick_step=0.03)

# UKB female (SNPs directly available in the UKB GWAS; the MRlap input set)
sub_uk = u_bio_ukb.dropna(subset=["beta_BioT", "se_BioT", "beta_UKB_Female", "se_UKB_Female"]).copy()
flip = sub_uk["beta_BioT"] < 0
sub_uk.loc[flip, ["beta_BioT", "beta_UKB_Female"]] *= -1
w_u = 1.0 / sub_uk["se_UKB_Female"].values ** 2
b_u0 = np.sum(w_u * sub_uk["beta_BioT"].values * sub_uk["beta_UKB_Female"].values) / np.sum(w_u * sub_uk["beta_BioT"].values ** 2)
out_uk = pd.Series(w_u * (sub_uk["beta_UKB_Female"].values - b_u0 * sub_uk["beta_BioT"].values) ** 2 > 10.83,
                   index=sub_uk.index)
r_mrl = mrl[(mrl["exp_tag"] == "BioT") & (mrl["out_tag"] == "UKB_Female")].iloc[0]
scatter_panel(
    axB2, sub_uk, "beta_UKB_Female",
    [(float(r_mrl["alpha_raw"]), RED, "-", 1.35, "IVW"),
     (ukb_row("Bioavailable T (F)", "Weighted median")["b"], TEAL, "-.", 1.10, "Weighted median"),
     (float(r_mrl["alpha_mrlap_raw"]), PLUM, "--", 1.25, "MRlap")],
    f"UK Biobank female insomnia ({len(sub_uk)} SNPs)", "SNP effect on insomnia (\u03b2)", outliers=out_uk)

# =============================================================================
# PANEL C: Forest plot + aligned table (liability SD), one block per exposure
# =============================================================================
def exposure_rows(exp_name, tag):
    m = meta.loc[exp_name]
    sd_ukb = float(m["sd_ukb_per_sd_exp"])
    rows = [("sub", "FinnGen R13", None)]
    for meth in ["IVW", "Weighted median", "MR-Egger", "MR-PRESSO"]:
        r = fg_row(exp_name, meth)
        if r is None:
            continue
        rows.append(("data", meth, dict(b=r["b"] * LOGOR_TO_LIAB, se=r["se"] * LOGOR_TO_LIAB, p=r["pval"],
                                         n=int(r["nsnp"]), shape="s", meta=False)))
    mv = r13_mv[(r13_mv["model"] == f"{tag}_SHBG") & (r13_mv["exposure"] == tag)].iloc[0]
    rows.append(("data", "MVMR adj. SHBG", dict(b=mv["b"] * LOGOR_TO_LIAB, se=mv["se"] * LOGOR_TO_LIAB,
                                                 p=mv["pval"], n=int(mv["K"]), shape="s", meta=False)))
    rows.append(("sub", "UK Biobank female", None))
    for meth in ["IVW", "Weighted median", "MR-Egger"]:
        r = ukb_row(exp_name, meth)
        rows.append(("data", meth, dict(b=r["b"] / sd_ukb, se=r["se"] / sd_ukb, p=r["pval"],
                                         n=int(r["nsnp"]), shape="o", meta=False)))
    rows.append(("data", "MRlap", dict(b=m["b_ukb_liab"], se=m["se_ukb_liab"], p=m["p_ukb"],
                                        n=int(m["nsnp_ukb"]), shape="o", meta=False)))
    rows.append(("data", "Meta-analysis (IVW + MRlap)", dict(b=m["b_meta_liab"], se=m["se_meta_liab"],
                                                            p=m["p_meta"], n=None, shape="D", meta=True)))
    return rows


BLOCKS = [("Bioavailable T (F)", "BioT", "Bioavailable T (female)", axC1, RED),
          ("Total T (F)", "TotalT", "Total T (female)", axC2, BLUE)]
block_rows = {tag: exposure_rows(exp, tag) for exp, tag, *_ in BLOCKS}
_all = [r for rows in block_rows.values() for k, _, r in rows if k == "data"]
_ext = max([abs(r["b"]) + 1.96 * r["se"] for r in _all] + [0.10])
_lim = float(np.ceil(_ext / 0.05) * 0.05) + 0.01
_step = 0.05 if _lim <= 0.15 else 0.1
_ticks = np.arange(-np.floor(_lim / _step) * _step, np.floor(_lim / _step) * _step + 1e-9, _step)

# Table columns in axes-x coordinates of each forest axis (axis width = FW of the figure)
def ax_x(fig_dx):
    return fig_dx / FW

for exp, tag, title, ax, colr in BLOCKS:
    tr = ax.get_yaxis_transform()
    L_HDR, L_SUB, L_ROW = ax_x(-0.146), ax_x(-0.140), ax_x(-0.132)
    C_SNP, C_CI, C_P, R_END = 1 + ax_x(0.032), 1 + ax_x(0.040), 1 + ax_x(0.148), 1 + ax_x(0.182)
    hdr_y = -1.0
    for x, txt, ha in [(L_HDR, title, "left"), (C_SNP, "SNPs", "right"),
                       (C_CI, "Liability SD (95% CI)", "left"), (C_P, "$P$", "left")]:
        ax.text(x, hdr_y, txt, transform=tr, ha=ha, va="center", fontweight="bold", fontsize=5.9,
                color=colr if txt == title else NAVY)
    ax.plot([L_HDR, R_END], [hdr_y + 0.55, hdr_y + 0.55], transform=tr, color=NAVY, lw=0.68, clip_on=False)
    ax.axvline(0, color=MUTED, lw=0.68, ls="--", zorder=1)
    y = 0.0
    for kind, label, r in block_rows[tag]:
        if kind == "sub":
            if y > 0.5:
                y += 0.25
            ax.text(L_SUB, y, label, transform=tr, ha="left", va="center", fontsize=5.5,
                    fontweight="bold", style="italic", color=SLATE)
            y += 0.95
            continue
        lo, hi = r["b"] - 1.96 * r["se"], r["b"] + 1.96 * r["se"]
        sig = r["p"] < 0.05
        if r["meta"]:
            y += 0.25
        draw_ci_point(ax, r["b"], y, lo, hi, fill_color=colr if sig else "white", marker=r["shape"],
                      size=24 if r["meta"] else 16, lw=0.9 if r["meta"] else 0.78)
        ax.text(L_SUB if r["meta"] else L_ROW, y, label, transform=tr, ha="left", va="center", fontsize=5.4,
                color=NAVY if r["meta"] else SLATE, fontweight="bold" if r["meta"] else "normal")
        ax.text(C_SNP, y, str(r["n"]) if r["n"] is not None else "\u2014", transform=tr, ha="right",
                va="center", fontsize=5.3, color=SLATE)
        ax.text(C_CI, y, fmt_ci(r["b"], lo, hi), transform=tr, ha="left", va="center", fontsize=5.3,
                color=NAVY, fontweight="bold" if (r["meta"] and sig) else "normal")
        ax.text(C_P, y, fmt_p(r["p"]), transform=tr, ha="left", va="center", fontsize=5.3,
                color=colr if sig else MUTED, fontweight="bold" if sig else "normal")
        y += 0.95
    ax.set_xlim(-_lim, _lim)
    ax.set_xticks(_ticks)
    ax.set_xticklabels([fmt_num(t, 2) if abs(t) > 1e-9 else "0.00" for t in _ticks], fontsize=5.3)
    ax.set_ylim(y - 0.3, hdr_y - 0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Liability SD per SD exposure\n\u2190 Lower insomnia risk", fontsize=5.8, labelpad=3)

legC = [
    Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="FinnGen R13"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="UK Biobank female"),
    Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="Meta-analysis"),
    Line2D([], [], marker="s", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="Filled: $P$ < 0.05"),
]
fig.legend(handles=legC, loc="lower center", bbox_to_anchor=(0.5, 0.004), frameon=False, fontsize=5.4,
           ncol=4, handletextpad=0.22, columnspacing=1.2)

# ---- Bold panel letters -------------------------------------------------------
for letter, (xf, yf) in [("A", (0.008, 0.990)), ("B", (0.262, 0.990)), ("C", (0.008, 0.468))]:
    fig.text(xf, yf, letter, fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig5_mr_remade")
