#!/usr/bin/env python3
"""
Remade Figure 5 (Single-row 3-panel A + B + C, full A4 width — UKB -> FinnGen R13 only):
  - Panel A: Two-sample MR DAG schematic (UK Biobank female hormone exposures ->
             FinnGen R13 clinical insomnia F5_INSOMNIA; within-cohort UKB-only
             insomnia analysis excluded).
  - Panel B: Univariable and multivariable MR forest plot + aligned table on the
             Odds Ratio scale (1000G EUR, P < 5e-8, r2 < 0.01, 10 Mb, bidirectional
             r2 >= 0.8 proxies) for FinnGen R13 clinical insomnia.
  - Panel C: SNP-level scatter for Bioavailable T (female) -> FinnGen R13 clinical
             insomnia (all r2 < 0.01 instruments; IVW, weighted median and
             MR-Egger slopes; Q_i > 10.83 heterogeneity outliers marked).

All estimates, SNP counts and LOO summaries are read directly from pipeline
outputs (no hard-coded results).

Outputs: remade_figures/fig5_mr_remade.{pdf,png,svg}
         remade_figures/a4_artboards/fig5_mr_remade_a4.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE      = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
CACHE_DIR = os.path.join(BASE, "remade_figures/data_cache")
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


def fmt_or_ci(or_val, lo, hi):
    return f"{or_val:.3f} ({lo:.3f}\u2013{hi:.3f})"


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


# ---- Load live FinnGen R13 pipeline outputs ----------------------------------
r13_fwd  = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_forward.tsv"), sep="\t")
r13_mv   = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_mvmr.tsv"), sep="\t")
r13_loo  = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_loo.tsv"), sep="\t")
u_bio_13 = pd.read_csv(os.path.join(R13_CACHE, "univ_harm_BioT_FG_R13.tsv"), sep="\t")


def fg_row(exp_name, method):
    hit = r13_fwd[(r13_fwd["exposure"] == exp_name) &
                  (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                  (r13_fwd["subset"] == "All") &
                  (r13_fwd["method"] == method)]
    return hit.iloc[0]


def mv_row(model, exp_tag):
    return r13_mv[(r13_mv["model"] == model) & (r13_mv["exposure"] == exp_tag)].iloc[0]


# ---- Single-row A4-width 3-panel canvas (8.268 x 3.95 in) -------------------
fig = plt.figure(figsize=(8.268, 3.95), facecolor="white")

axS = fig.add_axes([0.012, 0.075, 0.214, 0.845])
axB = fig.add_axes([0.436, 0.215, 0.118, 0.685])
axC = fig.add_axes([0.802, 0.215, 0.186, 0.615])

# =============================================================================
# PANEL A: MR DAG SCHEMATIC (UKB female hormones -> FinnGen R13 insomnia only)
# =============================================================================
axS.set_xlim(0, 1); axS.set_ylim(0, 1); axS.axis("off")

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

exp_top = 0.730
def thin_arrow(x0, y0, x1, y1):
    axS.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=7.5,
        color=MUTED, lw=0.80, shrinkA=0, shrinkB=0, zorder=2,
    ))

axS.plot([0.145, 0.145, 0.265], [snp_y - 0.008, 0.798, 0.798], color=MUTED, lw=0.80, zorder=2)
thin_arrow(0.265, 0.798, 0.265, exp_top)
thin_arrow(0.400, snp_y - 0.008, 0.400, exp_top)
axS.plot([0.655, 0.655, 0.535], [snp_y - 0.008, 0.798, 0.798], color=MUTED, lw=0.80, zorder=2)
thin_arrow(0.535, 0.798, 0.535, exp_top)

exp_x, exp_y, exp_w, exp_h = 0.03, 0.485, 0.74, 0.238
axS.add_patch(FancyBboxPatch(
    (exp_x, exp_y), exp_w, exp_h,
    boxstyle="round,pad=0.008,rounding_size=0.025",
    facecolor=RED, edgecolor="none", zorder=3,
))
axS.text(exp_x + exp_w / 2, exp_y + exp_h - 0.038, "UK Biobank female GWAS",
         ha="center", va="center", fontsize=5.85, fontweight="bold", color="white", zorder=4)
axS.text(exp_x + exp_w / 2, exp_y + 0.140, "Bioavail. T (N = 188,507)",
         ha="center", va="center", fontsize=5.35, color="#FFF1F2", zorder=4)
axS.text(exp_x + exp_w / 2, exp_y + 0.088, "Total T (N = 230,454)",
         ha="center", va="center", fontsize=5.35, color="#FFF1F2", zorder=4)
axS.text(exp_x + exp_w / 2, exp_y + 0.036, "SHBG (N = 189,473)",
         ha="center", va="center", fontsize=5.35, color="#FFF1F2", zorder=4)

axS.add_patch(FancyArrow(
    0.400, 0.466, 0.0, -0.155,
    width=0.145, head_width=0.255, head_length=0.056,
    length_includes_head=True, facecolor="#8C96A2", edgecolor="none", zorder=3,
))
axS.text(0.400, 0.405, "MR", ha="center", va="center",
         fontsize=6.9, fontweight="bold", color="white", zorder=4)

out_x, out_y, out_w, out_h = 0.03, 0.055, 0.74, 0.240
axS.add_patch(FancyBboxPatch(
    (out_x, out_y), out_w, out_h,
    boxstyle="round,pad=0.008,rounding_size=0.025",
    facecolor=BLUE, edgecolor="none", zorder=3,
))
axS.text(out_x + out_w / 2, out_y + out_h - 0.042, "Clinical insomnia GWAS",
         ha="center", va="center", fontsize=5.95, fontweight="bold", color="white", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.135, "FinnGen R13 (F5_INSOMNIA)",
         ha="center", va="center", fontsize=5.35, fontweight="bold", color="#EFF6FF", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.082, "N = 483,667",
         ha="center", va="center", fontsize=5.35, color="#EFF6FF", zorder=4)
axS.text(out_x + out_w / 2, out_y + 0.034, "50,165 cases / 433,501 ctrl",
         ha="center", va="center", fontsize=5.0, color="#DBEAFE", zorder=4)

cnf_x, cnf_y, cnf_w, cnf_h = 0.855, 0.245, 0.132, 0.305
axS.add_patch(FancyBboxPatch(
    (cnf_x, cnf_y), cnf_w, cnf_h,
    boxstyle="round,pad=0.006,rounding_size=0.022",
    facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=0.65, zorder=3,
))
axS.text(cnf_x + cnf_w / 2, cnf_y + cnf_h / 2, "Confounders",
         ha="center", va="center", rotation=-90,
         fontsize=5.7, fontweight="bold", color=SLATE, zorder=4)

axS.plot([cnf_x + cnf_w / 2, cnf_x + cnf_w / 2], [cnf_y + cnf_h + 0.008, exp_y + exp_h / 2],
         color=MUTED, lw=0.80, zorder=2)
thin_arrow(cnf_x + cnf_w / 2, exp_y + exp_h / 2, exp_x + exp_w + 0.012, exp_y + exp_h / 2)
axS.plot([cnf_x + cnf_w / 2, cnf_x + cnf_w / 2], [cnf_y - 0.008, out_y + out_h / 2],
         color=MUTED, lw=0.80, zorder=2)
thin_arrow(cnf_x + cnf_w / 2, out_y + out_h / 2, out_x + out_w + 0.012, out_y + out_h / 2)

# =============================================================================
# PANEL B: FinnGen R13 Forest Plot (data-driven OR per SD exposure, r2 < 0.01)
# =============================================================================
def pack_u(label, row, shape="s", bold=False):
    return dict(label=label, nsnp=int(row["nsnp"]), or_v=float(row["OR"]),
                lo=float(row["OR_lo"]), hi=float(row["OR_hi"]), pval=float(row["pval"]),
                shape=shape, bold=bold)


def pack_m(label, row, shape="D", bold=False):
    return dict(label=label, nsnp=int(row["K"]), or_v=float(row["OR"]),
                lo=float(row["OR_lo"]), hi=float(row["OR_hi"]), pval=float(row["pval"]),
                shape=shape, bold=bold)


r_pr = fg_row("Bioavailable T (F)", "MR-PRESSO")
n_out = int(r_pr["presso_n_outliers"])
SECTIONS = [
    ("Bioavailable T (female)", "BioT", [
        pack_u("IVW (primary)",               fg_row("Bioavailable T (F)", "IVW"),             bold=True),
        pack_u("Weighted median",             fg_row("Bioavailable T (F)", "Weighted median")),
        pack_u("MR-Egger",                    fg_row("Bioavailable T (F)", "MR-Egger")),
        pack_u(f"MR-PRESSO ({n_out} outl.)",  r_pr),
        pack_m("MVMR (BMI-adjusted)",         mv_row("BioT_BMI",  "BioT")),
        pack_m("MVMR (SHBG-adjusted)",        mv_row("BioT_SHBG", "BioT")),
    ]),
    ("Total T (female)", "TotalT", [
        pack_u("IVW",                         fg_row("Total T (F)", "IVW")),
        pack_m("MVMR (SHBG-adjusted)",        mv_row("TotalT_SHBG", "TotalT")),
    ]),
    ("SHBG (female)", "SHBG", [
        pack_m("MVMR (Total T-adjusted)",     mv_row("TotalT_SHBG", "SHBG")),
    ]),
]

trB = axB.get_yaxis_transform()
LEFT_HDR = -1.66
LEFT_SUB = -1.58
COL_SNPS = 1.24
COL_CI   = 1.35
COL_P    = 2.34
RULE_END = 2.62

row_specs = []
band_spans = []
y = 0.0
for idx, (sec_label, tag, rows) in enumerate(SECTIONS):
    y_start = y - 0.44
    row_specs.append(("header", y, sec_label, None, tag))
    y += 0.86
    for r in rows:
        row_specs.append(("data", y, r["label"], r, tag))
        y += 0.84
    y_end = y - 0.36
    if idx == 0:
        band_spans.append((y_start, y_end))
    y += 0.42

for y0, y1 in band_spans:
    rect = Rectangle((LEFT_HDR - 0.04, y0), RULE_END - LEFT_HDR + 0.08, y1 - y0, transform=trB,
                     facecolor=BAND, edgecolor="none", zorder=0, clip_on=False)
    axB.add_patch(rect)

hdr_y = -0.98
axB.text(LEFT_HDR, hdr_y, "Exposure / Method", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_SNPS, hdr_y, "SNPs", transform=trB, ha="right", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_CI, hdr_y, "Odds ratio (95% CI)", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.text(COL_P, hdr_y, "$P$", transform=trB, ha="left", va="center",
         fontweight="bold", fontsize=5.9, color=NAVY)
axB.plot([LEFT_HDR - 0.04, RULE_END], [hdr_y + 0.44, hdr_y + 0.44], transform=trB,
         color=NAVY, lw=0.68, clip_on=False)

axB.axvline(1.0, color=MUTED, lw=0.68, ls="--", zorder=1)

all_lo, all_hi = [], []
for kind, yi, label, r, tag in row_specs:
    if kind == "header":
        axB.text(LEFT_HDR, yi, label, transform=trB, ha="left", va="center",
                 fontweight="bold", fontsize=6.0, color=RED if tag == "BioT" else NAVY)
    else:
        all_lo.append(r["lo"]); all_hi.append(r["hi"])
        pval = r["pval"]
        sig = pval < 0.05
        is_bold = r["bold"]
        fill = (RED if tag == "BioT" else TEAL) if sig else "white"
        sz = 23 if is_bold else 18
        draw_ci_point(axB, r["or_v"], yi, r["lo"], r["hi"], fill_color=fill,
                      edge_color=NAVY, marker=r["shape"], size=sz, lw=0.95 if is_bold else 0.80)
        axB.text(LEFT_SUB, yi, label, transform=trB, ha="left", va="center",
                 fontsize=5.35, color=NAVY if is_bold else SLATE,
                 fontweight="bold" if is_bold else "normal")
        axB.text(COL_SNPS, yi, str(r["nsnp"]),
                 transform=trB, ha="right", va="center", fontsize=5.35, color=SLATE)
        axB.text(COL_CI, yi, fmt_or_ci(r["or_v"], r["lo"], r["hi"]), transform=trB, ha="left", va="center",
                 fontsize=5.35, color=NAVY, fontweight="bold" if is_bold else "normal")
        axB.text(COL_P, yi, fmt_p(pval), transform=trB, ha="left", va="center",
                 fontsize=5.35, color=RED if (sig and tag == "BioT") else (TEAL if sig else MUTED),
                 fontweight="bold" if sig else "normal")

x_min = min(0.79, min(all_lo) - 0.02)
x_max = max(1.18, max(all_hi) + 0.02)
axB.set_xlim(x_min, x_max)
axB.set_xticks([0.80, 0.90, 1.00, 1.10])
axB.set_xticklabels(["0.80", "0.90", "1.00", "1.10"], fontsize=5.35)
axB.set_ylim(y - 0.15, hdr_y - 0.55)
axB.set_yticks([])
axB.spines["left"].set_visible(False)
axB.set_xlabel("Odds ratio per SD exposure\n\u2190 Lower insomnia risk (protective)",
               fontsize=5.8, labelpad=3)

legB_handles = [
    Line2D([], [], marker="s", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="Univariable MR (protective, $P$ < 0.05)"),
    Line2D([], [], marker="D", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="MVMR (protective, $P$ < 0.05)"),
    Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.1, label="Non-significant ($P$ \u2265 0.05)"),
]
fig.legend(handles=legB_handles, loc="lower left", bbox_to_anchor=(0.258, 0.012),
           frameon=False, fontsize=5.1, ncol=3, handletextpad=0.25, columnspacing=1.05)

# =============================================================================
# PANEL C: SNP Scatter — Bioavailable T (F) -> FinnGen R13 Insomnia (r2 < 0.01)
# =============================================================================
sub_fg = u_bio_13.dropna(subset=["beta_BioT", "se_BioT", "beta_FG_R13", "se_FG_R13"]).copy()
flip = sub_fg["beta_BioT"] < 0
sub_fg.loc[flip, ["beta_BioT", "beta_FG_R13"]] *= -1

r_ivw = fg_row("Bioavailable T (F)", "IVW")
r_wm  = fg_row("Bioavailable T (F)", "Weighted median")
r_egg = fg_row("Bioavailable T (F)", "MR-Egger")

b_ivw   = float(r_ivw["b"])
b_wm    = float(r_wm["b"])
b_egger = float(r_egg["b"])
int_egg = float(r_egg["egger_int"]) if pd.notna(r_egg["egger_int"]) else 0.0

w_fg = 1.0 / (sub_fg["se_FG_R13"].to_numpy(dtype=float) ** 2)
q_i  = w_fg * ((sub_fg["beta_FG_R13"].to_numpy(dtype=float) - b_ivw * sub_fg["beta_BioT"].to_numpy(dtype=float)) ** 2)
outl = q_i > 10.83

axC.axhline(0, color=GREY, lw=0.6, zorder=1)
reg = sub_fg[~outl]
axC.errorbar(reg["beta_BioT"], reg["beta_FG_R13"],
             xerr=1.96 * reg["se_BioT"], yerr=1.96 * reg["se_FG_R13"],
             fmt="none", ecolor="#E5E9F0", elinewidth=0.33, zorder=1)
axC.scatter(reg["beta_BioT"], reg["beta_FG_R13"],
            s=7.2, color=SLATE, alpha=0.58, lw=0, zorder=2)

if outl.any():
    h_o = sub_fg[outl]
    axC.errorbar(h_o["beta_BioT"], h_o["beta_FG_R13"],
                 xerr=1.96 * h_o["se_BioT"], yerr=1.96 * h_o["se_FG_R13"],
                 fmt="none", ecolor="#FDE68A", elinewidth=0.38, zorder=2)
    axC.scatter(h_o["beta_BioT"], h_o["beta_FG_R13"],
                s=19, facecolor="none", edgecolor=ORANGE, lw=0.88, zorder=4)

xmax_c = float(sub_fg["beta_BioT"].max()) * 1.07
xs_c = np.array([0.0, xmax_c])
axC.plot(xs_c, b_ivw * xs_c,            color=RED,  ls="-",  lw=1.38, zorder=5)
axC.plot(xs_c, b_wm * xs_c,             color=TEAL, ls="-.", lw=1.12, zorder=4)
axC.plot(xs_c, int_egg + b_egger * xs_c, color=PLUM, ls="--", lw=1.12, zorder=4)

ylim_c = max(0.072, float(np.nanmax(np.abs(sub_fg["beta_FG_R13"]))) * 1.12)
axC.set_xlim(0, xmax_c)
axC.set_ylim(-ylim_c, ylim_c)
yt = np.arange(-np.floor(ylim_c / 0.03) * 0.03, np.floor(ylim_c / 0.03) * 0.03 + 1e-9, 0.03)
axC.set_yticks(yt)
axC.set_yticklabels([f"{MINUS}{abs(t):.2f}" if t < -1e-9 else f"{abs(t):.2f}" for t in yt])
axC.set_xlabel("SNP effect on bioavailable T (SD)", fontsize=5.9, labelpad=3)
axC.set_ylabel("SNP effect on FinnGen R13\ninsomnia (log-odds)", fontsize=5.9, labelpad=2.5)

loo_bio = r13_loo[r13_loo["exposure"] == "Bioavailable T (F)"]
n_loo_sig = int((loo_bio["p"] < 0.05).sum())
n_loo_tot = len(loo_bio)
axC.set_title(f"Bioavailable T \u2192 FinnGen R13\n({len(sub_fg)} SNPs; LOO {n_loo_sig}/{n_loo_tot} $P$ < 0.05)",
              fontsize=5.95, fontweight="bold", color=NAVY, loc="left", pad=5, linespacing=1.18)

legC = [
    Line2D([], [], color=RED,  ls="-",  lw=1.35, label=f"IVW (OR = {float(r_ivw['OR']):.3f})"),
    Line2D([], [], color=TEAL, ls="-.", lw=1.12, label=f"Weighted median ({float(r_wm['OR']):.3f})"),
    Line2D([], [], color=PLUM, ls="--", lw=1.12, label=f"MR-Egger ({float(r_egg['OR']):.3f})"),
]
if outl.any():
    legC.append(Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=ORANGE,
                       markeredgewidth=0.88, markersize=3.9, label=f"Heterogeneity outlier ($Q_i$ > 10.83)"))
axC.legend(handles=legC, loc="upper right", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.92, fontsize=4.8, handlelength=1.35, borderpad=0.25, labelspacing=0.18)

# ---- Bold panel letters (single row: A, B, C) -------------------------------
fig.text(0.008, 0.968, "A", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.242, 0.968, "B", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.750, 0.968, "C", fontsize=10.8, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig5_mr_remade")
print(f"Saved data-driven Figure 5 ({len(sub_fg)} SNPs, UKB -> FinnGen R13 only).")
