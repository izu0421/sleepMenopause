#!/usr/bin/env python3
"""
Remade Figure 5 (Single-row 2-panel A + B, full A4 width):
  - Panel A: Two-sample MR forest plot + aligned table on liability SD scale
             (1000G EUR, r² < 0.001, 10 Mb, P < 5e-8, female exposures only):
             FinnGen R13 (0% UKB overlap), UKB Female (MRlap-corrected), and
             independent-cohort meta-analysis.
  - Panel B: SNP-level scatter for Bioavailable T (F) -> FinnGen R13 Insomnia
             (137 EUR-clumped SNPs, LOO 137/137 P < 0.05, 0 MR-PRESSO outliers).

(UKB Female SNP scatter and LDSC empirical sample overlap live in Supplementary Figure 6.)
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
from matplotlib.patches import Rectangle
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
    "font.size": 6.8,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "axes.labelsize": 6.6,
    "xtick.labelsize": 5.9,
    "ytick.labelsize": 5.9,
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


def draw_ci_point(ax, x, y, lo, hi, fill_color, edge_color=NAVY, marker="s", size=24, lw=0.90):
    ax.hlines(y, lo, hi, color=NAVY, lw=lw, zorder=2)
    ax.scatter(x, y, marker=marker, s=size, facecolor=fill_color, edgecolor=edge_color, lw=0.60, zorder=3)


# ---- Load validated FinnGen R13 & UKB Female tables -------------------------
r13_fwd  = pd.read_csv(os.path.join(CACHE_DIR, "mr_r13_forward.tsv"), sep="\t")
mrl      = pd.read_csv(os.path.join(CACHE_DIR, "mr_validation_mrlap.tsv"), sep="\t")
u_bio_uk = pd.read_csv(os.path.join(RAW_CACHE, "univ_harm_BioT.tsv"), sep="\t")
u_bio_13 = pd.read_csv(os.path.join(R13_CACHE, "univ_harm_BioT_FG_R13.tsv"), sep="\t")

K_FG = 0.103719  # FinnGen R13 F5_INSOMNIA (~50,165 / 483,667)
z_FG = stats.norm.pdf(stats.norm.isf(K_FG))
LOGOR_TO_LIAB = K_FG * (1.0 - K_FG) / z_FG  # 0.5159

sub_sd = u_bio_uk.dropna(subset=["se_BioT", "se_UKB_Female"])
SD_UKB_F = float(np.median((sub_sd["se_UKB_Female"] * np.sqrt(193987.0)) /
                           (sub_sd["se_BioT"] * np.sqrt(188507.0))))  # 0.8895


def build_exposure_rows(exp_name, tag):
    r_fg_all = r13_fwd[(r13_fwd["exposure"] == exp_name) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                       (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")].iloc[0]
    r_ukb_m  = mrl[(mrl["exp_tag"] == tag) & (mrl["out_tag"] == "UKB_Female")].iloc[0]

    b_fg = r_fg_all["b"] * LOGOR_TO_LIAB; se_fg = r_fg_all["se"] * LOGOR_TO_LIAB
    b_uk = r_ukb_m["alpha_mrlap_raw"] / SD_UKB_F; se_uk = r_ukb_m["se_mrlap_raw"] / SD_UKB_F

    w1, w2 = 1.0 / (se_fg ** 2), 1.0 / (se_uk ** 2)
    b_meta  = (w1 * b_fg + w2 * b_uk) / (w1 + w2)
    se_meta = 1.0 / np.sqrt(w1 + w2)
    p_meta  = 2.0 * stats.norm.sf(abs(b_meta / se_meta))

    rows = [
        dict(label="FinnGen R13 (0% overlap, IVW)", nsnp=int(r_fg_all["nsnp"]),
             b=b_fg, lo=b_fg - 1.96 * se_fg, hi=b_fg + 1.96 * se_fg, pval=r_fg_all["pval"],
             native=f"OR {np.exp(r_fg_all['b']):.2f}", shape="s", is_meta=False),
    ]
    if tag == "BioT":
        r_fg_nos = r13_fwd[(r13_fwd["exposure"] == exp_name) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                           (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "Excl. chr17 SHBG +-2Mb") &
                           (r13_fwd["method"] == "IVW")].iloc[0]
        b_fn = r_fg_nos["b"] * LOGOR_TO_LIAB; se_fn = r_fg_nos["se"] * LOGOR_TO_LIAB
        rows.append(dict(label="FinnGen R13 (excl. chr17 SHBG)", nsnp=int(r_fg_nos["nsnp"]),
                         b=b_fn, lo=b_fn - 1.96 * se_fn, hi=b_fn + 1.96 * se_fn, pval=r_fg_nos["pval"],
                         native=f"OR {np.exp(r_fg_nos['b']):.2f}", shape="s", is_meta=False))
    rows.extend([
        dict(label="UKB Female (MRlap-corrected)", nsnp=int(r_ukb_m["nsnp"]),
             b=b_uk, lo=b_uk - 1.96 * se_uk, hi=b_uk + 1.96 * se_uk, pval=r_ukb_m["p_mrlap"],
             native=f"\u03b2 {fmt_num(r_ukb_m['alpha_mrlap_raw'], 3)}", shape="o", is_meta=False),
        dict(label="Combined meta-analysis", nsnp=None,
             b=b_meta, lo=b_meta - 1.96 * se_meta, hi=b_meta + 1.96 * se_meta, pval=p_meta,
             native="\u2014", shape="D", is_meta=True),
    ])
    return rows


# ---- Single-row A4-width canvas (8.268 x 3.65 in) ---------------------------
fig = plt.figure(figsize=(8.268, 3.65), facecolor="white")

# Panel A forest axis at [0.228..0.378], table columns at [0.390..0.675]
axA = fig.add_axes([0.228, 0.215, 0.150, 0.695])
# Panel B scatter cleanly on the same row at [0.768..0.985]
axB = fig.add_axes([0.768, 0.215, 0.217, 0.625])

# =============================================================================
# PANEL A: Forest plot + aligned table (strict EUR r² < 0.001, liability SD)
# =============================================================================
trA = axA.get_yaxis_transform()
# In axA axes-x coordinates (width = 0.150 of fig):
# fig_x = 0.228 + x_ax * 0.150
LEFT_HDR = -1.38   # fig_x = 0.021
LEFT_SUB = -1.32   # fig_x = 0.030
COL_SNPS = 1.24    # fig_x = 0.414 (right-aligned)
COL_NAT  = 1.32    # fig_x = 0.426 (left-aligned)
COL_CI   = 1.82    # fig_x = 0.501 (left-aligned)
COL_P    = 2.86    # fig_x = 0.657 (left-aligned)
RULE_END = 3.06    # fig_x = 0.687

EXPOSURES = [
    ("Bioavailable T (F)", "BioT",   "Bioavailable testosterone (female)", "N = 188,507"),
    ("Total T (F)",        "TotalT", "Total testosterone (female)",        "N = 230,454"),
    ("SHBG (F)",           "SHBG",   "SHBG (female)",                      "N = 189,473"),
]

row_specs = []
band_spans = []
y = 0.0
for exp_idx, (exp_key, tag, exp_label, exp_n) in enumerate(EXPOSURES):
    y_start = y - 0.44
    row_specs.append(("header", y, exp_label, exp_n, tag))
    y += 0.85
    for r in build_exposure_rows(exp_key, tag):
        row_specs.append(("data", y, r["label"], r, tag))
        y += 0.82
    y_end = y - 0.36
    if exp_idx == 0:
        band_spans.append((y_start, y_end))
    y += 0.40

for y0, y1 in band_spans:
    rect = Rectangle((LEFT_HDR - 0.04, y0), RULE_END - LEFT_HDR + 0.08, y1 - y0, transform=trA,
                     facecolor=BAND, edgecolor="none", zorder=0, clip_on=False)
    axA.add_patch(rect)

hdr_y = -0.95
axA.text(LEFT_HDR, hdr_y, "Female exposure / Outcome", transform=trA, ha="left", va="center",
         fontweight="bold", fontsize=6.2, color=NAVY)
axA.text(COL_SNPS, hdr_y, "SNPs", transform=trA, ha="right", va="center",
         fontweight="bold", fontsize=6.2, color=NAVY)
axA.text(COL_NAT, hdr_y, "Native", transform=trA, ha="left", va="center",
         fontweight="bold", fontsize=6.2, color=NAVY)
axA.text(COL_CI, hdr_y, "Liability SD (95% CI)", transform=trA, ha="left", va="center",
         fontweight="bold", fontsize=6.2, color=NAVY)
axA.text(COL_P, hdr_y, "$P$", transform=trA, ha="left", va="center",
         fontweight="bold", fontsize=6.2, color=NAVY)
axA.plot([LEFT_HDR - 0.04, RULE_END], [hdr_y + 0.42, hdr_y + 0.42], transform=trA,
         color=NAVY, lw=0.7, clip_on=False)

axA.axvline(0, color=MUTED, lw=0.7, ls="--", zorder=1)

for kind, yi, label, r, tag in row_specs:
    if kind == "header":
        axA.text(LEFT_HDR, yi, label, transform=trA, ha="left", va="center",
                 fontweight="bold", fontsize=6.3, color=RED if tag == "BioT" else NAVY)
        axA.text(COL_CI, yi, f"({r})", transform=trA, ha="left", va="center",
                 fontsize=5.6, color=MUTED, style="italic")
    else:
        pval = r["pval"]
        is_meta = r["is_meta"]
        sig = pval < 0.05
        fill = (RED if tag == "BioT" else TEAL) if sig else "white"
        sz = 26 if is_meta else 21
        draw_ci_point(axA, r["b"], yi, r["lo"], r["hi"], fill_color=fill,
                      edge_color=NAVY, marker=r["shape"], size=sz, lw=0.95 if is_meta else 0.85)
        axA.text(LEFT_SUB, yi, label, transform=trA, ha="left", va="center",
                 fontsize=5.8, color=NAVY if is_meta else SLATE,
                 fontweight="bold" if is_meta else "normal")
        axA.text(COL_SNPS, yi, f"{r['nsnp']}" if r["nsnp"] is not None else "\u2014",
                 transform=trA, ha="right", va="center", fontsize=5.7, color=SLATE)
        axA.text(COL_NAT, yi, r["native"], transform=trA, ha="left", va="center",
                 fontsize=5.7, color=SLATE)
        axA.text(COL_CI, yi, fmt_ci(r["b"], r["lo"], r["hi"]), transform=trA, ha="left", va="center",
                 fontsize=5.7, color=NAVY, fontweight="bold" if is_meta and sig else "normal")
        axA.text(COL_P, yi, fmt_p(pval), transform=trA, ha="left", va="center",
                 fontsize=5.7, color=RED if (sig and tag == "BioT") else (NAVY if sig else MUTED),
                 fontweight="bold" if sig else "normal")

axA.set_xlim(-0.115, 0.115)
axA.set_xticks([-0.10, -0.05, 0.00, 0.05, 0.10])
axA.set_xticklabels([f"{MINUS}0.10", f"{MINUS}0.05", "0.00", "0.05", "0.10"], fontsize=5.6)
axA.set_ylim(y - 0.15, hdr_y - 0.55)
axA.set_yticks([])
axA.spines["left"].set_visible(False)
axA.set_xlabel("Liability SD per SD exposure\n\u2190 Lower insomnia (protective)",
               fontsize=6.0, labelpad=3)

legA_handles = [
    Line2D([], [], marker="s", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.4, label="FinnGen R13 (protective, $P$ < 0.05)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.4, label="FinnGen R13 (higher risk, $P$ < 0.05)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.4, label="UKB Female (MRlap)"),
    Line2D([], [], marker="D", color="none", markerfacecolor=RED, markeredgecolor=NAVY,
           markeredgewidth=0.6, markersize=4.4, label="Meta-analysis"),
]
fig.legend(handles=legA_handles, loc="lower left", bbox_to_anchor=(0.015, 0.012),
           frameon=False, fontsize=5.55, ncol=4, handletextpad=0.25, columnspacing=0.95)

# =============================================================================
# PANEL B: SNP Scatter — Bioavailable T (F) -> FinnGen R13 Insomnia (0% overlap)
# =============================================================================
sub_fg = u_bio_13.dropna(subset=["beta_BioT", "se_BioT", "beta_FG_R13", "se_FG_R13"]).copy()
flip_fg = sub_fg["beta_BioT"] < 0
sub_fg.loc[flip_fg, ["beta_BioT", "beta_FG_R13"]] *= -1
is_shbg_fg = (sub_fg["chr"].astype(str) == "17") & (sub_fg["pos"] >= 5.5e6) & (sub_fg["pos"] <= 9.5e6)

axB.axhline(0, color=GREY, lw=0.6, zorder=1)
h_non = sub_fg[~is_shbg_fg]
axB.errorbar(h_non["beta_BioT"], h_non["beta_FG_R13"],
             xerr=1.96 * h_non["se_BioT"], yerr=1.96 * h_non["se_FG_R13"],
             fmt="none", ecolor="#E5E9F0", elinewidth=0.35, zorder=1)
axB.scatter(h_non["beta_BioT"], h_non["beta_FG_R13"],
            s=8, color=SLATE, alpha=0.58, lw=0, zorder=2)

h_sh = sub_fg[is_shbg_fg]
axB.scatter(h_sh["beta_BioT"], h_sh["beta_FG_R13"],
            s=22, facecolor=TEAL, edgecolor=NAVY, lw=0.6, zorder=4)

b_fg_ivw  = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")]["b"].iloc[0])
b_fg_nosh = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "Excl. chr17 SHBG +-2Mb") & (r13_fwd["method"] == "IVW")]["b"].iloc[0])
b_fg_wm   = float(r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "Weighted median")]["b"].iloc[0])

xmax_b = sub_fg["beta_BioT"].max() * 1.08
xs_b = np.array([0.0, xmax_b])
axB.plot(xs_b, b_fg_ivw * xs_b,  color=RED,  ls="-",  lw=1.40, zorder=5)
axB.plot(xs_b, b_fg_nosh * xs_b, color=PLUM, ls="--", lw=1.25, zorder=5)
axB.plot(xs_b, b_fg_wm * xs_b,   color=TEAL, ls="-.", lw=1.15, zorder=4)

axB.set_xlim(0, xmax_b)
axB.set_ylim(-0.075, 0.075)
axB.set_yticks([-0.06, -0.03, 0.00, 0.03, 0.06])
axB.set_yticklabels([f"{MINUS}0.06", f"{MINUS}0.03", "0.00", "0.03", "0.06"])
axB.set_xlabel("SNP effect on bioavailable T (SD)", fontsize=6.2, labelpad=3)
axB.set_ylabel("SNP effect on FinnGen R13\ninsomnia (log-odds)", fontsize=6.2, labelpad=3)
axB.set_title("Bioavailable T \u2192 FinnGen R13\n(0% overlap, 137 SNPs, LOO 137/137)",
              fontsize=6.4, fontweight="bold", color=NAVY, loc="left", pad=5, linespacing=1.18)

legB = [
    Line2D([], [], color=RED,  ls="-",  lw=1.35, label="IVW (all SNPs)"),
    Line2D([], [], color=PLUM, ls="--", lw=1.25, label="IVW (excl. SHBG)"),
    Line2D([], [], color=TEAL, ls="-.", lw=1.15, label="Weighted median"),
    Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY,
           markersize=4.2, label="chr17 SHBG SNP"),
]
axB.legend(handles=legB, loc="upper right", frameon=True, facecolor="white",
           edgecolor=LIGHT, framealpha=0.92, fontsize=5.2, handlelength=1.4, borderpad=0.28, labelspacing=0.20)

# ---- Bold panel letters (single row: A and B) -------------------------------
fig.text(0.010, 0.968, "A", fontsize=11.0, fontweight="bold", color=NAVY, va="top", ha="left")
fig.text(0.700, 0.968, "B", fontsize=11.0, fontweight="bold", color=NAVY, va="top", ha="left")

save_standalone_and_a4(fig, OUT_DIR, "fig5_mr_remade")
