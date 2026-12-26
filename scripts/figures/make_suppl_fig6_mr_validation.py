#!/usr/bin/env python3
"""
Build publication-grade Nature-style 6-panel MR Validation & Sensitivity Audit Figure
(Supplementary Figure 6 — natively sized at 8.0 x 9.5 in for 1:1 A4 portrait export):
  All panels female-focused (no male rows), upgraded to FinnGen R13 (0% UKB overlap,
  1000G EUR, r² < 0.001, both-sides r² >= 0.8 proxies):
  Panel A: Zero-overlap FinnGen R13 (IVW & Weighted median) vs Sex-matched UKB Female (IVW & MRlap)
  Panel B: Bivariate LDSC empirical sample-overlap intercept (gcov_int, moved from Fig 5D) & genetic correlation (rg)
  Panel C: Chr17 SHBG, BMI & clumping sensitivity (Bioavailable T -> FinnGen R13 vs UKB Female)
  Panel D: Multivariable MR on FinnGen R13 (adjusting for SHBG & BMI) & Bidirectional Reverse MR
  Panel E: SNP-level scatter for Bioavailable T (F) -> UKB Female Insomnia (moved from Fig 5C)
  Panel F: Leave-one-out IVW stability for Bioavailable T (F) -> FinnGen R13 Insomnia

2026-12: SHBG removed as a univariable exposure / reverse-MR outcome (it remains
an MVMR covariate); SNP counts, leave-one-out summaries and axis limits are now
computed from the result tables instead of being typed in.

Outputs:
  remade_figures/fig_mr_validation_audit.{pdf,png,svg}
  remade_figures/a4_artboards/fig_mr_validation_audit_a4.pdf
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE_DIR  = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
DATA_DIR  = os.path.join(BASE_DIR, "remade_figures/data_cache")
RAW_CACHE = os.environ.get("MR_CACHE_DIR", "./cache/mr_validation")
OUT_DIR   = os.path.join(BASE_DIR, "remade_figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 6.2,
    "axes.titlesize": 6.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 6.2,
    "xtick.labelsize": 5.6,
    "ytick.labelsize": 5.6,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY  = "#1E293B"
SLATE = "#475569"
GREY  = "#CBD5E1"
LIGHT = "#E2E8F0"
PLUM  = "#7E57A0"
MINUS = "\u2212"

COL = {
    "BioT":   "#C83E4D",
    "TotalT": "#2B5C8F",
    "SHBG":   "#2E7D6B",
    "BMI":    "#D97724",
    "Null":   "#64748B",
}


def fmt_p_sci(p):
    if pd.isna(p):
        return ""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"$P={mant:.1f}\times 10^{{{exp}}}$"
    elif p < 0.05:
        return f"P={p:.3f}"
    else:
        return f"P={p:.2f}"


def fit_x(ax, pad_left=0.06, pad_right=0.40, include_zero=True):
    """Data-driven x-limits (leaves room on the right for P-value labels)."""
    x0, x1 = ax.dataLim.x0, ax.dataLim.x1
    if include_zero:
        x0, x1 = min(x0, 0.0), max(x1, 0.0)
    span = (x1 - x0) or 1.0
    ax.set_xlim(x0 - pad_left * span, x1 + pad_right * span)


def place_p(ax, items, gap=0.03):
    """Place P-value labels after x-limits are fixed: gap is a fraction of the axis span."""
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    for x_hi, y, txt, kw in items:
        ax.text(max(x_hi, 0.0) + gap * span, y, txt, ha="left", va="center", **kw)


def pick(df, **conds):
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= np.isclose(df[k], v) if isinstance(v, float) else (df[k] == v)
    return df[m]


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    r13_fwd  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_forward.tsv"), sep="\t")
    r13_loo  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_loo.tsv"), sep="\t")
    r13_rev  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_reverse.tsv"), sep="\t")
    r13_mvmr = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_mvmr.tsv"), sep="\t")
    r13_ldsc = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_ldsc.tsv"), sep="\t")

    univ  = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_univariable.tsv"), sep="\t")
    ldsc  = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_ldsc.tsv"), sep="\t")
    mrl   = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_mrlap.tsv"), sep="\t")
    rev   = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_reverse.tsv"), sep="\t")
    u_bio = pd.read_csv(os.path.join(RAW_CACHE, "univ_harm_BioT.tsv"), sep="\t")

    fig = plt.figure(figsize=(8.0, 9.5), facecolor="white")
    outer = gridspec.GridSpec(3, 2, figure=fig, left=0.150, right=0.982,
                              top=0.932, bottom=0.050, wspace=0.38, hspace=0.35,
                              width_ratios=[1.16, 1.0], height_ratios=[0.98, 1.08, 0.88])

    # ==========================================================================
    # PANEL A: Zero-overlap FinnGen R13 vs Sex-matched UKB Female (EUR r²<0.001)
    # ==========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.72)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    fg_specs = [
        ("Bioavailable T (F)", "BioT",   "BioT \u2192 R13 Ins."),
        ("Total T (F)",        "TotalT", "Total T \u2192 R13 Ins."),
        ("BMI (F)",            "BMI",    "BMI \u2192 R13 Ins."),
    ]
    y_pos_a1, y_lbl_a1 = [], []
    for idx, (exp_n, tag, lbl) in enumerate(reversed(fg_specs)):
        row_ivw = r13_fwd[(r13_fwd["exposure"] == exp_n) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") &
                          (r13_fwd["method"] == "IVW")].iloc[0]
        row_wm  = r13_fwd[(r13_fwd["exposure"] == exp_n) & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                          (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") &
                          (r13_fwd["method"] == "Weighted median")].iloc[0]
        c = COL[tag]
        ax_a1.errorbar(row_ivw["b"], idx + 0.14, xerr=1.96 * row_ivw["se"],
                       fmt="o", color=c, ecolor=c, elinewidth=1.05, capsize=1.8, ms=3.5, zorder=4)
        ax_a1.errorbar(row_wm["b"], idx - 0.14, xerr=1.96 * row_wm["se"],
                       fmt="^", mfc="white", mec=c, ecolor=c, alpha=0.88, elinewidth=0.80,
                       capsize=1.4, ms=3.0, zorder=3)
        x_hi = max(row_ivw["b"] + 1.96 * row_ivw["se"], row_wm["b"] + 1.96 * row_wm["se"])
        is_sig = row_ivw["pval"] < 0.05
        x_t = max(x_hi + 0.015, 0.018) if x_hi < 0 else x_hi + 0.015
        ax_a1.text(x_t, idx + 0.04, fmt_p_sci(row_ivw["pval"]),
                   ha="left", va="center", fontsize=5.2,
                   fontweight="bold" if is_sig else "normal",
                   color=c if is_sig else "#5D6D7E")
        y_pos_a1.append(idx); y_lbl_a1.append(lbl)

    ax_a1.axvline(0, color="#2C3E50", lw=0.65, ls=":", zorder=1)
    ax_a1.set_yticks(y_pos_a1); ax_a1.set_yticklabels(y_lbl_a1, fontsize=5.5)
    ax_a1.set_ylim(-0.6, len(fg_specs) - 0.4)
    fit_x(ax_a1)
    ax_a1.set_xlabel("Log-odds per SD (FinnGen R13)")
    ax_a1.set_title("0% UKB overlap: FinnGen R13", fontsize=6.6, pad=5)
    clean_ax(ax_a1)

    ukb_specs = [
        ("Bioavailable T (F)", "BioT",   "UKB Insomnia (Female)", "UKB_Female", "BioT \u2192 UKB Fem."),
        ("Total T (F)",        "TotalT", "UKB Insomnia (Female)", "UKB_Female", "Total T \u2192 UKB Fem."),
        ("BMI (F)",            "BMI",    "UKB Insomnia (Female)", "UKB_Female", "BMI \u2192 UKB Fem."),
    ]
    y_pos_a2, y_lbl_a2 = [], []
    for idx, (exp_n, tag, out_n, otag, lbl) in enumerate(reversed(ukb_specs)):
        row_ivw = univ[(univ["exposure"] == exp_n) & (univ["outcome"] == out_n) &
                       (univ["clump_r2"] == 0.001) & (univ["subset"] == "All") &
                       (univ["method"] == "IVW")].iloc[0]
        row_mrl = mrl[(mrl["exp_tag"] == tag) & (mrl["out_tag"] == otag)].iloc[0]
        c = COL[tag]
        ax_a2.errorbar(row_ivw["b"], idx + 0.14, xerr=1.96 * row_ivw["se"],
                       fmt="o", color=c, ecolor=c, elinewidth=1.05, capsize=1.8, ms=3.5, zorder=4)
        ax_a2.errorbar(row_mrl["alpha_mrlap_raw"], idx - 0.14, xerr=1.96 * row_mrl["se_mrlap_raw"],
                       fmt="D", mfc="white", mec=c, ecolor=c, alpha=0.88, elinewidth=0.80,
                       capsize=1.4, ms=2.9, zorder=3)
        x_hi = max(row_ivw["b"] + 1.96 * row_ivw["se"],
                   row_mrl["alpha_mrlap_raw"] + 1.96 * row_mrl["se_mrlap_raw"])
        is_sig = row_ivw["pval"] < 0.05
        ax_a2.text(x_hi + 0.005, idx + 0.04, fmt_p_sci(row_ivw["pval"]),
                   ha="left", va="center", fontsize=5.2,
                   fontweight="bold" if is_sig else "normal",
                   color=c if is_sig else "#5D6D7E")
        y_pos_a2.append(idx); y_lbl_a2.append(lbl)

    ax_a2.axvline(0, color="#2C3E50", lw=0.65, ls=":", zorder=1)
    ax_a2.set_yticks(y_pos_a2); ax_a2.set_yticklabels(y_lbl_a2, fontsize=5.5)
    ax_a2.set_ylim(-0.6, len(ukb_specs) - 0.4)
    fit_x(ax_a2)
    ax_a2.set_xlabel("Insomnia score \u03b2 per SD (UKB Fem.)")
    ax_a2.set_title("Sex-matched UKB Female", fontsize=6.6, pad=5)
    clean_ax(ax_a2)

    leg_a = [
        Line2D([0], [0], marker="o", color="#2C3E50", lw=1.0, ms=3.5, label="IVW (EUR r\u00b2 < 0.001)"),
        Line2D([0], [0], marker="^", color="#2C3E50", mfc="white", lw=0.8, ms=3.2, label="Weighted median (R13)"),
        Line2D([0], [0], marker="D", color="#2C3E50", mfc="white", lw=0.8, ms=3.0, label="MRlap overlap-corr. (UKB)"),
    ]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.06, 0.985),
               ncol=3, frameon=False, fontsize=5.7, handlelength=1.4, columnspacing=1.0)

    # ==========================================================================
    # PANEL B: Bivariate LDSC gcov_int (moved from Fig 5D) & rg
    # ==========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    b_rows = [
        ("Bioavailable T (F)", "BioT",   "R13",        "BioT \u00d7 FinnGen R13"),
        ("Total T (F)",        "TotalT", "R13",        "Total T \u00d7 FinnGen R13"),
        ("BMI (F)",            "BMI",    "R13",        "BMI \u00d7 FinnGen R13"),
        (None, None, None, None),
        ("BioT",               "BioT",   "UKB_Female", "BioT \u00d7 UKB Female"),
        ("TotalT",             "TotalT", "UKB_Female", "Total T \u00d7 UKB Female"),
        ("BMI",                "BMI",    "UKB_Female", "BMI \u00d7 UKB Female"),
    ]
    y_pos_b, y_lbl_b = [], []
    y_cur = 0.0
    for ek, ckey, ok, lbl in reversed(b_rows):
        if ek is None:
            ax_b1.axhline(y_cur - 0.12, color="#D5DBDB", lw=0.6, ls="--")
            ax_b2.axhline(y_cur - 0.12, color="#D5DBDB", lw=0.6, ls="--")
            y_cur += 0.52
            continue
        r = r13_ldsc[r13_ldsc["exposure"] == ek].iloc[0] if ok == "R13" else ldsc[(ldsc["tag1"] == ek) & (ldsc["tag2"] == ok)].iloc[0]
        c = COL[ckey]
        ax_b1.barh(y_cur, r["gcov_int"], height=0.52, color=c, alpha=0.22, edgecolor=c, lw=0.65)
        ax_b1.errorbar(r["gcov_int"], y_cur, xerr=1.96 * r["gcov_int_se"],
                       fmt="o", color=c, ecolor=c, elinewidth=0.95, capsize=1.5, ms=3.1, zorder=4)
        if r["gcov_int_p"] < 0.05:
            star = "***" if r["gcov_int_p"] < 1e-3 else ("**" if r["gcov_int_p"] < 0.01 else "*")
            off = 0.005 if r["gcov_int"] >= 0 else -0.005
            x_txt = r["gcov_int"] + (1.96 * r["gcov_int_se"] + off if r["gcov_int"] >= 0 else -1.96 * r["gcov_int_se"] + off)
            ax_b1.text(x_txt, y_cur, star, ha="left" if r["gcov_int"] >= 0 else "right",
                       va="center", fontsize=6.4, fontweight="bold", color=c)

        ax_b2.barh(y_cur, r["rg"], height=0.52, color=c, alpha=0.22, edgecolor=c, lw=0.65)
        ax_b2.errorbar(r["rg"], y_cur, xerr=1.96 * r["rg_se"],
                       fmt="s", color=c, ecolor=c, elinewidth=0.95, capsize=1.5, ms=3.0, zorder=4)
        if r["rg_p"] < 0.05:
            star = "***" if r["rg_p"] < 1e-3 else ("**" if r["rg_p"] < 0.01 else "*")
            off = 0.018 if r["rg"] >= 0 else -0.018
            x_txt = r["rg"] + (1.96 * r["rg_se"] + off if r["rg"] >= 0 else -1.96 * r["rg_se"] + off)
            ax_b2.text(x_txt, y_cur, star, ha="left" if r["rg"] >= 0 else "right",
                       va="center", fontsize=6.4, fontweight="bold", color=c)

        y_pos_b.append(y_cur); y_lbl_b.append(lbl); y_cur += 1.0

    ax_b1.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_b2.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_b1.set_yticks(y_pos_b); ax_b1.set_yticklabels(y_lbl_b, fontsize=5.4)
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    fit_x(ax_b1, pad_left=0.12, pad_right=0.15)
    fit_x(ax_b2, pad_left=0.12, pad_right=0.15)
    ax_b1.set_xlabel("LDSC intercept (overlap \u00d7 \u03c1)")
    ax_b2.set_xlabel(r"Genetic correlation ($r_{\mathrm{g}}$)")
    ax_b1.set_title("Empirical sample overlap", fontsize=6.6, pad=5)
    ax_b2.set_title("Genome-wide genetic correlation", fontsize=6.6, pad=5)
    clean_ax(ax_b1); clean_ax(ax_b2)

    # ==========================================================================
    # PANEL C: Locus, Pleiotropy & Clumping Dissection (Bioavailable T (F))
    # ==========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.95)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    c1_specs = [
        ("All",                       0.001, "IVW",             "All SNPs (r\u00b2<0.001)"),
        ("Excl. SHBG +-250kb",        0.001, "IVW",             "Excl. SHBG \u00b1250kb"),
        ("Excl. chr17 SHBG +-2Mb",    0.001, "IVW",             "Excl. SHBG \u00b12Mb"),
        ("Excl. BMI GWS SNPs",        0.001, "IVW",             "Excl. BMI SNPs"),
        ("Excl. SHBG & BMI GWS SNPs", 0.001, "IVW",             "Excl. SHBG+BMI"),
        ("Cis-SHBG only",             0.001, "IVW",             "Cis-SHBG only"),
        ("All",                       0.001, "Weighted median", "Weighted median"),
        ("All",                       0.010, "IVW",             "EUR r\u00b2<0.01 IVW"),
    ]
    c1_specs = [sp for sp in c1_specs if len(pick(r13_fwd, exposure="Bioavailable T (F)", outcome="FinnGen R13 Insomnia",
                                                    clump_r2=sp[1], subset=sp[0], method=sp[2]))]
    y_c1, lbl_c1, p_c1 = [], [], []
    for idx, (sub_n, r2v, meth, lbl) in enumerate(reversed(c1_specs)):
        row = pick(r13_fwd, exposure="Bioavailable T (F)", outcome="FinnGen R13 Insomnia",
                   clump_r2=r2v, subset=sub_n, method=meth).iloc[0]
        lbl = f"{lbl} (K={int(row['nsnp'])})"
        is_sig = row["pval"] < 0.05
        col_pt = COL["SHBG"] if sub_n == "Cis-SHBG only" else (COL["BioT"] if is_sig else "#5D6D7E")
        mk = "s" if r2v > 0.005 else ("^" if meth == "Weighted median" else "o")
        ax_c1.errorbar(row["b"], idx, xerr=1.96 * row["se"], fmt=mk, color=col_pt,
                       ecolor=col_pt, elinewidth=0.95, capsize=1.6, ms=3.2, zorder=4)
        p_c1.append((row["b"] + 1.96 * row["se"], idx, fmt_p_sci(row["pval"]),
                     dict(fontsize=5.0, fontweight="bold" if is_sig else "normal", color=col_pt)))
        y_c1.append(idx); lbl_c1.append(lbl)

    ax_c1.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_c1.set_yticks(y_c1); ax_c1.set_yticklabels(lbl_c1, fontsize=5.2)
    fit_x(ax_c1, pad_right=0.55)
    place_p(ax_c1, p_c1)
    ax_c1.set_xlabel("Log-odds per SD BioT")
    ax_c1.set_title("BioT \u2192 FinnGen R13 Insomnia", fontsize=6.6, pad=5)
    clean_ax(ax_c1)

    c2_specs = [
        ("All",                   0.001, "IVW",             "All"),
        ("Excl. chr17 SHBG",      0.001, "IVW",             "Excl. SHBG"),
        ("Excl. SHBG & BMI SNPs", 0.001, "IVW",             "Excl. SHBG+BMI"),
        ("All",                   0.001, "Weighted median", "Weighted median"),
        ("All",                   0.3,   "LD-corr IVW",     "r\u00b2<0.3 LD-corr All"),
        ("Cis-SHBG only",         0.3,   "LD-corr IVW",     "r\u00b2<0.3 Cis-SHBG"),
        ("Excl. chr17 SHBG",      0.3,   "LD-corr IVW",     "r\u00b2<0.3 Excl. SHBG"),
    ]
    c2_specs = [sp for sp in c2_specs if len(pick(univ, exposure="Bioavailable T (F)", outcome="UKB Insomnia (Female)",
                                                    clump_r2=sp[1], subset=sp[0], method=sp[2]))]
    y_c2, lbl_c2, p_c2 = [], [], []
    for idx, (sub_n, r2v, meth, lbl) in enumerate(reversed(c2_specs)):
        row = pick(univ, exposure="Bioavailable T (F)", outcome="UKB Insomnia (Female)",
                   clump_r2=r2v, subset=sub_n, method=meth).iloc[0]
        lbl = f"{lbl} (K={int(row['nsnp'])})"
        is_sig = row["pval"] < 0.05
        col_pt = COL["SHBG"] if sub_n == "Cis-SHBG only" else (COL["BioT"] if is_sig else "#5D6D7E")
        mk = "s" if r2v == 0.3 else ("^" if meth == "Weighted median" else "o")
        ax_c2.errorbar(row["b"], idx, xerr=1.96 * row["se"], fmt=mk, color=col_pt,
                       ecolor=col_pt, elinewidth=0.95, capsize=1.6, ms=3.2, zorder=4)
        p_c2.append((row["b"] + 1.96 * row["se"], idx, fmt_p_sci(row["pval"]),
                     dict(fontsize=5.0, fontweight="bold" if is_sig else "normal", color=col_pt)))
        y_c2.append(idx); lbl_c2.append(lbl)

    ax_c2.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_c2.set_yticks(y_c2); ax_c2.set_yticklabels(lbl_c2, fontsize=5.2)
    fit_x(ax_c2, pad_right=0.55)
    place_p(ax_c2, p_c2)
    ax_c2.set_xlabel("UKB Female \u03b2 per SD BioT")
    ax_c2.set_title("BioT \u2192 UKB Female Insomnia", fontsize=6.6, pad=5)
    clean_ax(ax_c2)

    # ==========================================================================
    # PANEL D: Multivariable MR (FinnGen R13) & Reverse MR (R13 + UKB Female)
    # ==========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], hspace=0.58, height_ratios=[1.22, 1.02])
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    d1_specs = [
        ("TotalT_SHBG",     "TotalT", "Total T (+SHBG)"),
        ("BioT_BMI",        "BioT",   "BioT (+BMI)"),
        ("BioT_SHBG",       "BioT",   "BioT (+SHBG)"),
        ("BioT_SHBG_BMI",   "BioT",   "BioT (+SHBG+BMI)"),
        ("BioT_SHBG_BMI",   "BMI",    "BMI (+BioT+SHBG)"),
    ]
    y_d1, lbl_d1 = [], []
    for idx, (mod, etag, lbl) in enumerate(reversed(d1_specs)):
        row = r13_mvmr[(r13_mvmr["model"] == mod) & (r13_mvmr["exposure"] == etag)].iloc[0]
        c = COL[etag]
        is_sig = row["pval"] < 0.05
        ax_d1.errorbar(row["b"], idx, xerr=1.96 * row["se"],
                       fmt="o", color=c, ecolor=c, elinewidth=0.95, capsize=1.6, ms=3.2, zorder=4)
        txt = f"{fmt_p_sci(row['pval'])} " + rf"($F_{{\mathrm{{SW}}}}$={row['F_SW']:.0f})"
        ax_d1.text(row["b"] + 1.96 * row["se"] + 0.012, idx, txt,
                   ha="left", va="center", fontsize=5.0,
                   fontweight="bold" if is_sig else "normal",
                   color=c if is_sig else "#5D6D7E")
        y_d1.append(idx); lbl_d1.append(lbl)

    ax_d1.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_d1.set_yticks(y_d1); ax_d1.set_yticklabels(lbl_d1, fontsize=5.2)
    fit_x(ax_d1, pad_right=0.9)
    ax_d1.set_xlabel("Direct MVMR log-odds on FinnGen R13")
    ax_d1.set_title("Multivariable MR (FinnGen R13, female exposures)", fontsize=6.6, pad=4)
    clean_ax(ax_d1)

    d2_specs = [
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "Bioavailable T (F)", "BioT",   "FinnGen R13 Ins. \u2192 BioT"),
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "Total T (F)",        "TotalT", "FinnGen R13 Ins. \u2192 Total T"),
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "BMI (F)",            "BMI",    "FinnGen R13 Ins. \u2192 BMI"),
        ("ukb", "UKB Insomnia (Female, p<5e-8)", "Bioavailable T (F)", "BioT",   "UKB Fem. Ins. \u2192 BioT"),
        ("ukb", "UKB Insomnia (Female, p<5e-8)", "BMI (F)",            "BMI",    "UKB Fem. Ins. \u2192 BMI"),
    ]
    d2_specs = [sp for sp in d2_specs
                if len(pick(r13_rev if sp[0] == "r13" else rev, exposure=sp[1], outcome=sp[2], method="IVW"))]
    n_ukb_d2 = sum(sp[0] == "ukb" for sp in d2_specs)
    y_d2, lbl_d2 = [], []
    for idx, (src, ex, oc, tag, lbl) in enumerate(reversed(d2_specs)):
        tbl = r13_rev if src == "r13" else rev
        row = tbl[(tbl["exposure"] == ex) & (tbl["outcome"] == oc) & (tbl["method"] == "IVW")].iloc[0]
        c = COL[tag]
        is_sig = row["pval"] < 0.05
        ax_d2.errorbar(row["b"], idx, xerr=1.96 * row["se"],
                       fmt="s", color=c, ecolor=c, elinewidth=0.95, capsize=1.6, ms=3.0, zorder=4)
        if row["b"] < -0.15:
            ax_d2.text(row["b"] - 1.96 * row["se"] - 0.03, idx, fmt_p_sci(row["pval"]),
                       ha="right", va="center", fontsize=5.0,
                       fontweight="bold" if is_sig else "normal", color=c if is_sig else "#5D6D7E")
        else:
            ax_d2.text(row["b"] + 1.96 * row["se"] + 0.03, idx, fmt_p_sci(row["pval"]),
                       ha="left", va="center", fontsize=5.0,
                       fontweight="bold" if is_sig else "normal", color=c if is_sig else "#5D6D7E")
        y_d2.append(idx); lbl_d2.append(lbl)

    ax_d2.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    if 0 < n_ukb_d2 < len(d2_specs):
        ax_d2.axhline(n_ukb_d2 - 0.5, color="#D5DBDB", lw=0.6, ls="--")
    ax_d2.set_yticks(y_d2); ax_d2.set_yticklabels(lbl_d2, fontsize=5.2)
    fit_x(ax_d2, pad_left=0.25, pad_right=0.35)
    ax_d2.set_xlabel("Reverse MR effect on female testosterone / BMI (SD)")
    ax_d2.set_title("Reverse MR: Insomnia \u2192 female testosterone / BMI", fontsize=6.6, pad=4)
    clean_ax(ax_d2)

    # ==========================================================================
    # PANEL E (moved from Fig 5C): SNP Scatter — BioT (F) -> UKB Female Insomnia
    # ==========================================================================
    ax_e = fig.add_subplot(outer[2, 0])
    sub_uk = u_bio.dropna(subset=["beta_BioT", "se_BioT", "beta_UKB_Female", "se_UKB_Female"]).copy()
    flip_uk = sub_uk["beta_BioT"] < 0
    sub_uk.loc[flip_uk, ["beta_BioT", "beta_UKB_Female"]] *= -1
    is_shbg_uk = (sub_uk["chr"] == 17) & (sub_uk["pos"] >= 5.5e6) & (sub_uk["pos"] <= 9.5e6)

    w_u = 1.0 / (sub_uk["se_UKB_Female"].values ** 2)
    b_u0 = np.sum(w_u * sub_uk["beta_BioT"].values * sub_uk["beta_UKB_Female"].values) / np.sum(w_u * sub_uk["beta_BioT"].values ** 2)
    qi_u = w_u * (sub_uk["beta_UKB_Female"].values - b_u0 * sub_uk["beta_BioT"].values) ** 2
    is_out_uk = qi_u > 10.83

    ax_e.axhline(0, color=GREY, lw=0.6, zorder=1)
    h_u_reg = sub_uk[~is_shbg_uk & ~is_out_uk]
    ax_e.errorbar(h_u_reg["beta_BioT"], h_u_reg["beta_UKB_Female"],
                  xerr=1.96 * h_u_reg["se_BioT"], yerr=1.96 * h_u_reg["se_UKB_Female"],
                  fmt="none", ecolor="#E5E9F0", elinewidth=0.35, zorder=1)
    ax_e.scatter(h_u_reg["beta_BioT"], h_u_reg["beta_UKB_Female"],
                 s=9, color=SLATE, alpha=0.58, lw=0, zorder=2)
    ax_e.scatter(sub_uk[is_shbg_uk]["beta_BioT"], sub_uk[is_shbg_uk]["beta_UKB_Female"],
                 s=24, facecolor=COL["SHBG"], edgecolor=NAVY, lw=0.6, zorder=4)
    ax_e.scatter(sub_uk[is_out_uk]["beta_BioT"], sub_uk[is_out_uk]["beta_UKB_Female"],
                 s=24, facecolor="none", edgecolor=COL["BMI"], lw=0.95, zorder=4)

    r_uk_mrl = mrl[(mrl["exp_tag"] == "BioT") & (mrl["out_tag"] == "UKB_Female")].iloc[0]
    b_uk_ivw = float(r_uk_mrl["alpha_raw"])
    b_uk_mrl = float(r_uk_mrl["alpha_mrlap_raw"])
    b_uk_wm  = float(univ[(univ["exposure"] == "Bioavailable T (F)") & (univ["outcome"] == "UKB Insomnia (Female)") &
                          (univ["clump_r2"] == 0.001) & (univ["subset"] == "All") & (univ["method"] == "Weighted median")]["b"].iloc[0])

    xmax_e = sub_uk["beta_BioT"].max() * 1.08
    xs_e = np.array([0.0, xmax_e])
    ax_e.plot(xs_e, b_uk_ivw * xs_e, color=COL["BioT"], ls="-",  lw=1.35, zorder=5)
    ax_e.plot(xs_e, b_uk_mrl * xs_e, color=PLUM,        ls="--", lw=1.30, zorder=5)
    ax_e.plot(xs_e, b_uk_wm  * xs_e, color=COL["SHBG"], ls="-.", lw=1.15, zorder=4)

    ax_e.set_xlim(0, xmax_e)
    _ye = max(0.024, float(np.nanmax(np.abs(sub_uk["beta_UKB_Female"]))) * 1.10)
    ax_e.set_ylim(-_ye, _ye)
    ax_e.set_xlabel("SNP effect on bioavailable T (SD)")
    ax_e.set_ylabel("SNP effect on UKB female insomnia (\u03b2)")
    ax_e.set_title(f"Bioavailable T \u2192 UKB Female (sex-matched, {len(sub_uk)} SNPs, MRlap-corr.)", fontsize=6.6, pad=5)
    clean_ax(ax_e)

    leg_e = [
        Line2D([], [], color=COL["BioT"], ls="-",  lw=1.35, label="IVW (raw)"),
        Line2D([], [], color=PLUM,        ls="--", lw=1.30, label="MRlap overlap-corr."),
        Line2D([], [], color=COL["SHBG"], ls="-.", lw=1.15, label="Weighted median"),
        Line2D([], [], marker="o", color="none", markerfacecolor=COL["SHBG"], markeredgecolor=NAVY, markersize=4.2, label="chr17 SHBG SNP"),
        Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=COL["BMI"], markeredgewidth=0.9, markersize=4.2, label="Cochran $Q_i$ > 10.83"),
    ]
    ax_e.legend(handles=leg_e, loc="upper right", frameon=True, facecolor="white",
                edgecolor=LIGHT, framealpha=0.92, fontsize=5.0, handlelength=1.4, borderpad=0.28, labelspacing=0.18, ncol=2)

    # ==========================================================================
    # PANEL F: Leave-one-out IVW Stability on FinnGen R13 (137/137 P < 0.05)
    # ==========================================================================
    ax_f = fig.add_subplot(outer[2, 1])
    loo_bio = r13_loo[r13_loo["exposure"] == "Bioavailable T (F)"].sort_values("b").reset_index(drop=True)
    full_r13 = r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                       (r13_fwd["clump_r2"] == 0.001) & (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")].iloc[0]
    y_l = np.arange(len(loo_bio))
    or_l = np.exp(loo_bio["b"].values)
    lo_l = np.exp(loo_bio["b"].values - 1.96 * loo_bio["se"].values)
    hi_l = np.exp(loo_bio["b"].values + 1.96 * loo_bio["se"].values)

    ax_f.axvline(1.0, color="#2C3E50", lw=0.7, ls=":", zorder=1)
    ax_f.axvline(float(full_r13["OR"]), color=COL["BioT"], lw=1.0, ls="--", alpha=0.85, zorder=2)
    ax_f.hlines(y_l, lo_l, hi_l, color=COL["BioT"], alpha=0.28, lw=0.55, zorder=2)
    ax_f.scatter(or_l, y_l, s=3.5, color=COL["BioT"], alpha=0.85, lw=0, zorder=3)

    ax_f.text(0.03, 0.94,
              f"{int((loo_bio['p'] < 0.05).sum())} / {len(loo_bio)} drops P < 0.05\nLOO OR: {or_l.min():.3f}\u2013{or_l.max():.3f}\nLOO P: {loo_bio['p'].min():.3f}\u2013{loo_bio['p'].max():.3f}",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=5.3, fontweight="bold", color=NAVY,
              linespacing=1.22, bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=LIGHT, lw=0.6))

    _span = max(hi_l.max(), 1.0) - lo_l.min()
    ax_f.set_xlim(lo_l.min() - 0.05 * _span, max(hi_l.max(), 1.0) + 0.05 * _span)
    ax_f.set_ylim(-4, len(loo_bio) + 4)
    _yt = np.unique(np.linspace(0, len(loo_bio) - 1, 4).round().astype(int))
    ax_f.set_yticks(_yt)
    ax_f.set_yticklabels([str(v + 1) for v in _yt])
    ax_f.set_xlabel("Leave-one-out IVW odds ratio (95% CI)")
    ax_f.set_ylabel("Omitted instrument (sorted)")
    ax_f.set_title("Leave-one-out IVW stability (BioT \u2192 FinnGen R13)", fontsize=6.6, pad=5)
    clean_ax(ax_f)

    for tag, (xf, yf) in [("A", (0.012, 0.985)), ("B", (0.515, 0.985)),
                          ("C", (0.012, 0.652)), ("D", (0.515, 0.652)),
                          ("E", (0.012, 0.295)), ("F", (0.515, 0.295))]:
        fig.text(xf, yf, tag, fontsize=11.0, fontweight="bold", color=NAVY, va="top", ha="left")

    save_standalone_and_a4(fig, OUT_DIR, "fig_mr_validation_audit")
    plt.close(fig)


if __name__ == "__main__":
    main()
