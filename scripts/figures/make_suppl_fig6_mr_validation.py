#!/usr/bin/env python3
"""
Extended Data Fig. 6: MR sensitivity analyses (UK Biobank female exposures ->
FinnGen R13 clinical insomnia ONLY; 1000G EUR, r2 < 0.01, 10 Mb, bidirectional
r2 >= 0.8 proxies; within-cohort UKB-only insomnia analysis excluded).
Natively 8.0 x 6.4 in.
  Panel A: Bivariate LDSC cross-trait intercept (gcov_int) and genetic
           correlation (r_g) for each UKB female exposure vs FinnGen R13 insomnia
  Panel B: Covariance-aware multivariable MR on FinnGen R13 insomnia (SHBG, BMI
           adjustment; SHBG estimates at fixed bioavailable or total T)
  Panel C: Bidirectional reverse MR (FinnGen R13 insomnia -> female exposures,
           P < 5e-8 and suggestive P < 1e-6)
  Panel D: Leave-one-out IVW across all female bioavailable T instruments on
           FinnGen R13 clinical insomnia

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
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE_DIR = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
DATA_DIR = os.path.join(BASE_DIR, "remade_figures/data_cache")
OUT_DIR  = os.path.join(BASE_DIR, "remade_figures")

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

NAVY  = "#18181B"
SLATE = "#4B5563"
GREY  = "#CFCFD0"
LIGHT = "#E5E7EB"
MINUS = "\u2212"

COL = {
    "BioT":   "#DC262F",
    "TotalT": "#16A9E8",
    "SHBG":   "#7C3AED",
    "BMI":    "#88898A",
    "Null":   "#88898A",
}


def fmt_p_sci(p):
    if pd.isna(p):
        return ""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"$P={mant:.1f}\times 10^{{{exp}}}$"
    elif p < 0.05:
        return f"$P$={p:.3f}"
    else:
        return f"$P$={p:.2f}"


def fit_x(ax, pad_left=0.08, pad_right=0.40, include_zero=True):
    x0, x1 = ax.dataLim.x0, ax.dataLim.x1
    if include_zero:
        x0, x1 = min(x0, 0.0), max(x1, 0.0)
    span = (x1 - x0) or 1.0
    ax.set_xlim(x0 - pad_left * span, x1 + pad_right * span)


def place_p(ax, items, gap=0.03):
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    for x_hi, y, txt, kw in items:
        ax.text(max(x_hi, 0.0) + gap * span, y, txt, ha="left", va="center", **kw)


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def main():
    r13_fwd  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_forward.tsv"), sep="\t")
    r13_loo  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_loo.tsv"), sep="\t")
    r13_rev  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_reverse.tsv"), sep="\t")
    r13_mvmr = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_mvmr.tsv"), sep="\t")
    r13_ldsc = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_ldsc.tsv"), sep="\t")
    if "pair_type" in r13_ldsc.columns:
        r13_ldsc = r13_ldsc[r13_ldsc["pair_type"] == "exposure_outcome"].copy()

    fig = plt.figure(figsize=(8.0, 6.2), facecolor="white")
    outer = gridspec.GridSpec(2, 2, figure=fig, left=0.178, right=0.980,
                              top=0.928, bottom=0.080, wspace=0.40, hspace=0.38,
                              width_ratios=[1.06, 1.0])

    # ==========================================================================
    # PANEL A: Bivariate LDSC (UKB female exposures vs FinnGen R13 insomnia)
    # ==========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    b_rows = [
        ("Bioavailable T (F)", "BioT",   "BioT (F) \u00d7 FinnGen R13"),
        ("Total T (F)",        "TotalT", "Total T (F) \u00d7 FinnGen R13"),
        ("SHBG (F)",           "SHBG",   "SHBG (F) \u00d7 FinnGen R13"),
        ("BMI (F)",            "BMI",    "BMI (F) \u00d7 FinnGen R13"),
    ]
    b_rows = [row for row in b_rows if (r13_ldsc["exposure"] == row[0]).any()]
    y_pos_b, y_lbl_b = [], []
    for y_cur, (ek, ckey, lbl) in enumerate(reversed(b_rows)):
        r = r13_ldsc[r13_ldsc["exposure"] == ek].iloc[0]
        c = COL[ckey]
        ax_b1.barh(y_cur, r["gcov_int"], height=0.50, color=c, alpha=0.22, edgecolor=c, lw=0.65)
        ax_b1.errorbar(r["gcov_int"], y_cur, xerr=1.96 * r["gcov_int_se"],
                       fmt="o", color=c, ecolor=c, elinewidth=0.95, capsize=1.5, ms=3.2, zorder=4)
        if r["gcov_int_p"] < 0.05:
            star = "***" if r["gcov_int_p"] < 1e-3 else ("**" if r["gcov_int_p"] < 0.01 else "*")
            off = 0.004 if r["gcov_int"] >= 0 else -0.004
            x_txt = r["gcov_int"] + (1.96 * r["gcov_int_se"] + off if r["gcov_int"] >= 0 else -1.96 * r["gcov_int_se"] + off)
            ax_b1.text(x_txt, y_cur, star, ha="left" if r["gcov_int"] >= 0 else "right",
                       va="center", fontsize=6.4, fontweight="bold", color=c)

        ax_b2.barh(y_cur, r["rg"], height=0.50, color=c, alpha=0.22, edgecolor=c, lw=0.65)
        ax_b2.errorbar(r["rg"], y_cur, xerr=1.96 * r["rg_se"],
                       fmt="s", color=c, ecolor=c, elinewidth=0.95, capsize=1.5, ms=3.1, zorder=4)
        if r["rg_p"] < 0.05:
            star = "***" if r["rg_p"] < 1e-3 else ("**" if r["rg_p"] < 0.01 else "*")
            off = 0.014 if r["rg"] >= 0 else -0.014
            x_txt = r["rg"] + (1.96 * r["rg_se"] + off if r["rg"] >= 0 else -1.96 * r["rg_se"] + off)
            ax_b2.text(x_txt, y_cur, star, ha="left" if r["rg"] >= 0 else "right",
                       va="center", fontsize=6.4, fontweight="bold", color=c)

        y_pos_b.append(y_cur); y_lbl_b.append(lbl)

    ax_b1.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_b2.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_b1.set_yticks(y_pos_b); ax_b1.set_yticklabels(y_lbl_b, fontsize=5.4)
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    fit_x(ax_b1, pad_left=0.25, pad_right=0.25)
    fit_x(ax_b2, pad_left=0.28, pad_right=0.28)
    ax_b1.set_xlabel("Cross-trait intercept")
    ax_b2.set_xlabel(r"$r_{\mathrm{g}}$")
    ax_b1.set_title("LDSC intercept", fontsize=6.6, pad=5)
    ax_b2.set_title("Genetic correlation", fontsize=6.6, pad=5)
    clean_ax(ax_b1); clean_ax(ax_b2)

    # ==========================================================================
    # PANEL B: Covariance-aware Multivariable MR on FinnGen R13 insomnia
    # ==========================================================================
    ax_d1 = fig.add_subplot(outer[0, 1])
    d1_specs = [
        ("BioT_SHBG",       "BioT",   "BioT (+SHBG)"),
        ("BioT_SHBG",       "SHBG",   "SHBG (+BioT)"),
        ("BioT_BMI",        "BioT",   "BioT (+BMI)"),
        ("BioT_SHBG_BMI",   "BioT",   "BioT (+SHBG+BMI)"),
        ("TotalT_SHBG",     "TotalT", "Total T (+SHBG)"),
        ("TotalT_SHBG",     "SHBG",   "SHBG (+Total T)"),
        ("TotalT_SHBG_BMI", "SHBG",   "SHBG (+Total T+BMI)"),
    ]
    y_d1, lbl_d1, p_d1 = [], [], []
    for idx, (mod, etag, lbl) in enumerate(reversed(d1_specs)):
        row = r13_mvmr[(r13_mvmr["model"] == mod) & (r13_mvmr["exposure"] == etag)].iloc[0]
        c = COL[etag]
        is_sig = row["pval"] < 0.05
        ax_d1.errorbar(row["b"], idx, xerr=1.96 * row["se"],
                       fmt="o", color=c, ecolor=c, elinewidth=0.95, capsize=1.6, ms=3.2, zorder=4)
        txt = f"{fmt_p_sci(row['pval'])} " + rf"($F_{{\mathrm{{SW}}}}$={row['F_SW']:.0f})"
        p_d1.append((row["b"] + 1.96 * row["se"], idx, txt,
                     dict(fontsize=5.0, fontweight="bold" if is_sig else "normal",
                          color=c if is_sig else "#5D6D7E")))
        y_d1.append(idx); lbl_d1.append(lbl)

    ax_d1.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_d1.set_yticks(y_d1); ax_d1.set_yticklabels(lbl_d1, fontsize=5.2)
    fit_x(ax_d1, pad_left=0.10, pad_right=0.95)
    place_p(ax_d1, p_d1, gap=0.025)
    ax_d1.set_xlabel("Log-odds per SD exposure")
    ax_d1.set_title("Multivariable MR (FinnGen R13 insomnia)", fontsize=6.6, pad=4)
    clean_ax(ax_d1)

    # ==========================================================================
    # PANEL C: Reverse MR (FinnGen R13 insomnia -> UKB female exposures ONLY)
    # ==========================================================================
    ax_d2 = fig.add_subplot(outer[1, 0])
    d2_specs = [
        ("FinnGen R13 Insomnia (p<5e-8)", "Bioavailable T (F)", "BioT",   r"Insomnia ($P<5\times 10^{-8}$) $\rightarrow$ BioT"),
        ("FinnGen R13 Insomnia (p<5e-8)", "Total T (F)",        "TotalT", r"Insomnia ($P<5\times 10^{-8}$) $\rightarrow$ Total T"),
        ("FinnGen R13 Insomnia (p<5e-8)", "BMI (F)",            "BMI",    r"Insomnia ($P<5\times 10^{-8}$) $\rightarrow$ BMI"),
        (None, None, None, None),
        ("FinnGen R13 Insomnia (p<1e-6)", "Bioavailable T (F)", "BioT",   r"Insomnia ($P<10^{-6}$) $\rightarrow$ BioT"),
        ("FinnGen R13 Insomnia (p<1e-6)", "Total T (F)",        "TotalT", r"Insomnia ($P<10^{-6}$) $\rightarrow$ Total T"),
        ("FinnGen R13 Insomnia (p<1e-6)", "BMI (F)",            "BMI",    r"Insomnia ($P<10^{-6}$) $\rightarrow$ BMI"),
    ]
    y_d2, lbl_d2, p_d2 = [], [], []
    y_cur = 0.0
    for ex, oc, tag, lbl in reversed(d2_specs):
        if ex is None:
            ax_d2.axhline(y_cur - 0.12, color="#D5DBDB", lw=0.6, ls="--")
            y_cur += 0.50
            continue
        sub = r13_rev[(r13_rev["exposure"] == ex) & (r13_rev["outcome"] == oc) & (r13_rev["method"] == "IVW")]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        c = COL[tag]
        is_sig = row["pval"] < 0.05
        ax_d2.errorbar(row["b"], y_cur, xerr=1.96 * row["se"],
                       fmt="s", color=c, ecolor=c, elinewidth=0.95, capsize=1.6, ms=3.0, zorder=4)
        p_d2.append((row["b"] + 1.96 * row["se"], y_cur,
                     f"{fmt_p_sci(row['pval'])} (K={int(row['nsnp'])})",
                     dict(fontsize=5.0, fontweight="bold" if is_sig else "normal",
                          color=c if is_sig else "#5D6D7E")))
        y_d2.append(y_cur); lbl_d2.append(lbl); y_cur += 1.0

    ax_d2.axvline(0, color="#2C3E50", lw=0.65, ls=":")
    ax_d2.set_yticks(y_d2); ax_d2.set_yticklabels(lbl_d2, fontsize=5.0)
    fit_x(ax_d2, pad_left=0.12, pad_right=0.62)
    place_p(ax_d2, p_d2, gap=0.03)
    ax_d2.set_xlabel("Effect on exposure (SD)")
    ax_d2.set_title("Reverse MR (FinnGen R13 insomnia \u2192 exposure)", fontsize=6.6, pad=4)
    clean_ax(ax_d2)

    # ==========================================================================
    # PANEL D: Leave-one-out IVW stability on FinnGen R13
    # ==========================================================================
    ax_f = fig.add_subplot(outer[1, 1])
    loo_bio = r13_loo[r13_loo["exposure"] == "Bioavailable T (F)"].sort_values("b").reset_index(drop=True)
    full_r13 = r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") &
                       (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                       (r13_fwd["subset"] == "All") &
                       (r13_fwd["method"] == "IVW")].iloc[0]
    y_l = np.arange(len(loo_bio))
    or_l = np.exp(loo_bio["b"].values)
    lo_l = np.exp(loo_bio["b"].values - 1.96 * loo_bio["se"].values)
    hi_l = np.exp(loo_bio["b"].values + 1.96 * loo_bio["se"].values)

    ax_f.axvline(1.0, color="#2C3E50", lw=0.7, ls=":", zorder=1)
    ax_f.axvline(float(full_r13["OR"]), color=COL["BioT"], lw=1.0, ls="--", alpha=0.85, zorder=2)
    ax_f.hlines(y_l, lo_l, hi_l, color=COL["BioT"], alpha=0.28, lw=0.55, zorder=2)
    ax_f.scatter(or_l, y_l, s=3.5, color=COL["BioT"], alpha=0.85, lw=0, zorder=3)

    ax_f.text(0.03, 0.94,
              f"$P$ < 0.05 in {int((loo_bio['p'] < 0.05).sum())}/{len(loo_bio)}\nOR {or_l.min():.3f}\u2013{or_l.max():.3f}\n$P$ {loo_bio['p'].min():.3f}\u2013{loo_bio['p'].max():.3f}",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=5.3, fontweight="bold", color=NAVY,
              linespacing=1.22, bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=LIGHT, lw=0.6))

    _span = max(hi_l.max(), 1.0) - lo_l.min()
    ax_f.set_xlim(lo_l.min() - 0.05 * _span, max(hi_l.max(), 1.0) + 0.05 * _span)
    ax_f.set_ylim(-4, len(loo_bio) + 4)
    _yt = np.unique(np.linspace(0, len(loo_bio) - 1, 4).round().astype(int))
    ax_f.set_yticks(_yt)
    ax_f.set_yticklabels([str(v + 1) for v in _yt])
    ax_f.set_xlabel("IVW odds ratio (95% CI)")
    ax_f.set_ylabel("SNP omitted (ranked)")
    ax_f.set_title("Leave-one-out (BioT \u2192 FinnGen R13 insomnia)", fontsize=6.6, pad=5)
    clean_ax(ax_f)

    for tag, (xf, yf) in [("a", (0.012, 0.985)), ("b", (0.556, 0.985)),
                          ("c", (0.012, 0.480)), ("d", (0.556, 0.480))]:
        fig.text(xf, yf, tag, fontsize=11.0, fontweight="bold", color=NAVY, va="top", ha="left")

    save_standalone_and_a4(fig, OUT_DIR, "fig_mr_validation_audit")
    plt.close(fig)
    print(f"Saved Extended Data Fig. 6 (FinnGen R13 only; LOO {len(loo_bio)} SNPs).")


if __name__ == "__main__":
    main()
