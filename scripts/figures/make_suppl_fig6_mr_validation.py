#!/usr/bin/env python3
"""
Supplementary Figure 6: MR sensitivity analyses (female exposures, 1000G EUR,
r² < 0.01, both-sides r² >= 0.8 proxies). Natively 8.0 x 6.6 in.
  Panel A: Bivariate LDSC cross-trait intercept (gcov_int) and genetic
           correlation (rg) for each exposure with FinnGen R13 and UKB female insomnia
  Panel B: Multivariable MR on FinnGen R13 insomnia (SHBG, BMI adjustment;
           SHBG estimates at fixed bioavailable or total T)
  Panel C: Reverse MR (insomnia -> exposure), FinnGen R13 and UKB female
  Panel D: Leave-one-out IVW for bioavailable T (F) -> FinnGen R13 insomnia

2026-12: univariable forest (exposures x cohorts), pleiotropy-robust methods and
the UKB SNP scatter moved to main Figure 5 (panels B-C). SHBG is an MVMR
covariate only; SHBG-locus and BMI-SNP exclusions and the r² < 0.3
LD-correlated IVW were dropped; one clumping threshold (r² < 0.01) throughout.
SNP counts, leave-one-out summaries and axis limits come from the result tables.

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
from matplotlib.ticker import MaxNLocator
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


CLUMP_R2 = 0.01
METH_MARKER = {"IVW": "o", "Weighted median": "^", "MR-Egger": "D", "MR-PRESSO": "s"}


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
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def main():
    r13_fwd  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_forward.tsv"), sep="\t")
    r13_loo  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_loo.tsv"), sep="\t")
    r13_rev  = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_reverse.tsv"), sep="\t")
    r13_mvmr = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_mvmr.tsv"), sep="\t")
    r13_ldsc = pd.read_csv(os.path.join(DATA_DIR, "mr_r13_ldsc.tsv"), sep="\t")

    ldsc  = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_ldsc.tsv"), sep="\t")
    rev   = pd.read_csv(os.path.join(DATA_DIR, "mr_validation_reverse.tsv"), sep="\t")

    fig = plt.figure(figsize=(8.0, 6.6), facecolor="white")
    outer = gridspec.GridSpec(2, 2, figure=fig, left=0.135, right=0.982,
                              top=0.930, bottom=0.075, wspace=0.42, hspace=0.36,
                              width_ratios=[1.10, 1.0])

    # ==========================================================================
    # PANEL A: Bivariate LDSC cross-trait intercept & genetic correlation
    # ==========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    b_rows = [
        ("Bioavailable T (F)", "BioT",   "R13",        "BioT \u00d7 FinnGen R13"),
        ("Total T (F)",        "TotalT", "R13",        "Total T \u00d7 FinnGen R13"),
        ("BMI (F)",            "BMI",    "R13",        "BMI \u00d7 FinnGen R13"),
        (None, None, None, None),
        ("BioT",               "BioT",   "UKB_Female", "BioT \u00d7 UKB female"),
        ("TotalT",             "TotalT", "UKB_Female", "Total T \u00d7 UKB female"),
        ("BMI",                "BMI",    "UKB_Female", "BMI \u00d7 UKB female"),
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
    fit_x(ax_b1, pad_left=0.25, pad_right=0.20)
    fit_x(ax_b2, pad_left=0.25, pad_right=0.20)
    ax_b1.set_xlabel("Cross-trait intercept")
    ax_b2.set_xlabel(r"$r_{\mathrm{g}}$")
    ax_b1.set_title("LDSC intercept", fontsize=6.6, pad=5)
    ax_b2.set_title("Genetic correlation", fontsize=6.6, pad=5)
    clean_ax(ax_b1); clean_ax(ax_b2)

    # ==========================================================================
    # PANEL B: Multivariable MR (FinnGen R13); PANEL C: Reverse MR (R13 + UKB female)
    # ==========================================================================
    ax_d1 = fig.add_subplot(outer[0, 1])
    ax_d2 = fig.add_subplot(outer[1, 0])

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
    fit_x(ax_d1, pad_right=0.9)
    place_p(ax_d1, p_d1, gap=0.02)
    ax_d1.set_xlabel("Log-odds per SD exposure")
    ax_d1.set_title("Multivariable MR (FinnGen R13 insomnia)", fontsize=6.6, pad=4)
    clean_ax(ax_d1)

    d2_specs = [
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "Bioavailable T (F)", "BioT",   "FinnGen R13 \u2192 BioT"),
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "Total T (F)",        "TotalT", "FinnGen R13 \u2192 Total T"),
        ("r13", "FinnGen R13 Insomnia (p<5e-8)", "BMI (F)",            "BMI",    "FinnGen R13 \u2192 BMI"),
        ("ukb", "UKB Insomnia (Female, p<5e-8)", "Bioavailable T (F)", "BioT",   "UKB female \u2192 BioT"),
        ("ukb", "UKB Insomnia (Female, p<5e-8)", "BMI (F)",            "BMI",    "UKB female \u2192 BMI"),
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
    ax_d2.set_xlabel("Effect on exposure (SD)")
    ax_d2.set_title("Reverse MR (insomnia \u2192 exposure)", fontsize=6.6, pad=4)
    clean_ax(ax_d2)

    # ==========================================================================
    # PANEL D: Leave-one-out IVW stability on FinnGen R13
    # ==========================================================================
    ax_f = fig.add_subplot(outer[1, 1])
    loo_bio = r13_loo[r13_loo["exposure"] == "Bioavailable T (F)"].sort_values("b").reset_index(drop=True)
    full_r13 = r13_fwd[(r13_fwd["exposure"] == "Bioavailable T (F)") & (r13_fwd["outcome"] == "FinnGen R13 Insomnia") &
                       (r13_fwd["subset"] == "All") & (r13_fwd["method"] == "IVW")].iloc[0]
    y_l = np.arange(len(loo_bio))
    or_l = np.exp(loo_bio["b"].values)
    lo_l = np.exp(loo_bio["b"].values - 1.96 * loo_bio["se"].values)
    hi_l = np.exp(loo_bio["b"].values + 1.96 * loo_bio["se"].values)

    ax_f.axvline(1.0, color="#2C3E50", lw=0.7, ls=":", zorder=1)
    ax_f.axvline(float(full_r13["OR"]), color=COL["BioT"], lw=1.0, ls="--", alpha=0.85, zorder=2)
    ax_f.hlines(y_l, lo_l, hi_l, color=COL["BioT"], alpha=0.28, lw=0.55, zorder=2)
    ax_f.scatter(or_l, y_l, s=3.5, color=COL["BioT"], alpha=0.85, lw=0, zorder=3)

    ax_f.text(0.03, 0.94,
              f"P < 0.05 in {int((loo_bio['p'] < 0.05).sum())}/{len(loo_bio)}\nOR {or_l.min():.3f}\u2013{or_l.max():.3f}\nP {loo_bio['p'].min():.3f}\u2013{loo_bio['p'].max():.3f}",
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

    for tag, (xf, yf) in [("A", (0.012, 0.985)), ("B", (0.540, 0.985)),
                          ("C", (0.012, 0.485)), ("D", (0.540, 0.485))]:
        fig.text(xf, yf, tag, fontsize=11.0, fontweight="bold", color=NAVY, va="top", ha="left")

    save_standalone_and_a4(fig, OUT_DIR, "fig_mr_validation_audit")
    plt.close(fig)


if __name__ == "__main__":
    main()
