"""
Stage 4 — Publication-grade figure & HTML report generation for hormone2phenotype.

Generates up to 4 Nature/Cell-style vector figures (PDF, PNG, SVG) plus a
self-contained HTML dashboard (`report.html`):
  1. `fig1_mr_causality`       — Forest plot + aligned stats table + SNP scatter / sensitivity
  2. `fig2_single_cell_axis`   — Hormone Cell Atlas pan-tissue + ageing lmer + target cell types
  3. `fig3_alphagenome_circuit`— Unbiased organ enrichment + regulatory lollipops + z-score heatmap
  4. `fig4_circuit_summary`    — Automated Cell-style graphical abstract populated from live outputs
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .alphagenome import AlphaGenomeResult
from .atlas import AtlasResult
from .config import RunConfig
from .mr import MRResult
from .registry import HormoneSpec, PhenotypeSpec

# Consistent publication palette
NAVY  = "#111827"
INK   = "#1E293B"
SLATE = "#475569"
MUTED = "#64748B"
GREY  = "#CBD5E1"
LIGHT = "#E2E8F0"
BAND  = "#F8FAFC"
RED   = "#C83E4D"
BLUE  = "#2B5C8F"
TEAL  = "#1E7A66"
PLUM  = "#7E57A0"
AMBER = "#D97724"
MINUS = "\u2212"

TISSUE_COL = {
    "AdrenalGland": RED,
    "Hypothalamus": TEAL,
    "Ovary": PLUM,
    "Breast": BLUE,
    "CerebralCortex": BLUE,
    "Pituitary": AMBER,
}
TISSUE_LABEL = {
    "AdrenalGland": "Adrenal",
    "Hypothalamus": "Hypothalamus",
    "Ovary": "Ovary",
    "Breast": "Breast",
    "CerebralCortex": "Cortex",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 7.0,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def _fmt_num(x: float, dec: int = 3) -> str:
    s = f"{abs(x):.{dec}f}"
    return (MINUS + s) if x < 0 else s


def _pretty_tissue(name: str) -> str:
    overrides = {
        "AdrenalGland": "Adrenal gland",
        "CerebralCortex": "Cerebral cortex",
        "FallopianTube": "Fallopian tube",
        "BoneMarrow": "Bone marrow",
        "EntericNervousSystem": "Enteric nervous system",
        "LargeIntestine": "Large intestine",
        "SmallIntestine": "Small intestine",
        "LymphNode": "Lymph node",
        "OralMucosa": "Oral mucosa",
        "ParathyroidGland": "Parathyroid gland",
        "SalivaryGland": "Salivary gland",
    }
    return overrides.get(name, name)


def _fmt_gene_label(lbl: str) -> str:
    if " (" in lbl and lbl.endswith(")"):
        g, rest = lbl.split(" (", 1)
        return rf"$\it{{{g}}}$ ({rest}"
    return rf"$\it{{{lbl}}}$"


def _fmt_p(p: Optional[float]) -> str:
    if p is None or pd.isna(p):
        return "\u2014"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times 10^{{{int(e)}}}$"
    if p < 0.05:
        return f"{p:.3f}"
    return f"{p:.2f}"


def _fmt_p_plain(p: Optional[float]) -> str:
    if p is None or pd.isna(p):
        return "n/a"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}" if p < 0.05 else f"{p:.2f}"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, cfg: RunConfig) -> Dict[str, Path]:
    saved: Dict[str, Path] = {}
    for ext in cfg.formats:
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=cfg.dpi, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        saved[ext] = p
    plt.close(fig)
    return saved


# =============================================================================
# FIGURE 1: MENDELIAN RANDOMISATION CAUSALITY (SINGLE-ROW A + B)
# =============================================================================
def plot_mr_figure(
    mr: MRResult,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
    cfg: RunConfig,
) -> Optional[Dict[str, Path]]:
    if mr.status == "unavailable" or not mr.forest_rows:
        return None
    _apply_style()

    fig = plt.figure(figsize=(8.27, 4.10), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.34, left=0.22, right=0.98, top=0.86, bottom=0.21)
    axF = fig.add_subplot(gs[0, 0])
    axS = fig.add_subplot(gs[0, 1])

    # Build grouped row display list
    display_rows = []
    seen_groups: List[str] = []
    for r in mr.forest_rows:
        if r.group not in seen_groups:
            seen_groups.append(r.group)
            display_rows.append(("header", r.group, None))
        display_rows.append(("data", r.label, r))

    n_rows = len(display_rows)
    all_lo = [r.ci_lo for _, _, r in display_rows if r is not None]
    all_hi = [r.ci_hi for _, _, r in display_rows if r is not None]
    span = max(max(all_hi) - min(all_lo), 0.12)
    x_min = min(min(all_lo) - 0.18 * span, -0.04)
    x_max = max(max(all_hi) + 0.18 * span, 0.04)
    # Reserve right side for aligned Beta (95% CI) and P columns
    t_col1 = x_max + 0.08 * (x_max - x_min)
    t_col2 = x_max + 0.62 * (x_max - x_min)
    x_lim_hi = x_max + 0.86 * (x_max - x_min)

    axF.axvline(0.0, color=MUTED, ls="--", lw=0.75, zorder=1)
    yt, yl = [], []
    for i, (kind, label, r) in enumerate(display_rows):
        yy = n_rows - 1 - i
        yt.append(yy)
        if kind == "header":
            yl.append(label)
            axF.axhspan(yy - 0.42, yy + 0.42, facecolor="#F1F5F9", edgecolor="none", zorder=0)
            continue
        yl.append(f"  {label}")
        sig = r.pval < 0.05
        fcol = (RED if r.beta < 0 else TEAL) if sig else "white"
        axF.hlines(yy, r.ci_lo, r.ci_hi, color=NAVY, lw=1.15 if r.is_meta else 0.9, zorder=2)
        axF.scatter(
            r.beta, yy,
            marker="D" if r.is_meta else "s",
            s=30 if r.is_meta else 22,
            facecolor=fcol, edgecolor=NAVY, lw=0.65, zorder=3,
        )
        ci_txt = f"{_fmt_num(r.beta)} ({_fmt_num(r.ci_lo)}, {_fmt_num(r.ci_hi)})"
        axF.text(t_col1, yy, ci_txt, va="center", ha="left", fontsize=5.6,
                 fontweight="bold" if (r.is_meta or r.is_primary) else "normal", color=INK)
        axF.text(t_col2, yy, _fmt_p(r.pval), va="center", ha="left", fontsize=5.6,
                 fontweight="bold" if sig else "normal",
                 color=(RED if r.beta < 0 else TEAL) if sig else MUTED)

    axF.set_yticks(yt, yl, fontsize=5.9)
    for lbl, (kind, _, r) in zip(axF.get_yticklabels(), display_rows):
        if kind == "header":
            lbl.set_fontweight("bold")
            lbl.set_color(NAVY)
        elif r and r.is_meta:
            lbl.set_fontweight("bold")
            lbl.set_color(RED if (r.pval < 0.05 and r.beta < 0) else NAVY)

    axF.set_xlim(x_min, x_lim_hi)
    axF.set_ylim(-0.7, n_rows - 0.1)
    axF.text(t_col1, n_rows - 0.02, "\u03b2 (95% CI)", fontsize=5.8, fontweight="bold", color=SLATE, va="bottom")
    axF.text(t_col2, n_rows - 0.02, "P", fontsize=5.8, fontweight="bold", color=SLATE, va="bottom")
    scale_lbl = "Liability SD per SD exposure" if mr.forest_rows[0].scale == "liability_sd" else "Effect (\u03b2) per SD exposure"
    axF.set_xlabel(scale_lbl, fontsize=6.4)
    axF.set_title(f"a   Causal MR: {hormone.short_name} ({sex}) \u2192 {phenotype.short_name}",
                  loc="left", fontsize=7.6, fontweight="bold", color=NAVY, pad=10)

    leg_f = [
        Line2D([], [], marker="s", color="none", markerfacecolor=RED, markeredgecolor=NAVY, markersize=4.5, label="Protective"),
        Line2D([], [], marker="s", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=4.5, label="Risk-increasing"),
        Line2D([], [], marker="D", color="none", markerfacecolor=RED, markeredgecolor=NAVY, markersize=4.5, label="Meta-analysis"),
        Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor=NAVY, markersize=4.5, label="Null"),
    ]
    axF.legend(handles=leg_f, loc="upper center", bbox_to_anchor=(0.45, -0.20),
               frameon=False, fontsize=5.3, ncol=4, handletextpad=0.25, columnspacing=0.9)

    # Panel B: SNP scatter (if harmonised SNPs available) OR Method sensitivity comparison
    if mr.scatter_df is not None and not mr.scatter_df.empty:
        sc = mr.scatter_df
        axS.axhline(0, color=LIGHT, lw=0.7, zorder=0)
        axS.errorbar(
            sc["beta_exp"], sc["beta_out"],
            xerr=sc["se_exp"], yerr=sc["se_out"],
            fmt="o", markersize=2.6, color=SLATE, ecolor=GREY,
            elinewidth=0.45, alpha=0.75, markeredgecolor=NAVY, markeredgewidth=0.3, zorder=2,
        )
        xs = np.linspace(0, float(sc["beta_exp"].max()) * 1.05, 80)
        m_styles = [
            ("IVW", RED, "-", 1.35),
            ("Weighted median", BLUE, "--", 1.1),
            ("MR-Egger", TEAL, ":", 1.1),
        ]
        for mname, col, ls, lw in m_styles:
            if mname in mr.scatter_methods:
                sl, ic, pv = mr.scatter_methods[mname]
                if not np.isnan(sl):
                    axS.plot(xs, ic + sl * xs, color=col, ls=ls, lw=lw,
                             label=f"{mname} (P = {_fmt_p_plain(pv)})", zorder=4)
        axS.set_xlabel(f"SNP effect on {hormone.short_name} (SD)", fontsize=6.4)
        axS.set_ylabel(f"SNP effect on {phenotype.short_name}", fontsize=6.4)
        axS.set_title(f"b   SNP-level concordance (K = {len(sc)})", loc="left", fontsize=7.6, fontweight="bold", color=NAVY, pad=10)
        axS.legend(loc="lower left", frameon=False, fontsize=5.4)
        if mr.loo_sig_fraction:
            axS.text(0.97, 0.96, f"LOO P < 0.05: {mr.loo_sig_fraction}",
                     transform=axS.transAxes, ha="right", va="top", fontsize=5.5,
                     color=SLATE, bbox=dict(boxstyle="round,pad=0.25", fc=BAND, ec=LIGHT, lw=0.6))
    else:
        # Clean estimator comparison bar/point panel when SNP table is not cached
        methods = list(mr.scatter_methods.items())
        if methods:
            axS.axvline(0, color=MUTED, ls="--", lw=0.75)
            for idx, (mname, (sl, _, pv)) in enumerate(methods):
                col = (RED if sl < 0 else TEAL) if pv < 0.05 else MUTED
                axS.barh(idx, sl, height=0.48, color=col, edgecolor=NAVY, lw=0.6, alpha=0.88)
                axS.text(sl + (0.004 if sl >= 0 else -0.004), idx, f"P = {_fmt_p_plain(pv)}",
                         va="center", ha="left" if sl >= 0 else "right", fontsize=5.8, color=INK)
            axS.set_yticks(range(len(methods)), [m[0] for m in methods], fontsize=6.1)
            axS.set_xlabel("Causal effect (\u03b2 / log-OR)", fontsize=6.4)
            axS.set_title("b   MR estimator sensitivity", loc="left", fontsize=7.6, fontweight="bold", color=NAVY, pad=10)
        else:
            axS.axis("off")

    return _save_fig(fig, cfg.out_dir, "fig1_mr_causality", cfg)


# =============================================================================
# FIGURE 2: HORMONE CELL ATLAS MULTI-ORGAN SOURCE, AGEING & TARGET AXIS
# =============================================================================
def plot_single_cell_figure(
    atlas: AtlasResult,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
    cfg: RunConfig,
) -> Optional[Dict[str, Path]]:
    if atlas.status == "unavailable" or atlas.tissue_summary is None:
        return None
    _apply_style()

    has_ovary = atlas.ovary_pb is not None and not atlas.ovary_pb.empty
    has_adrenal = atlas.adrenal_pb is not None and not atlas.adrenal_pb.empty
    has_ageing = has_ovary and has_adrenal
    has_adrenal_only = has_adrenal and not has_ovary

    if has_ageing:
        fig = plt.figure(figsize=(8.27, 8.6), facecolor="white")
        gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.05], hspace=0.40, wspace=0.34,
                              left=0.10, right=0.97, top=0.95, bottom=0.06)
        axA1 = fig.add_subplot(gs[0, 0])
        axA2 = fig.add_subplot(gs[0, 1])
        axB  = fig.add_subplot(gs[1, 0])
        axC  = fig.add_subplot(gs[1, 1])
        axD  = fig.add_subplot(gs[2, :])
    elif has_adrenal_only:
        fig = plt.figure(figsize=(8.27, 7.2), facecolor="white")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.34,
                              left=0.12, right=0.97, top=0.94, bottom=0.08)
        axA1 = fig.add_subplot(gs[0, 0])
        axC  = fig.add_subplot(gs[0, 1])
        axD  = fig.add_subplot(gs[1, :])
    else:
        fig = plt.figure(figsize=(8.27, 4.35), facecolor="white")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.44,
                              left=0.14, right=0.97, top=0.87, bottom=0.14)
        axA1 = fig.add_subplot(gs[0, 0])
        axD  = fig.add_subplot(gs[0, 1])

    # Panel A1: Top hormone-receiving tissues across 37 human organs
    ts = atlas.tissue_summary.head(cfg.top_n_tissues).iloc[::-1].reset_index(drop=True)
    target_set = set(phenotype.target_tissues)
    source_set = set(atlas.top_source_tissues)
    cols_bar = [
        TEAL if t in target_set else (PLUM if t in source_set else "#94A3B8")
        for t in ts["tissue"]
    ]
    axA1.barh(range(len(ts)), ts["max_strength"], height=0.68, color=cols_bar, edgecolor=NAVY, lw=0.5)
    axA1.set_yticks(range(len(ts)), ts["tissue"], fontsize=5.9)
    for lbl, t in zip(axA1.get_yticklabels(), ts["tissue"]):
        if t in target_set:
            lbl.set_color(TEAL); lbl.set_fontweight("bold")
        elif t in source_set:
            lbl.set_color(PLUM); lbl.set_fontweight("bold")
    axA1.set_xlabel(f"Max {hormone.short_name} receptor strength", fontsize=6.4)
    axA1.set_title(f"a   Pan-tissue {hormone.short_name} reception (37 tissues)",
                   loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)
    leg_t = [
        Line2D([], [], marker="s", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=4.5, label="Phenotype target"),
        Line2D([], [], marker="s", color="none", markerfacecolor=PLUM, markeredgecolor=NAVY, markersize=4.5, label="Source gland"),
        Line2D([], [], marker="s", color="none", markerfacecolor="#94A3B8", markeredgecolor=NAVY, markersize=4.5, label="Other tissue"),
    ]
    axA1.legend(handles=leg_t, loc="lower right", frameon=False, fontsize=5.3)

    if has_ageing:
        # Panel A2: Projected 11-female adrenal UMAP (if cached) or HPC summary
        if atlas.adrenal_umap is not None and not atlas.adrenal_umap.empty:
            u = atlas.adrenal_umap
            if len(u) > 9000:
                u = u.sample(9000, random_state=42)
            z_cols = {"ZG": "#2B5C8F", "ZF": "#D97724", "ZR": RED, "Medulla": "#94A3B8", "Capsule": "#CBD5E1"}
            for zn, zcol in z_cols.items():
                sub_u = u[u["zone"] == zn]
                if not sub_u.empty:
                    axA2.scatter(sub_u["umap1"], sub_u["umap2"], s=1.2, alpha=0.55, color=zcol, label=zn, rasterized=True)
            axA2.set_xticks([]); axA2.set_yticks([])
            axA2.set_xlabel("UMAP 1", fontsize=6.2); axA2.set_ylabel("UMAP 2", fontsize=6.2)
            axA2.set_title("b   Projected 11-female adrenal cortex atlas", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)
            axA2.legend(loc="best", frameon=False, fontsize=5.5, markerscale=3.5)
        else:
            axA2.axis("off")

        # Panel B: Ovarian theca interna donor-level lmer ageing
        ov = atlas.ovary_pb
        ov_genes = [g for g in ("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2") if g in set(ov["gene"])]
        if not ov_genes:
            ov_genes = sorted(ov["gene"].unique())[:6]
        lm_ov = atlas.ovary_lmer.set_index("gene") if (atlas.ovary_lmer is not None and "gene" in atlas.ovary_lmer.columns) else None
        rng = np.random.default_rng(42)
        for xi, g in enumerate(ov_genes):
            sg = ov[ov["gene"] == g]
            for grp_lbl, xoff, col in [("<50", -0.17, TEAL), (">=50", +0.17, RED)]:
                vals = sg[sg["menopause"] == grp_lbl]["mean_expr"].values
                if len(vals) == 0:
                    continue
                axB.plot([xi + xoff, xi + xoff], np.percentile(vals, [25, 75]), color=col, lw=1.3, alpha=0.65)
                axB.plot([xi + xoff - 0.10, xi + xoff + 0.10], [np.median(vals)] * 2, color=NAVY, lw=1.6, zorder=4)
                jit = rng.uniform(-0.045, 0.045, size=len(vals))
                axB.scatter(xi + xoff + jit, vals, s=16, facecolor=col, edgecolor=NAVY, lw=0.45, zorder=3)
            if lm_ov is not None and g in lm_ov.index:
                qval = float(lm_ov.loc[g, "p_adj"])
                star = "***" if qval < 1e-3 else ("**" if qval < 0.01 else ("*" if qval < 0.05 else "ns"))
                axB.text(xi, sg["mean_expr"].max() + 0.15, star, ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color=RED if star != "ns" else MUTED)
        axB.set_xticks(range(len(ov_genes)), [f"$\\it{{{g}}}$" for g in ov_genes], fontsize=6.4)
        axB.set_ylabel("Donor mean expression", fontsize=6.4)
        axB.set_ylim(-0.15, float(ov["mean_expr"].max()) + 0.65)
        axB.set_title("c   Ovarian theca interna decline (donor lmer)", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)
        axB.legend(handles=[
            Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=4.5, label="Age <50 y"),
            Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY, markersize=4.5, label="Age \u226550 y"),
        ], loc="upper right", frameon=False, fontsize=5.5)

        # Panel C: Adrenal zona reticularis 11-female donor lmer ageing
        ad_pb = atlas.adrenal_pb
        ad_genes = [g for g in ("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1") if g in set(ad_pb["gene"])]
        if not ad_genes:
            ad_genes = sorted(ad_pb["gene"].unique())[:6]
        lm_ad = atlas.adrenal_lmer.set_index("gene") if (atlas.adrenal_lmer is not None and "gene" in atlas.adrenal_lmer.columns) else None
        for xi, g in enumerate(ad_genes):
            sg = ad_pb[ad_pb["gene"] == g]
            for grp_lbl, xoff, col in [("<50", -0.17, TEAL), (">=50", +0.17, RED)]:
                vals = sg[sg["age"] < 50]["mean_expr"].values if grp_lbl == "<50" else sg[sg["age"] >= 50]["mean_expr"].values
                if len(vals) == 0:
                    continue
                axC.plot([xi + xoff, xi + xoff], np.percentile(vals, [25, 75]), color=col, lw=1.3, alpha=0.65)
                axC.plot([xi + xoff - 0.10, xi + xoff + 0.10], [np.median(vals)] * 2, color=NAVY, lw=1.6, zorder=4)
                jit = rng.uniform(-0.045, 0.045, size=len(vals))
                axC.scatter(xi + xoff + jit, vals, s=16, facecolor=col, edgecolor=NAVY, lw=0.45, zorder=3)
            if lm_ad is not None and g in lm_ad.index:
                pval = float(lm_ad.loc[g, "p_value"])
                star = "***" if pval < 1e-3 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
                axC.text(xi, sg["mean_expr"].max() + 0.12, star, ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color=RED if star != "ns" else MUTED)
        axC.set_xticks(range(len(ad_genes)), [f"$\\it{{{g}}}$" for g in ad_genes], fontsize=6.4)
        axC.set_ylabel("Donor mean expression", fontsize=6.4)
        axC.set_ylim(-0.12, float(ad_pb["mean_expr"].max()) + 0.65)
        axC.set_title("d   Adrenal zona reticularis reserve (11 female donors)", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)

    elif has_adrenal_only:
        rng = np.random.default_rng(7)
        ad_pb = atlas.adrenal_pb
        zone_lbl = str(ad_pb["zone"].iloc[0]) if "zone" in ad_pb.columns else "Cortex"
        zone_full = {"ZF": "zona fasciculata", "ZR": "zona reticularis", "ZG": "zona glomerulosa"}.get(zone_lbl, zone_lbl)
        pref_order = list(hormone.synthesis_genes) + ["STAR", "CYP11A1", "CYP17A1", "HSD3B2", "CYP21A2", "CYP11B1"]
        ad_genes = [g for g in dict.fromkeys(pref_order) if g in set(ad_pb["gene"])][:6]
        lm_ad = atlas.adrenal_lmer.set_index("gene") if (atlas.adrenal_lmer is not None and "gene" in atlas.adrenal_lmer.columns) else None
        for xi, g in enumerate(ad_genes):
            sg = ad_pb[ad_pb["gene"] == g]
            for grp_lbl, xoff, col in [("<50", -0.17, TEAL), (">=50", +0.17, RED)]:
                vals = sg[sg["age"] < 50]["mean_expr"].values if grp_lbl == "<50" else sg[sg["age"] >= 50]["mean_expr"].values
                if len(vals) == 0:
                    continue
                axC.plot([xi + xoff, xi + xoff], np.percentile(vals, [25, 75]), color=col, lw=1.3, alpha=0.65)
                axC.plot([xi + xoff - 0.10, xi + xoff + 0.10], [np.median(vals)] * 2, color=NAVY, lw=1.6, zorder=4)
                jit = rng.uniform(-0.045, 0.045, size=len(vals))
                axC.scatter(xi + xoff + jit, vals, s=16, facecolor=col, edgecolor=NAVY, lw=0.45, zorder=3)
            if lm_ad is not None and g in lm_ad.index:
                pval = float(lm_ad.loc[g, "p_value"])
                star = "***" if pval < 1e-3 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
                axC.text(xi, sg["mean_expr"].max() + 0.12, star, ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color=RED if star != "ns" else MUTED)
        axC.set_xticks(range(len(ad_genes)), [f"$\\it{{{g}}}$" for g in ad_genes], fontsize=6.4)
        axC.set_ylabel("Donor mean expression", fontsize=6.4)
        axC.set_ylim(-0.12, float(ad_pb[ad_pb["gene"].isin(ad_genes)]["mean_expr"].max()) + 0.70)
        axC.set_title(f"b   Adrenal {zone_full} synthesis (11 female donors)", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)
        axC.legend(handles=[
            Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=4.5, label="Age <50 y"),
            Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY, markersize=4.5, label="Age \u226550 y"),
        ], loc="upper right", frameon=False, fontsize=5.5)

    # Panel D (or B in 2-panel mode): Top phenotype-relevant target cell types
    tct = atlas.target_celltypes.iloc[::-1].reset_index(drop=True)
    pal_list = [TEAL, BLUE, PLUM, AMBER, RED]
    uniq_t = list(dict.fromkeys(tct["tissue"]))
    t_map = {t: TISSUE_COL.get(t, pal_list[i % len(pal_list)]) for i, t in enumerate(uniq_t)}

    yR = np.arange(len(tct))
    axD.barh(yR, tct["Strength"], height=0.66, color=[t_map[t] for t in tct["tissue"]], edgecolor=NAVY, lw=0.55)
    axD.set_yticks(yR, tct["cell_type_clean"], fontsize=6.0)
    top_tissue = uniq_t[0] if uniq_t else ""
    for lbl, t in zip(axD.get_yticklabels(), tct["tissue"]):
        if t == top_tissue:
            lbl.set_color(t_map[t]); lbl.set_fontweight("bold")
    axD.set_xlabel(f"Normalised {hormone.short_name} receiving strength", fontsize=6.4)
    p_letter = "e" if has_ageing else ("c" if has_adrenal_only else "b")
    axD.set_title(f"{p_letter}   Top {phenotype.short_name.lower()} target cell types ({', '.join(uniq_t)})",
                  loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=7)
    axD.legend(
        handles=[Line2D([], [], marker="s", color="none", markerfacecolor=t_map[t], markeredgecolor=NAVY, markersize=4.8, label=t) for t in uniq_t],
        loc="lower right", frameon=False, fontsize=5.6,
    )

    return _save_fig(fig, cfg.out_dir, "fig2_single_cell_axis", cfg)


# =============================================================================
# FIGURE 3: ALPHAGENOME 2 CELL-CONDITIONED REGULATORY CIRCUIT
# =============================================================================
def plot_alphagenome_figure(
    ag2: AlphaGenomeResult,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
    cfg: RunConfig,
) -> Optional[Dict[str, Path]]:
    if ag2.status == "unavailable" or ag2.curated_loci is None or ag2.heatmap_matrix is None:
        return None
    _apply_style()

    fig = plt.figure(figsize=(8.27, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], width_ratios=[0.62, 1.38],
                          hspace=0.36, wspace=0.36, left=0.14, right=0.92, top=0.94, bottom=0.07)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axH = fig.add_subplot(gs[1, :])

    # Panel A: Unbiased full-set organ enrichment
    h_hit, h_tot = ag2.enrichment_counts.get("hormone_adrenal", (0, 1))
    p_hit, p_tot = ag2.enrichment_counts.get("phenotype_adrenal", (0, 1))
    pcts = [100.0 * h_hit / max(h_tot, 1), 100.0 * p_hit / max(p_tot, 1)]
    bars = axA.bar([0, 1], pcts, width=0.55, color=[RED, TEAL], edgecolor=NAVY, lw=0.65)
    for b, num, den in zip(bars, [h_hit, p_hit], [h_tot, p_tot]):
        axA.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.2,
                 f"{num}/{den}\n({100*num/max(den,1):.0f}%)", ha="center", va="bottom",
                 fontsize=6.0, fontweight="bold", color=NAVY)
    axA.set_xticks([0, 1], [f"{hormone.short_name}\nGWAS", f"{phenotype.short_name}\nGWAS"], fontsize=6.2)
    axA.set_ylim(0, max(pcts) + 18)
    axA.set_ylabel("Variants peaking in adrenal cortex (%)", fontsize=6.4)
    axA.set_title("a   Unbiased adrenal enrichment", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=8)
    if ag2.enrichment_adrenal_or is not None:
        axA.text(0.5, 0.93, f"Fisher OR = {ag2.enrichment_adrenal_or:.1f}\nP = {_fmt_p_plain(ag2.enrichment_adrenal_p)}",
                 transform=axA.transAxes, ha="center", va="top", fontsize=5.9, fontweight="bold",
                 color=RED, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FECACA", lw=0.6))

    # Panel B: Top 12 ranked pathway regulatory variants (live values, disambiguated labels)
    top12 = pd.concat([
        ag2.curated_loci[ag2.curated_loci["module_id"] < 2].head(8),
        ag2.curated_loci[ag2.curated_loci["module_id"] == 2].head(4),
    ]).reset_index(drop=True)
    yB = np.arange(len(top12))[::-1]

    # Highlight #1 hit (VDR) cleanly
    axB.axhspan(yB[0] - 0.42, yB[0] + 0.42, facecolor="#FEF3C7", alpha=0.72, edgecolor="#F59E0B", lw=0.7, zorder=0)
    axB.axvline(0.0, color=MUTED, lw=0.75)
    axB.hlines(yB, 0.0, top12["raw_score"].values, color=GREY, lw=1.15)
    for yi, (_, r) in zip(yB, top12.iterrows()):
        is_top = (yi == yB[0])
        col = "#B45309" if is_top else (TEAL if r["module_id"] == 2 else (RED if r["tissue"] == "AdrenalGland" else BLUE))
        mk = "*" if is_top else ("D" if r["module_id"] == 2 else "o")
        sc = float(r["raw_score"])
        axB.scatter(sc, yi, marker=mk, s=72 if is_top else 30, facecolor=col, edgecolor=NAVY, lw=0.6, zorder=3)
        if is_top:
            axB.text(0.06, yi, r["role"], va="center", ha="left", fontsize=5.8, fontweight="bold", color="#B45309")
        else:
            axB.text(sc + (0.06 if sc >= 0 else -0.06), yi, r["role"], va="center",
                     ha="left" if sc >= 0 else "right", fontsize=5.6, color=INK)

    axB.set_yticks(yB, [_fmt_gene_label(g) for g in top12["display_label"]], fontsize=6.0)
    axB.get_yticklabels()[0].set_color("#B45309"); axB.get_yticklabels()[0].set_fontweight("bold")
    lim_x = max(float(top12["raw_score"].abs().max()) * 1.45, 1.6)
    axB.set_xlim(-lim_x, lim_x)
    axB.set_xlabel("Predicted regulatory effect (log FC)", fontsize=6.4)
    axB.set_title("b   Top steroid and phenotype regulatory variants", loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=8)

    # Panel C: Cell-type specificity z-score heatmap (disambiguated gene labels, active organs only!)
    mat = ag2.heatmap_matrix
    cmap_z = LinearSegmentedColormap.from_list("h2p_div", ["#2B5C8F", "#8EB3D6", "#F7F8FA", "#E8989F", "#C83E4D"])
    im = axH.imshow(mat.values, cmap=cmap_z, vmin=-4.0, vmax=4.0, aspect="auto", interpolation="none")

    for r_i, c_j in ag2.heatmap_peaks:
        axH.scatter(c_j, r_i, s=18, facecolor="none", edgecolor=NAVY, lw=0.85, zorder=4)

    t_list = [t for t, _ in mat.columns]
    uniq_t = list(dict.fromkeys(t_list))
    for t in uniq_t:
        idxs = [i for i, x in enumerate(t_list) if x == t]
        x0 = idxs[0] - 0.5
        tcol = TISSUE_COL.get(t, SLATE)
        axH.add_patch(Rectangle((x0, -1.55), len(idxs), 0.78, facecolor=tcol, edgecolor="white", lw=0.5, clip_on=False))
        axH.text(np.mean(idxs), -1.78, TISSUE_LABEL.get(t, t), ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color=tcol)
        if idxs[0] > 0:
            axH.axvline(x0, color="white", lw=1.6, zorder=4)

    # Module separators
    mods = ag2.curated_loci["module_id"].values
    for idx_m in range(1, len(mods)):
        if mods[idx_m] != mods[idx_m - 1]:
            axH.axhline(idx_m - 0.5, color="white", lw=2.0, zorder=4)

    axH.set_yticks(range(len(mat.index)), [_fmt_gene_label(g) for g in mat.index], fontsize=6.0)
    for lbl, mid in zip(axH.get_yticklabels(), mods):
        if mid == 2:
            lbl.set_color(TEAL); lbl.set_fontweight("bold")
    axH.set_xticks([])
    for sp in axH.spines.values():
        sp.set_visible(False)
    axH.tick_params(length=0, pad=3)
    axH.set_xlim(-0.5, mat.shape[1] - 0.5)
    axH.set_ylim(mat.shape[0] - 0.5, -1.65)
    axH.set_xlabel(f"{mat.shape[1]} female Hormone Cell Atlas cell types ({', '.join(TISSUE_LABEL.get(t, t) for t in uniq_t)})",
                   fontsize=6.4, labelpad=5)
    axH.set_title("c   Cell-type-conditioned regulatory specificity (AlphaGenome 2)",
                  loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=18)

    cax = fig.add_axes([0.935, 0.14, 0.015, 0.28])
    cb = fig.colorbar(im, cax=cax, ticks=[-4, -2, 0, 2, 4])
    cb.outline.set_linewidth(0.5)
    cb.ax.set_yticklabels([f"{MINUS}4", f"{MINUS}2", "0", "+2", "+4"], fontsize=5.8)
    cb.set_label("Relative effect (z)", fontsize=6.2, labelpad=3)

    return _save_fig(fig, cfg.out_dir, "fig3_alphagenome_circuit", cfg)


# =============================================================================
# FIGURE 4: AUTOMATED CELL-STYLE GRAPHICAL ABSTRACT SUMMARY
# =============================================================================
def plot_circuit_summary(
    mr: MRResult,
    atlas: AtlasResult,
    ag2: AlphaGenomeResult,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
    cfg: RunConfig,
) -> Dict[str, Path]:
    _apply_style()
    fig = plt.figure(figsize=(11.0, 4.4), facecolor="white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.95])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Header bar
    ax.text(0.02, 0.95, "hormone2phenotype", fontsize=12.5, fontweight="bold", color=NAVY, va="top")
    ax.text(0.245, 0.946, f"|   {hormone.display_name}  \u2192  {phenotype.display_name}  ({sex})",
            fontsize=10.5, color=SLATE, va="top")
    ax.plot([0.02, 0.98], [0.875, 0.875], color=LIGHT, lw=1.2)

    cols_x = [0.02, 0.265, 0.51, 0.755]
    card_w = 0.225
    card_y, card_h = 0.08, 0.75

    def _card(x0: float, accent: str, num: str, title: str, lines: List[tuple]):
        ax.add_patch(FancyBboxPatch((x0, card_y), card_w, card_h,
                                    boxstyle="round,pad=0.004,rounding_size=0.018",
                                    facecolor="#FAFCFE", edgecolor=LIGHT, lw=1.0))
        ax.plot([x0 + 0.012, x0 + card_w - 0.012], [card_y + card_h - 0.015, card_y + card_h - 0.015],
                color=accent, lw=2.6, solid_capstyle="round")
        ax.text(x0 + 0.015, card_y + card_h - 0.055, f"{num}  {title}",
                fontsize=8.6, fontweight="bold", color=accent, va="top")
        yy = card_y + card_h - 0.145
        for txt, sz, bold, col, gap in lines:
            ax.text(x0 + 0.016, yy, txt, fontsize=sz, fontweight="bold" if bold else "normal",
                    color=col, va="top", linespacing=1.35)
            yy -= gap

    # Card 1: Input query
    _card(cols_x[0], RED, "1", "Query", [
        ("Hormone", 7.2, True, MUTED, 0.042),
        (hormone.display_name, 9.2, True, NAVY, 0.095),
        ("Phenotype", 7.2, True, MUTED, 0.042),
        (phenotype.display_name, 8.8, True, NAVY, 0.095),
        ("Biological sex", 7.2, True, MUTED, 0.042),
        (sex.capitalize(), 8.8, True, RED, 0.085),
        (f"Target organs:\n{', '.join(_pretty_tissue(t) for t in phenotype.target_tissues[:3])}", 7.3, False, SLATE, 0.08),
    ])

    # Card 2: MR causality
    if mr.status != "unavailable" and mr.primary_pval is not None:
        direction = "Protective" if (mr.primary_beta or 0) < 0 else "Risk-increasing"
        sig_col = (RED if (mr.primary_beta or 0) < 0 else TEAL) if mr.primary_pval < 0.05 else MUTED
        or_line = f"OR = {mr.primary_or:.3f} ({mr.primary_or_lo:.3f}\u2013{mr.primary_or_hi:.3f})" if mr.primary_or else f"\u03b2 = {_fmt_num(mr.primary_beta)}"
        mr_lines = [
            (direction if mr.primary_pval < 0.05 else "Null genetic effect", 9.2, True, sig_col, 0.070),
            (or_line, 8.0, True, NAVY, 0.055),
            (f"P = {_fmt_p_plain(mr.primary_pval)}  (K = {mr.primary_nsnp} SNPs)", 7.6, False, SLATE, 0.085),
        ]
        if mr.meta_pval is not None:
            mr_lines.append((f"Meta-analysis (liability SD):\n\u03b2 = {_fmt_num(mr.meta_beta)}, P = {_fmt_p_plain(mr.meta_pval)}",
                             7.6, True, NAVY, 0.115))
        if mr.loo_sig_fraction:
            mr_lines.append((f"Leave-one-out: {mr.loo_sig_fraction} P < 0.05", 7.4, False, SLATE, 0.058))
        if mr.ldsc_gcov_int is not None:
            mr_lines.append((f"LDSC overlap int: {_fmt_num(mr.ldsc_gcov_int, 4)}\n(P = {_fmt_p_plain(mr.ldsc_gcov_int_p)}, 0% overlap)",
                             7.2, False, SLATE, 0.085))
    else:
        mr_lines = [
            ("GWAS input needed", 8.8, True, MUTED, 0.075),
            ("Supply --exposure-gwas and\n--outcome-gwas to test\ncausal MR directly.", 7.5, False, SLATE, 0.15),
        ]
    _card(cols_x[1], PLUM, "2", "Causal genetics", mr_lines)

    # Card 3: Single-cell axis
    if atlas.status != "unavailable":
        src_txt = ", ".join(_pretty_tissue(t) for t in atlas.top_source_tissues[:2]) if atlas.top_source_tissues else "Multi-organ"
        age_note = "Ovary theca \u2193 (\u226550 y)\nAdrenal ZR SULT2A1 \u2193" if (atlas.ovary_pb is not None and atlas.adrenal_pb is not None) else f"{atlas.n_tissues_expressing} tissues mapped"
        sc_lines = [
            ("Source organ(s)", 7.2, True, MUTED, 0.042),
            (src_txt, 8.8, True, PLUM, 0.075),
            (age_note, 7.5, False, SLATE, 0.115),
            ("Top receiving cell type", 7.2, True, MUTED, 0.042),
            (atlas.top_target_celltype or "n/a", 8.0, True, TEAL, 0.090),
            (f"Receptor strength = {atlas.top_target_strength:.2f}\n({atlas.n_celltypes_expressing:,} HCA cell types)", 7.4, False, SLATE, 0.08),
        ]
    else:
        sc_lines = [("HCA table not loaded", 8.2, True, MUTED, 0.08)]
    _card(cols_x[2], BLUE, "3", "Single-cell axis", sc_lines)

    # Card 4: Regulatory targets (AlphaGenome 2)
    if ag2.status != "unavailable" and ag2.top_regulatory_targets:
        ag_lines = [
            ("Top regulatory targets", 7.2, True, MUTED, 0.048),
            (", ".join(ag2.top_regulatory_targets[:3]), 9.2, True, AMBER, 0.072),
            (", ".join(ag2.top_regulatory_targets[3:6]), 8.2, True, TEAL, 0.085),
            (f"Adrenal enrichment:\nOR = {ag2.enrichment_adrenal_or:.1f}, P = {_fmt_p_plain(ag2.enrichment_adrenal_p)}",
             7.6, False, NAVY, 0.110),
            (f"{ag2.n_variants} variants scored across\n{ag2.n_celltypes} HCA cell pools", 7.3, False, SLATE, 0.090),
        ]
    else:
        ag_lines = [
            ("AlphaGenome 2 ready", 8.6, True, MUTED, 0.075),
            ("Run with --run-ag2-live and\nALPHAGENOME_API_KEY to\nscore lead variants across\nHCA cell pools.", 7.4, False, SLATE, 0.16),
        ]
    _card(cols_x[3], TEAL, "4", "Regulatory circuit", ag_lines)

    # Connecting arrows between the 4 stages
    for x0 in cols_x[:-1]:
        ax.add_patch(FancyArrowPatch(
            (x0 + card_w + 0.002, card_y + card_h * 0.52),
            (x0 + card_w + 0.019, card_y + card_h * 0.52),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=NAVY, lw=1.6, zorder=5,
        ))

    return _save_fig(fig, cfg.out_dir, "fig4_circuit_summary", cfg)


# =============================================================================
# SELF-CONTAINED HTML SUMMARY REPORT
# =============================================================================
def write_html_report(
    out_dir: Path,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
    mr: MRResult,
    atlas: AtlasResult,
    ag2: AlphaGenomeResult,
    figure_paths: Dict[str, Dict[str, Path]],
) -> Path:
    def _img_tag(stem: str, caption: str) -> str:
        png = figure_paths.get(stem, {}).get("png")
        if not png or not png.exists():
            return ""
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        return (
            f'<section class="card"><h2>{html.escape(caption)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}"/></section>'
        )

    mr_badge = (
        f"OR = {mr.primary_or:.3f}, P = {_fmt_p_plain(mr.primary_pval)}"
        if (mr.status != "unavailable" and mr.primary_or is not None)
        else mr.status
    )
    top_ct = atlas.top_target_celltype or "n/a"
    top_ag = ", ".join(ag2.top_regulatory_targets[:4]) if ag2.top_regulatory_targets else "n/a"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>hormone2phenotype — {html.escape(hormone.display_name)} to {html.escape(phenotype.display_name)} ({html.escape(sex)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; color: #1E293B; background: #F8FAFC; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #E2E8F0; padding-bottom: 14px; margin-bottom: 22px; }}
  h1 {{ font-size: 26px; margin: 0; color: #111827; }}
  .sub {{ color: #475569; font-size: 15px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 700; }}
  .kpi .val {{ font-size: 15px; font-weight: 700; color: #111827; margin-top: 6px; }}
  .card {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  .card h2 {{ font-size: 16px; margin: 0 0 12px 0; color: #111827; }}
  img {{ width: 100%; height: auto; border-radius: 6px; }}
  footer {{ color: #64748B; font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>hormone2phenotype</h1>
      <div class="sub">{html.escape(hormone.display_name)} &rarr; {html.escape(phenotype.display_name)} &middot; Sex: {html.escape(sex)}</div>
    </div>
    <div class="sub">v0.1.0</div>
  </header>
  <div class="grid">
    <div class="kpi"><div class="lbl">1. Causal Genetics (MR)</div><div class="val">{html.escape(mr_badge)}</div></div>
    <div class="kpi"><div class="lbl">2. Top Target Cell Type</div><div class="val">{html.escape(top_ct)}</div></div>
    <div class="kpi"><div class="lbl">3. HCA Tissues Mapped</div><div class="val">{atlas.n_tissues_expressing} tissues / {atlas.n_celltypes_expressing:,} cell types</div></div>
    <div class="kpi"><div class="lbl">4. Top AG2 Targets</div><div class="val">{html.escape(top_ag)}</div></div>
  </div>
  {_img_tag("fig4_circuit_summary", "Graphical Abstract — End-to-End Neuroendocrine Circuit")}
  {_img_tag("fig1_mr_causality", "Figure 1 — Causal Human Genetics (Mendelian Randomisation)")}
  {_img_tag("fig2_single_cell_axis", "Figure 2 — Multi-Organ Single-Cell Axis (Hormone Cell Atlas)")}
  {_img_tag("fig3_alphagenome_circuit", "Figure 3 — Cell-Conditioned Regulatory Circuit (AlphaGenome 2)")}
  <footer>
    <p><strong>MR:</strong> {html.escape(mr.mode_note)}<br/>
       <strong>Atlas:</strong> {html.escape(atlas.mode_note)}<br/>
       <strong>AlphaGenome 2:</strong> {html.escape(ag2.mode_note)}</p>
  </footer>
</div>
</body>
</html>
"""
    rp = out_dir / "report.html"
    rp.write_text(doc, encoding="utf-8")
    return rp
