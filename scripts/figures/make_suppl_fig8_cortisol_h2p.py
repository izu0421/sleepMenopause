#!/usr/bin/env python3
"""
Supplementary Figure 8 — hormone2phenotype Generalisability Benchmark:
Cortisol -> Mood & Depression (Female)

Showcases running the exact CLI command:
  hormone2phenotype run \\
    --hormone cortisol \\
    --phenotype mood_depression \\
    --sex female \\
    --exposure-gwas cortisol_gwas.tsv.gz \\
    --outcome-gwas depression_gwas.tsv.gz \\
    --out outputs/cortisol_depression_female

Using 100% real public human datasets:
  - CORNET 2021 morning plasma cortisol GWAMA (Crawford et al., N = 25,314)
  - FinnGen R13 clinical depression (F5_DEPRESSIO, 0% cohort overlap)
  - Neale Lab UK Biobank female self-reported depression (20002_1286, N = 194,153)
  - Human Hormone Cell Atlas (37 female tissues, 2,083 cortisol-receiving cell types)
  - 11-female 4-study adrenal zona fasciculata (ZF) donor-level lmer atlas

Outputs:
  - remade_figures/suppl_fig8_hormone2phenotype_cortisol.{pdf,png,svg}
  - remade_figures/a4_artboards/suppl_fig8_hormone2phenotype_cortisol_a4.pdf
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
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _a4_helper import save_standalone_and_a4

BASE      = os.environ.get("SLEEP_MENOPAUSE_DIR", os.environ.get("SLEEPMENOPAUSE_DIR", "."))
CACHE_DIR = os.path.join(BASE, "remade_figures/data_cache")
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
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY  = "#18181B"
INK   = "#18181B"
SLATE = "#4B5563"
MUTED = "#88898A"
GREY  = "#CFCFD0"
LIGHT = "#E5E7EB"
BAND  = "#F5F6F7"
RED   = "#DC262F"
BLUE  = "#16A9E8"
BLUE_D = "#0277BD"
TEAL  = "#16A9E8"
PLUM  = "#7C3AED"
AMBER = "#7C3AED"
MINUS = "\u2212"


def fmt_num(x, dec=3):
    s = f"{abs(x):.{dec}f}"
    return (MINUS + s) if x < 0 else s


def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times 10^{{{int(e)}}}$"
    return f"{p:.3f}" if p < 0.05 else f"{p:.2f}"


def pretty_tissue(name):
    return {
        "AdrenalGland": "Adrenal gland",
        "CerebralCortex": "Cerebral cortex",
        "BoneMarrow": "Bone marrow",
        "OralMucosa": "Oral mucosa",
        "FallopianTube": "Fallopian tube",
        "EntericNervousSystem": "Enteric nervous system",
        "LargeIntestine": "Large intestine",
        "SmallIntestine": "Small intestine",
    }.get(name, name)


def format_ct(tissue, raw):
    s = str(raw).replace(f"{tissue}____", "")
    if tissue == "Hypothalamus":
        return "Hyp: " + re.sub(r"^C\d+-\d+\s+", "", s)
    if tissue == "CerebralCortex":
        parts = s.split("_____")
        nm = (
            parts[0]
            .replace("neuron_inhibitory_", "Inh. ")
            .replace("neuron_excitatory_", "Exc. ")
            .replace("PEnk", "PENK")
            .replace("_", " ")
        )
        nm = re.sub(r"L(\d+)negative(\d+)", "L\\1\u2013\\2", nm)
        rg = (parts[1] if len(parts) > 1 else "").replace("Primary motor cortex", "M1")
        return f"Ctx: {nm} ({rg})" if rg else f"Ctx: {nm}"
    return f"{tissue}: " + s.split("_____")[0].replace("_", " ")


# ---- Load cached real results -----------------------------------------------
fg_mr  = pd.read_csv(os.path.join(CACHE_DIR, "cortisol_fg_r13_mr_summary.tsv"), sep="\t")
fg_snp = pd.read_csv(os.path.join(CACHE_DIR, "cortisol_fg_r13_snps.tsv"), sep="\t")
uk_mr  = pd.read_csv(os.path.join(CACHE_DIR, "cortisol_ukb_f_mr_summary.tsv"), sep="\t")
htc    = pd.read_csv(os.path.join(BASE, "HTC/HTC_female_final_thresh_included_initiald005thresh_excluded015.csv"))
adr_pb = pd.read_csv(os.path.join(CACHE_DIR, "adrenal_female_pseudobulk.csv"))
adr_lm = pd.read_csv(os.path.join(CACHE_DIR, "adrenal_female_lmer_results.tsv"), sep="\t")

cort_htc = htc[htc["Hormone"] == "cortisol"].copy()

# ---- Build single-page A4 portrait supplementary figure ---------------------
fig = plt.figure(figsize=(8.27, 10.65), facecolor="white")

# Top CLI Command Banner (exact verbatim hormone2phenotype command on left + dataset metadata on right)
axCmd = fig.add_axes([0.04, 0.858, 0.92, 0.122])
axCmd.set_xlim(0, 1); axCmd.set_ylim(0, 1); axCmd.axis("off")

axCmd.add_patch(FancyBboxPatch(
    (0.0, 0.03), 1.0, 0.95,
    boxstyle="round,pad=0.008,rounding_size=0.022",
    facecolor="#18181B", edgecolor="#3F3F46", lw=0.9,
))
axCmd.text(0.020, 0.895, "hormone2phenotype CLI   \u2014   External generalisability benchmark",
           fontsize=6.3, fontweight="bold", color="#A1A1AA", va="center")
axCmd.plot([0.016, 0.984], [0.805, 0.805], color="#27272A", lw=0.8)
axCmd.plot([0.555, 0.555], [0.09, 0.75], color="#27272A", lw=0.9)

cmd_lines = [
    ("$ ", "#16A9E8", "hormone2phenotype run \\", "#FAFAFA"),
    ("",   "#16A9E8", "  --hormone cortisol \\", "#7DD3FC"),
    ("",   "#16A9E8", "  --phenotype mood_depression \\", "#7DD3FC"),
    ("",   "#16A9E8", "  --sex female \\", "#7DD3FC"),
    ("",   "#16A9E8", "  --exposure-gwas cortisol_gwas.tsv.gz \\", "#DDD6FE"),
    ("",   "#16A9E8", "  --outcome-gwas depression_gwas.tsv.gz \\", "#DDD6FE"),
    ("",   "#16A9E8", "  --out outputs/cortisol_depression_female", "#E4E4E7"),
]
for li, (pref, pcol, txt, tcol) in enumerate(cmd_lines):
    yy = 0.715 - li * 0.102
    if pref:
        axCmd.text(0.022, yy, pref, fontsize=6.1, fontfamily="monospace", fontweight="bold", color=pcol, va="center")
        axCmd.text(0.038, yy, txt, fontsize=6.1, fontfamily="monospace", color=tcol, va="center")
    else:
        axCmd.text(0.022, yy, txt, fontsize=6.1, fontfamily="monospace", color=tcol, va="center")

meta_items = [
    ("Real public datasets evaluated", "#16A9E8", True),
    ("1. Cortisol GWAS: CORNET 2021 (N = 25,314)", "#E4E4E7", False),
    ("2. Depression: FinnGen R13 F5_DEPRESSIO", "#E4E4E7", False),
    ("   + UKB Female self-reported (N = 194,153)", "#A1A1AA", False),
    ("3. HCA Atlas: 37 female tissues (2,083 cell types)", "#E4E4E7", False),
    ("4. Adrenal ZF: 11 female donors (6/6 enzymes held)", "#E4E4E7", False),
]
for mi, (mtxt, mcol, mbold) in enumerate(meta_items):
    yy = 0.71 - mi * 0.112
    axCmd.text(0.578, yy, mtxt, fontsize=5.9, fontweight="bold" if mbold else "normal", color=mcol, va="center")

# 3-row panel grid below the CLI banner
gs = fig.add_gridspec(
    3, 2,
    height_ratios=[1.08, 0.95, 1.05],
    width_ratios=[1.35, 0.95],
    hspace=0.38, wspace=0.30,
    left=0.22, right=0.96, top=0.818, bottom=0.052,
)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 0])
axD = fig.add_subplot(gs[1, 1])
axE = fig.add_subplot(gs[2, :])

# Slightly widen Panel C left margin alignment so Panels C/D sit cleanly across A4
posC = axC.get_position()
posD = axD.get_position()
axC.set_position([0.145, posC.y0, 0.345, posC.height])
axD.set_position([0.575, posD.y0, 0.385, posD.height])
posE = axE.get_position()
axE.set_position([0.275, posE.y0, 0.685, posE.height])

# =============================================================================
# PANEL A: REAL MR FOREST PLOT (FINNGEN R13 F5_DEPRESSIO + UKB FEMALE 20002_1286)
# =============================================================================
# Convert UKB Female linear-probability beta (prevalence ~5.6%) to approximate log-OR
# via beta / (K*(1-K)) so FinnGen R13 and UKB Female sit on a comparable log-OR scale!
K_UKB_DEP = 0.056
uk_scale = 1.0 / (K_UKB_DEP * (1.0 - K_UKB_DEP))

def _short_m(m):
    if "Wald" in m:
        return "SERPINA6 Wald (P < 5e-8, K = 1)"
    if "IVW" in m:
        return f"IVW (P < 1e-5, K = {int(m.split('K = ')[1].rstrip(')'))})"
    if "Weighted" in m:
        return "Weighted median (P < 1e-5)"
    return "MR-Egger (P < 1e-5)"

forest_items = [("header", "FinnGen R13 F5_DEPRESSIO", None)]
for _, r in fg_mr.iterrows():
    forest_items.append(("data", _short_m(r["method"]), (float(r["beta"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pval"]), "IVW" in r["method"])))

forest_items.append(("header", "UKB Female depression (N = 194,153)", None))
for _, r in uk_mr.iloc[:3].iterrows():  # Wald, IVW, Weighted median
    b = float(r["beta"]) * uk_scale
    lo = float(r["ci_lo"]) * uk_scale
    hi = float(r["ci_hi"]) * uk_scale
    forest_items.append(("data", _short_m(r["method"]), (b, lo, hi, float(r["pval"]), "IVW" in r["method"])))

n_f = len(forest_items)
axA.axvline(0.0, color=MUTED, ls="--", lw=0.75, zorder=1)
yt, yl = [], []
for i, (kind, lbl, vals) in enumerate(forest_items):
    yy = n_f - 1 - i
    yt.append(yy)
    if kind == "header":
        yl.append(lbl)
        axA.axhspan(yy - 0.42, yy + 0.42, facecolor=BAND, edgecolor="none", zorder=0)
        continue
    yl.append("  " + lbl)
    b, lo, hi, pv, is_prim = vals
    sig = pv < 0.05
    fcol = (RED if b < 0 else TEAL) if sig else "white"
    axA.hlines(yy, lo, hi, color=NAVY, lw=1.05 if is_prim else 0.85, zorder=2)
    axA.scatter(b, yy, marker="s", s=24 if is_prim else 20, facecolor=fcol, edgecolor=NAVY, lw=0.65, zorder=3)
    axA.text(0.30, yy, f"{fmt_num(b)} ({fmt_num(lo)}, {fmt_num(hi)})", va="center", ha="left",
             fontsize=5.2, fontweight="bold" if is_prim else "normal", color=INK)
    axA.text(0.95, yy, fmt_p(pv), va="center", ha="left", fontsize=5.2,
             fontweight="bold" if sig else "normal", color=NAVY if sig else MUTED)

axA.set_yticks(yt, yl, fontsize=5.5)
for lbl, (kind, _, vals) in zip(axA.get_yticklabels(), forest_items):
    if kind == "header":
        lbl.set_fontweight("bold"); lbl.set_color(NAVY)
axA.set_xlim(-0.90, 1.12)
axA.set_xticks([-0.8, -0.4, 0.0, 0.2])
axA.set_xticklabels([f"{MINUS}0.8", f"{MINUS}0.4", "0.0", "0.2"])
axA.set_ylim(-0.7, n_f - 0.1)
axA.text(0.30, n_f - 0.02, "log-OR (95% CI)", fontsize=5.4, fontweight="bold", color=SLATE, va="bottom")
axA.text(0.95, n_f - 0.02, "P", fontsize=5.4, fontweight="bold", color=SLATE, va="bottom")
axA.set_xlabel("Depression log-OR per SD cortisol (95% CI)", fontsize=6.2)
axA.set_title("a   Causal MR: CORNET cortisol \u2192 depression (specificity control)",
              loc="left", fontsize=7.3, fontweight="bold", color=NAVY, pad=10)

# =============================================================================
# PANEL B: SNP-LEVEL SCATTER (K = 13 CLUMPED CORTISOL SNPs -> FINNGEN R13)
# =============================================================================
axB.axhline(0.0, color=LIGHT, lw=0.7, zorder=0)
axB.errorbar(
    fg_snp["beta_exp"], fg_snp["beta_out"],
    xerr=fg_snp["se_exp"], yerr=fg_snp["se_out"],
    fmt="o", markersize=3.0, color="#222222", ecolor=GREY,
    elinewidth=0.5, alpha=0.82, markeredgecolor="none", zorder=2,
)
# Highlight canonical SERPINA6 CBG locus (rs9989237)
cbg = fg_snp[fg_snp["SNP"] == "rs9989237"]
if not cbg.empty:
    rc = cbg.iloc[0]
    axB.scatter(rc["beta_exp"], rc["beta_out"], s=34, facecolor=RED, edgecolor=NAVY, lw=0.75, zorder=5)
    axB.annotate("SERPINA6\n(rs9989237)", xy=(rc["beta_exp"], rc["beta_out"]),
                 xytext=(rc["beta_exp"] + 0.045, rc["beta_out"] + 0.020),
                 fontsize=5.5, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="-", color=RED, lw=0.6))

xs = np.linspace(0, float(fg_snp["beta_exp"].max()) * 1.06, 80)
b_ivw = float(fg_mr[fg_mr["method"].str.contains("IVW")]["beta"].iloc[0])
p_ivw = float(fg_mr[fg_mr["method"].str.contains("IVW")]["pval"].iloc[0])
b_wm  = float(fg_mr[fg_mr["method"].str.contains("Weighted")]["beta"].iloc[0])
p_wm  = float(fg_mr[fg_mr["method"].str.contains("Weighted")]["pval"].iloc[0])
b_eg  = float(fg_mr[fg_mr["method"].str.contains("Egger")]["beta"].iloc[0])
p_eg  = float(fg_mr[fg_mr["method"].str.contains("Egger")]["pval"].iloc[0])
# Compute Egger intercept for scatter line
w_eg = 1.0 / (fg_snp["se_out"].values ** 2)
X_eg = np.column_stack([np.ones(len(fg_snp)), fg_snp["beta_exp"].values])
int_eg = float((np.linalg.pinv((X_eg.T * w_eg) @ X_eg) @ ((X_eg.T * w_eg) @ fg_snp["beta_out"].values))[0])

axB.plot(xs, b_ivw * xs, color=RED, lw=1.3, label=f"IVW (P = {p_ivw:.2f})", zorder=4)
axB.plot(xs, b_wm * xs, color=BLUE, ls="--", lw=1.05, label=f"Weighted median (P = {p_wm:.2f})", zorder=4)
axB.plot(xs, int_eg + b_eg * xs, color=PLUM, ls=":", lw=1.05, label=f"MR-Egger (P = {p_eg:.2f})", zorder=4)
axB.set_xlabel("SNP effect on morning cortisol (SD)", fontsize=6.2)
axB.set_ylabel("SNP effect on FinnGen depression (log-OR)", fontsize=6.2)
axB.set_title("b   SNP-level concordance (FinnGen R13, K = 13)", loc="left", fontsize=7.3, fontweight="bold", color=NAVY, pad=10)
axB.legend(loc="lower right", frameon=False, fontsize=5.3)

# =============================================================================
# PANEL C: PAN-TISSUE CORTISOL RECEPTION (37 FEMALE HCA TISSUES)
# =============================================================================
t_sum = (
    cort_htc.groupby("tissue", as_index=False)
    .agg(max_strength=("Strength", "max"))
    .sort_values("max_strength", ascending=False)
    .head(12)
    .iloc[::-1]
    .reset_index(drop=True)
)
t_highlight = {"CerebralCortex": MUTED, "Pituitary": PLUM, "Hypothalamus": BLUE}
t_lbl_col = {"CerebralCortex": NAVY, "Pituitary": PLUM, "Hypothalamus": BLUE_D}
bar_cols = [t_highlight.get(t, "#E5E7EB") for t in t_sum["tissue"]]
axC.barh(range(len(t_sum)), t_sum["max_strength"], height=0.68, color=bar_cols, edgecolor=NAVY, lw=0.5)
axC.set_yticks(range(len(t_sum)), [pretty_tissue(t) for t in t_sum["tissue"]], fontsize=5.7)
for lbl, t in zip(axC.get_yticklabels(), t_sum["tissue"]):
    if t in t_lbl_col:
        lbl.set_color(t_lbl_col[t]); lbl.set_fontweight("bold")
axC.set_xlabel("Max cortisol receptor strength (NR3C1/2)", fontsize=6.2)
axC.set_title("c   Pan-tissue cortisol reception (37 tissues)", loc="left", fontsize=7.3, fontweight="bold", color=NAVY, pad=7)

# =============================================================================
# PANEL D: 11-FEMALE ADRENAL ZONA FASCICULATA (ZF) SYNTHESIS ACROSS AGE
# =============================================================================
pb_zf = adr_pb[adr_pb["zone"] == "ZF"].copy()
lm_zf = adr_lm[(adr_lm["cohort"] == "All_11F_binary") & (adr_lm["zone"] == "ZF")].set_index("gene")
zf_genes = ["STAR", "CYP11A1", "CYP17A1", "HSD3B2", "CYP21A2", "CYP11B1"]
rng = np.random.default_rng(7)

for xi, g in enumerate(zf_genes):
    sg = pb_zf[pb_zf["gene"] == g]
    for mask_lt, xoff, col in [(True, -0.17, MUTED), (False, +0.17, RED)]:
        vals = sg[sg["age"] < 50]["mean_expr"].values if mask_lt else sg[sg["age"] >= 50]["mean_expr"].values
        axD.plot([xi + xoff, xi + xoff], np.percentile(vals, [25, 75]), color=col, lw=1.25, alpha=0.65)
        axD.plot([xi + xoff - 0.10, xi + xoff + 0.10], [np.median(vals)] * 2, color=NAVY, lw=1.55, zorder=4)
        jit = rng.uniform(-0.045, 0.045, size=len(vals))
        axD.scatter(xi + xoff + jit, vals, s=15, facecolor=col, edgecolor=NAVY, lw=0.45, zorder=3)
    pv = float(lm_zf.loc[g, "p_value"]) if g in lm_zf.index else 1.0
    star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "ns")
    axD.text(xi, sg["mean_expr"].max() + 0.14, star, ha="center", va="bottom",
             fontsize=6.2, fontweight="bold" if star != "ns" else "normal",
             color=RED if star != "ns" else MUTED)

axD.set_xticks(range(len(zf_genes)), [f"$\\it{{{g}}}$" for g in zf_genes], fontsize=6.1)
axD.set_ylabel("Donor mean expression", fontsize=6.2)
axD.set_ylim(-0.15, float(pb_zf[pb_zf["gene"].isin(zf_genes)]["mean_expr"].max()) + 0.85)
axD.set_title("d   Adrenal zona fasciculata synthesis (11 female donors)", loc="left", fontsize=7.3, fontweight="bold", color=NAVY, pad=7)
axD.legend(handles=[
    Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY, markersize=4.5, label="Age <50 y"),
    Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=NAVY, markersize=4.5, label="Age \u226550 y"),
], loc="upper right", frameon=False, fontsize=5.4, ncol=2, handletextpad=0.3)

# =============================================================================
# PANEL E: TOP MOOD & HPA TARGET CELL TYPES (PITUITARY, HYPOTHALAMUS, CORTEX)
# =============================================================================
parts = []
for t in ("Pituitary", "Hypothalamus", "CerebralCortex"):
    ts = cort_htc[cort_htc["tissue"] == t].copy()
    if t == "Hypothalamus":
        ts = ts[ts["Celltype_unique"].str.contains("GLU|GABA|Cholin", case=False, regex=True)]
    elif t == "CerebralCortex":
        ts = ts[ts["Celltype_unique"].str.contains("____neuron_", regex=False)]
    parts.append(ts.sort_values("Strength", ascending=False).head(4))

tct = pd.concat(parts, ignore_index=True).sort_values("Strength", ascending=False).head(12).iloc[::-1].reset_index(drop=True)
tct["label"] = [format_ct(r["tissue"], r["Celltype_unique"]) for _, r in tct.iterrows()]
ct_cols = {"Pituitary": PLUM, "Hypothalamus": BLUE, "CerebralCortex": MUTED}

yE = np.arange(len(tct))
axE.barh(yE, tct["Strength"], height=0.66, color=[ct_cols[t] for t in tct["tissue"]], edgecolor=NAVY, lw=0.55)
axE.set_yticks(yE, tct["label"], fontsize=5.8)
for lbl, t, raw_l in zip(axE.get_yticklabels(), tct["tissue"], tct["label"]):
    if t == "Pituitary" and "corticotroph" in raw_l:
        lbl.set_color(PLUM); lbl.set_fontweight("bold")
    elif t == "Hypothalamus":
        lbl.set_color(BLUE_D); lbl.set_fontweight("bold")
axE.set_xlabel("Normalised cortisol receiving strength (Hormone Cell Atlas)", fontsize=6.2)
axE.set_title("e   Top HPA-axis and mood target cell types (Pituitary, Hypothalamus, Cerebral cortex)",
              loc="left", fontsize=7.3, fontweight="bold", color=NAVY, pad=7)
axE.legend(handles=[
    Line2D([], [], marker="s", color="none", markerfacecolor=PLUM, markeredgecolor=NAVY, markersize=4.8, label="Pituitary (HPA feedback)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=BLUE, markeredgecolor=NAVY, markersize=4.8, label="Hypothalamus (neurons)"),
    Line2D([], [], marker="s", color="none", markerfacecolor=MUTED, markeredgecolor=NAVY, markersize=4.8, label="Cerebral cortex (neurons)"),
], loc="lower right", frameon=False, fontsize=5.5)

save_standalone_and_a4(fig, OUT_DIR, "suppl_fig8_hormone2phenotype_cortisol")
print("Wrote suppl_fig8_hormone2phenotype_cortisol.{pdf,png,svg} and A4 artboard!")
