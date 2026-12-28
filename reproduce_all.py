#!/usr/bin/env python3
"""
1-Click Zero-Cache End-to-End Reproduction of `sleepMenopause`
==============================================================
Reproduces ALL public-data analyses and key figures directly from the cleaned
`.h5ad` single-cell atlas, harmonised 1000G-EUR MR SNPs, Hormone Cell Atlas
reference, and AlphaGenome 2 per-variant scores committed to this repository.

ZERO pre-computed MR or `lmer` result caches are read or reused: every single
statistical model is computed fresh from scratch on every run into `outputs/`.

Usage:
    python reproduce_all.py [--out outputs] [--clump-r2 0.01]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import fisher_exact

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl_sleepmenopause"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"


# =============================================================================
# 1. PURE-PYTHON LIVE MR ESTIMATORS (IVW, Weighted Median, MR-Egger, LOO, MVMR)
# =============================================================================
def ivw_mre(bx: np.ndarray, by: np.ndarray, sy: np.ndarray) -> Tuple[float, float, float, float, float]:
    w = (bx ** 2) / (sy ** 2)
    b = float(np.sum(bx * by / (sy ** 2)) / np.sum(w))
    se_fe = float(1.0 / np.sqrt(np.sum(w)))
    q = float(np.sum(((by - b * bx) ** 2) / (sy ** 2)))
    df = max(len(bx) - 1, 1)
    q_p = float(stats.chi2.sf(q, df)) if len(bx) > 1 else 1.0
    se = se_fe * np.sqrt(max(1.0, q / df))
    p = float(2.0 * stats.norm.sf(abs(b / se))) if se > 0 else 1.0
    return b, se, p, q, q_p


def weighted_median_mr(bx: np.ndarray, by: np.ndarray, sx: np.ndarray, sy: np.ndarray, n_boot: int = 1000) -> Tuple[float, float, float]:
    def _wm(x, y, s_x, s_y):
        ratio = y / x
        se_r = np.sqrt((s_y ** 2) / (x ** 2) + ((y ** 2) * (s_x ** 2)) / (x ** 4))
        w = 1.0 / (se_r ** 2)
        order = np.argsort(ratio)
        r_s, w_s = ratio[order], w[order]
        p = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
        return float(np.interp(0.5, p, r_s))

    est = _wm(bx, by, sx, sy)
    rng = np.random.default_rng(20261222)
    boots = [_wm(rng.normal(bx, sx), rng.normal(by, sy), sx, sy) for _ in range(n_boot)]
    se = float(np.std(boots, ddof=1))
    p = float(2.0 * stats.norm.sf(abs(est / se))) if se > 0 else 1.0
    return est, se, p


def mr_egger(bx: np.ndarray, by: np.ndarray, sy: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    if len(bx) < 3:
        return (np.nan,) * 6
    w = 1.0 / (sy ** 2)
    X = np.column_stack([np.ones_like(bx), bx])
    XtW = X.T * w
    cov_inv = np.linalg.pinv(XtW @ X)
    coef = cov_inv @ (XtW @ by)
    resid = by - X @ coef
    df = len(bx) - 2
    phi = max(1.0, float(np.sum(w * resid ** 2) / df))
    se_vec = np.sqrt(np.diag(cov_inv) * phi)
    int_b, sl_b = float(coef[0]), float(coef[1])
    int_se, sl_se = float(se_vec[0]), float(se_vec[1])
    sl_p = float(2.0 * stats.t.sf(abs(sl_b / sl_se), df))
    int_p = float(2.0 * stats.t.sf(abs(int_b / int_se), df))
    return sl_b, sl_se, sl_p, int_b, int_se, int_p


def mvmr_ivw_mre(B_exp: np.ndarray, by: np.ndarray, sy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multiplicative random-effects multivariable MR IVW."""
    w = 1.0 / (sy ** 2)
    XtW = B_exp.T * w
    cov_inv = np.linalg.pinv(XtW @ B_exp)
    beta = cov_inv @ (XtW @ by)
    resid = by - B_exp @ beta
    df = max(len(by) - B_exp.shape[1], 1)
    phi = max(1.0, float(np.sum(w * resid ** 2) / df))
    se = np.sqrt(np.diag(cov_inv) * phi)
    p = 2.0 * stats.norm.sf(np.abs(beta / se))
    return beta, se, p


def run_stage1_mr(tables_dir: Path, clump_r2: float = 0.01) -> Dict[str, pd.DataFrame]:
    print("\n[1/4] Running LIVE Two-Sample, Multivariable & Reverse MR from cleaned 1000G-EUR SNPs...")
    mr_dir = DATA_DIR / "mr_snps"
    r2_tag = "0.01" if clump_r2 >= 0.005 else "0.001"
    k_fg = 0.103719
    logor_to_liab = float(k_fg * (1.0 - k_fg) / stats.norm.pdf(stats.norm.isf(k_fg)))
    sd_ukb_f = 0.8895

    # Univariable FinnGen R13 + UKB Female
    specs = [
        ("Bioavailable T (F)", f"bioavailable_t_female__finngen_r13_insomnia__r2_{r2_tag}.tsv.gz", "bioavailable_t_female__ukb_female_insomnia.tsv.gz"),
        ("Total T (F)",        f"total_t_female__finngen_r13_insomnia__r2_{r2_tag}.tsv.gz",        "total_t_female__ukb_female_insomnia.tsv.gz"),
        ("SHBG (F)",           "shbg_female__finngen_r13_insomnia__r2_0.001.tsv.gz",               "shbg_female__ukb_female_insomnia.tsv.gz"),
        ("BMI (F)",            "bmi_female__finngen_r13_insomnia__r2_0.001.tsv.gz",                "bmi_female__ukb_female_insomnia.tsv.gz"),
    ]
    univ_rows = []
    meta_rows = []
    bio_fg_df = None
    bio_loo_df = None

    for exp_lbl, fg_file, ukb_file in specs:
        df_fg = pd.read_csv(mr_dir / fg_file, sep="\t")
        bx, sx, by, sy = df_fg["beta_exp"].values, df_fg["se_exp"].values, df_fg["beta_out"].values, df_fg["se_out"].values
        mean_f = float(np.mean((bx / sx) ** 2))
        b_ivw, se_ivw, p_ivw, q, q_p = ivw_mre(bx, by, sy)
        b_wm, se_wm, p_wm = weighted_median_mr(bx, by, sx, sy)
        b_eg, se_eg, p_eg, int_eg, _, int_p = mr_egger(bx, by, sy)

        for m_nm, bm, sm, pm in [
            ("IVW", b_ivw, se_ivw, p_ivw),
            ("Weighted median", b_wm, se_wm, p_wm),
            ("MR-Egger", b_eg, se_eg, p_eg),
        ]:
            univ_rows.append({
                "exposure": exp_lbl, "outcome": "FinnGen R13 F5_INSOMNIA", "method": m_nm,
                "nsnp": len(df_fg), "mean_F": round(mean_f, 1),
                "beta": bm, "se": sm, "OR": float(np.exp(bm)),
                "OR_lo": float(np.exp(bm - 1.96 * sm)), "OR_hi": float(np.exp(bm + 1.96 * sm)),
                "pval": pm, "egger_int_p": int_p if m_nm == "MR-Egger" else np.nan,
                "liab_beta": bm * logor_to_liab, "liab_se": sm * logor_to_liab,
            })

        if exp_lbl == "Bioavailable T (F)":
            bio_fg_df = df_fg.copy()
            loo_rows = []
            for i in range(len(df_fg)):
                m = np.ones(len(df_fg), dtype=bool)
                m[i] = False
                bi, sei, pi, _, _ = ivw_mre(bx[m], by[m], sy[m])
                loo_rows.append({"SNP": df_fg.iloc[i]["SNP"], "beta": bi, "se": sei, "OR": np.exp(bi), "pval": pi})
            bio_loo_df = pd.DataFrame(loo_rows)
            n_sig_loo = int((bio_loo_df["pval"] < 0.05).sum())
            print(f"  Bioavailable T (F) -> FinnGen R13 (K={len(df_fg)}, mean F={mean_f:.1f}): "
                  f"IVW OR={np.exp(b_ivw):.3f} (P={p_ivw:.4g}) | WM OR={np.exp(b_wm):.3f} (P={p_wm:.4g}) | "
                  f"Egger OR={np.exp(b_eg):.3f} (P={p_eg:.4g}, int P={int_p:.2f}) | LOO P<0.05: {n_sig_loo}/{len(df_fg)}")

        # UK Biobank female IVW + liability meta-analysis
        df_uk = pd.read_csv(mr_dir / ukb_file, sep="\t")
        bu, seu, pu, _, _ = ivw_mre(df_uk["beta_exp"].values, df_uk["beta_out"].values, df_uk["se_out"].values)
        b_fg_l, se_fg_l = b_ivw * logor_to_liab, se_ivw * logor_to_liab
        b_uk_l, se_uk_l = bu / sd_ukb_f, seu / sd_ukb_f
        w1, w2 = 1.0 / (se_fg_l ** 2), 1.0 / (se_uk_l ** 2)
        b_mt = float((w1 * b_fg_l + w2 * b_uk_l) / (w1 + w2))
        se_mt = float(1.0 / np.sqrt(w1 + w2))
        p_mt = float(2.0 * stats.norm.sf(abs(b_mt / se_mt)))
        univ_rows.append({
            "exposure": exp_lbl, "outcome": "UKB Female Insomnia", "method": "IVW",
            "nsnp": len(df_uk), "mean_F": round(float(np.mean((df_uk["beta_exp"] / df_uk["se_exp"]) ** 2)), 1),
            "beta": bu, "se": seu, "OR": np.nan, "OR_lo": np.nan, "OR_hi": np.nan,
            "pval": pu, "egger_int_p": np.nan,
            "liab_beta": b_uk_l, "liab_se": se_uk_l,
        })
        meta_rows.append({
            "exposure": exp_lbl, "fg_nsnp": len(df_fg), "ukb_nsnp": len(df_uk),
            "fg_liab_beta": b_fg_l, "fg_liab_se": se_fg_l, "fg_p": p_ivw,
            "ukb_liab_beta": b_uk_l, "ukb_liab_se": se_uk_l, "ukb_p": pu,
            "meta_liab_beta": b_mt, "meta_liab_se": se_mt, "meta_p": p_mt,
        })

    # Multivariable MR (5 models on FinnGen R13)
    mvmr_specs = [
        ("BioT + BMI",         "mvmr_BioT_BMI__finngen_r13_insomnia.tsv.gz",         ["BioT", "BMI"]),
        ("BioT + SHBG",        "mvmr_BioT_SHBG__finngen_r13_insomnia.tsv.gz",        ["BioT", "SHBG"]),
        ("BioT + SHBG + BMI",  "mvmr_BioT_SHBG_BMI__finngen_r13_insomnia.tsv.gz",    ["BioT", "SHBG", "BMI"]),
        ("TotalT + SHBG",      "mvmr_TotalT_SHBG__finngen_r13_insomnia.tsv.gz",      ["TotalT", "SHBG"]),
        ("TotalT + SHBG + BMI","mvmr_TotalT_SHBG_BMI__finngen_r13_insomnia.tsv.gz",  ["TotalT", "SHBG", "BMI"]),
    ]
    mvmr_rows = []
    for mdl, fname, exps in mvmr_specs:
        dm = pd.read_csv(mr_dir / fname, sep="\t")
        req_cols = [f"beta_{e}" for e in exps] + ["beta_FG_R13", "se_FG_R13"]
        dm = dm.dropna(subset=req_cols).copy()
        dm = dm[dm["se_FG_R13"] > 0].copy()
        B_exp = np.column_stack([dm[f"beta_{e}"].values.astype(float) for e in exps])
        b_mv, se_mv, p_mv = mvmr_ivw_mre(B_exp, dm["beta_FG_R13"].values.astype(float), dm["se_FG_R13"].values.astype(float))
        for e, bm, sm, pm in zip(exps, b_mv, se_mv, p_mv):
            mvmr_rows.append({
                "model": mdl, "exposure": e, "nsnp": len(dm),
                "beta": float(bm), "se": float(sm), "OR": float(np.exp(bm)),
                "OR_lo": float(np.exp(bm - 1.96 * sm)), "OR_hi": float(np.exp(bm + 1.96 * sm)),
                "pval": float(pm),
            })

    # Reverse MR (FinnGen R13 Insomnia -> exposures)
    rev_raw = pd.read_csv(mr_dir / "reverse_finngen_r13_insomnia__exposures.tsv.gz", sep="\t")
    rev_rows = []
    for out_nm, grp in rev_raw.groupby("outcome"):
        br, ser, pr, _, _ = ivw_mre(grp["beta_exp"].values, grp["beta_out"].values, grp["se_out"].values)
        rev_rows.append({"exposure": "FinnGen R13 Insomnia", "outcome": out_nm, "nsnp": len(grp), "beta": br, "se": ser, "pval": pr})

    # External Cortisol -> Depression benchmark
    cort_rows = []
    for coh, fn in [("FinnGen R13 Depression", "cortisol__finngen_r13_depression.tsv.gz"),
                    ("UKB Female Depression", "cortisol__ukb_female_depression.tsv.gz")]:
        dc = pd.read_csv(mr_dir / fn, sep="\t")
        # Wald ratio at canonical SERPINA6 locus (first SNP) + suggestive IVW
        r0 = dc.iloc[0]
        bw = float(r0["beta_out"] / r0["beta_exp"])
        sw = float(r0["se_out"] / abs(r0["beta_exp"]))
        pw = float(2.0 * stats.norm.sf(abs(bw / sw)))
        bi, si, pi, _, _ = ivw_mre(dc["beta_exp"].values, dc["beta_out"].values, dc["se_out"].values)
        cort_rows.append({"cohort": coh, "subset": "SERPINA6 Wald (K=1)", "nsnp": 1, "beta": bw, "se": sw, "pval": pw})
        cort_rows.append({"cohort": coh, "subset": f"Suggestive IVW (K={len(dc)})", "nsnp": len(dc), "beta": bi, "se": si, "pval": pi})

    univ_df = pd.DataFrame(univ_rows)
    meta_df = pd.DataFrame(meta_rows)
    mvmr_df = pd.DataFrame(mvmr_rows)
    rev_df = pd.DataFrame(rev_rows)
    cort_df = pd.DataFrame(cort_rows)

    univ_df.to_csv(tables_dir / "mr_univariable_live.tsv", sep="\t", index=False)
    meta_df.to_csv(tables_dir / "mr_meta_live.tsv", sep="\t", index=False)
    mvmr_df.to_csv(tables_dir / "mr_mvmr_live.tsv", sep="\t", index=False)
    rev_df.to_csv(tables_dir / "mr_reverse_live.tsv", sep="\t", index=False)
    cort_df.to_csv(tables_dir / "mr_cortisol_benchmark_live.tsv", sep="\t", index=False)
    if bio_loo_df is not None:
        bio_loo_df.to_csv(tables_dir / "mr_bioT_loo_live.tsv", sep="\t", index=False)

    return {
        "univ": univ_df, "meta": meta_df, "mvmr": mvmr_df, "rev": rev_df,
        "cort": cort_df, "bio_fg": bio_fg_df, "bio_loo": bio_loo_df,
    }


# =============================================================================
# 2. LIVE DONOR-LEVEL REML MIXED-EFFECTS AGEING MODELS FROM CLEANED `.h5ad`
# =============================================================================
def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, ranked[i] * n / (i + 1))
        q[i] = min(prev, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def run_stage2_single_cell(tables_dir: Path) -> Dict[str, pd.DataFrame]:
    print("\n[2/4] Fitting LIVE donor-level REML MixedLM ageing models from cleaned `.h5ad`...")
    import anndata as ad
    import statsmodels.formula.api as smf

    h5_path = DATA_DIR / "h5ad" / "female_ovary_adrenal_ageing.h5ad"
    adata = ad.read_h5ad(h5_path)
    print(f"  Loaded {h5_path.name}: {adata.n_obs:,} cells x {adata.n_vars} genes (zero cached lmer tables)")

    def _fit_panel(tissue: str, ct: str, genes: List[str], *, assay_filter: str | None = None,
                   adjust_assay: bool = False, term: str = "age_ge50", min_cells: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
        mask = (adata.obs["tissue"].astype(str) == tissue) & (adata.obs["cell_type"].astype(str) == ct)
        if assay_filter is not None:
            mask &= (adata.obs["assay"].astype(str) == assay_filter)
        sub = adata[mask]
        meta = sub.obs[["donor_id", "menopause", "assay", "age"]].copy()
        meta["donor_id"] = meta["donor_id"].astype(str)
        meta["menopause"] = meta["menopause"].astype(str)
        meta["assay"] = meta["assay"].astype(str)
        meta["age"] = pd.to_numeric(meta["age"], errors="coerce")

        vc = meta["donor_id"].value_counts()
        keep_d = vc[vc >= min_cells].index
        km = meta["donor_id"].isin(keep_d).values
        meta = meta.loc[km].reset_index(drop=True)
        X = sub[km, genes].X
        X_arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        meta["age_ge50"] = (meta["menopause"] == ">=50").astype(float)
        meta["age_dec"] = meta["age"] / 10.0
        meta["is_snrna"] = (meta["assay"] == "snRNA").astype(float)

        pb_rows, lm_rows = [], []
        for j, g in enumerate(genes):
            df = meta.copy()
            df["y"] = X_arr[:, j].astype(float)
            for did, grp in df.groupby("donor_id", sort=False):
                pb_rows.append({
                    "donor_id": did, "tissue": tissue, "cell_type": ct, "gene": g,
                    "menopause": str(grp["menopause"].iloc[0]), "assay": str(grp["assay"].iloc[0]),
                    "age": float(grp["age"].iloc[0]) if pd.notna(grp["age"].iloc[0]) else np.nan,
                    "n_cells": int(len(grp)), "mean_expr": float(grp["y"].mean()),
                })
            n_d = int(df["donor_id"].nunique())
            use_a = adjust_assay and (df["is_snrna"].nunique() > 1)
            fml = f"y ~ {term} + is_snrna" if use_a else f"y ~ {term}"
            df_t = max(n_d - (3 if use_a else 2), 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm(fml, df, groups=df["donor_id"]).fit(reml=True, method="lbfgs")
            est, se = float(fit.params[term]), float(fit.bse[term])
            tval = est / se if se > 0 else 0.0
            pval = float(2.0 * stats.t.sf(abs(tval), df=df_t))
            lm_rows.append({
                "tissue": tissue, "cell_type": ct, "assay_scope": assay_filter or ("assay_adj" if use_a else "all"),
                "term": term, "gene": g, "n_donors": n_d, "n_cells": int(len(df)),
                "beta": est, "se": se, "df": df_t, "t_value": tval, "p_value": pval,
            })
        lm_df = pd.DataFrame(lm_rows)
        if not lm_df.empty:
            lm_df["p_adj"] = _bh_fdr(lm_df["p_value"].values)
        return pd.DataFrame(pb_rows), lm_df

    ov_genes = ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "AKR1C3", "AR"]
    adr_genes = ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1", "CYP21A2", "CYP11B1", "CYP11B2", "AKR1C3", "AR"]

    ov_ti_pb, ov_ti_lm = _fit_panel("Ovary", "theca_interna", ov_genes, min_cells=10)
    _, ov_ts_lm = _fit_panel("Ovary", "theca_stroma_cell", ov_genes, min_cells=10)
    _, br_sc_lm = _fit_panel("Breast", "luminal_cell_hormone_responsive", ["AKR1C3", "AR", "CYB5A"], assay_filter="scRNA", min_cells=10)
    _, br_sn_lm = _fit_panel("Breast", "luminal_cell_hormone_responsive", ["AKR1C3", "AR", "CYB5A"], assay_filter="snRNA", min_cells=10)

    adr_zr_pb, adr_zr_bin = _fit_panel("AdrenalGland", "ZR", adr_genes, adjust_assay=True, term="age_ge50", min_cells=15)
    _, adr_zr_dec = _fit_panel("AdrenalGland", "ZR", adr_genes, adjust_assay=True, term="age_dec", min_cells=15)
    adr_zf_pb, adr_zf_bin = _fit_panel("AdrenalGland", "ZF", adr_genes, adjust_assay=True, term="age_ge50", min_cells=15)

    all_lm = pd.concat([ov_ti_lm, ov_ts_lm, br_sc_lm, br_sn_lm, adr_zr_bin, adr_zr_dec, adr_zf_bin], ignore_index=True)
    all_lm.to_csv(tables_dir / "single_cell_lmer_live.tsv", sep="\t", index=False)

    print("  Ovary theca_interna (n=12 donors, REML MixedLM):")
    for _, r in ov_ti_lm[ov_ti_lm["gene"].isin(["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2"])].iterrows():
        print(f"    {r['gene']:8s}  beta={r['beta']:+.3f}  P={r['p_value']:.2e}  BH q={r['p_adj']:.2e}")
    s_bin = adr_zr_bin[adr_zr_bin["gene"] == "SULT2A1"].iloc[0]
    s_dec = adr_zr_dec[adr_zr_dec["gene"] == "SULT2A1"].iloc[0]
    print(f"  Adrenal ZR SULT2A1 (11F assay-adj): binary beta={s_bin['beta']:+.3f} (P={s_bin['p_value']:.4f}) | "
          f"per-decade beta={s_dec['beta']:+.3f} (P={s_dec['p_value']:.2e}, BH q={s_dec['p_adj']:.4f})")

    # Brain neuronal AR ranking from HCA HTC
    htc = pd.read_csv(DATA_DIR / "hca" / "hca_female_htc.csv.gz")
    t_sub = htc[htc["Hormone"].str.lower() == "testosterone"].copy()
    hyp = t_sub[(t_sub["tissue"] == "Hypothalamus") & t_sub["Celltype_unique"].str.contains("GLU|GABA|Cholin", case=False, regex=True)]
    ctx = t_sub[(t_sub["tissue"] == "CerebralCortex") & t_sub["Celltype_unique"].str.contains("____neuron_", regex=False)]
    brain_top = pd.concat([hyp, ctx], ignore_index=True).sort_values("Strength", ascending=False).head(15).reset_index(drop=True)
    brain_top.to_csv(tables_dir / "hca_brain_ar_neurons_live.tsv", sep="\t", index=False)
    print(f"  Top female brain AR+ neuron: {brain_top.iloc[0]['Celltype_unique']} (strength={brain_top.iloc[0]['Strength']:.2f})")

    adr_umap = pd.DataFrame(adata.uns["adrenal_11donor_projected_umap"]) if "adrenal_11donor_projected_umap" in adata.uns else pd.DataFrame()
    return {
        "ov_pb": ov_ti_pb, "ov_lm": ov_ti_lm, "adr_zr_pb": adr_zr_pb, "adr_zr_lm": adr_zr_bin,
        "adr_zf_pb": adr_zf_pb, "adr_zf_lm": adr_zf_bin, "brain_top": brain_top, "adr_umap": adr_umap,
        "all_lm": all_lm,
    }


# =============================================================================
# 3. LIVE ALPHAGENOME 2 ORGAN ENRICHMENT & TARGET NOMINATION
# =============================================================================
def run_stage3_alphagenome(tables_dir: Path) -> Dict[str, object]:
    print("\n[3/4] Running LIVE AlphaGenome 2 organ-enrichment & target nomination...")
    ag_dir = DATA_DIR / "alphagenome"
    ccs = pd.read_csv(ag_dir / "cc_variant_summary_multidonor.csv")
    ccn = pd.read_csv(ag_dir / "cc_nominated_gene_multidonor.csv")

    t_all = ccs[ccs["grp"] == "testosterone"]
    i_all = ccs[ccs["grp"] == "insomnia"]
    t_adr, i_adr = int(t_all["adrenal_cortex"].sum()), int(i_all["adrenal_cortex"].sum())
    or_adr, p_adr = fisher_exact([[t_adr, len(t_all) - t_adr], [i_adr, len(i_all) - i_adr]])

    ccn3 = ccn[ccn["tissue"].isin(["AdrenalGland", "Hypothalamus", "Ovary"])].copy()
    peaks = ccn3.loc[ccn3.groupby("rsid")["raw_score"].apply(lambda s: s.abs().idxmax())].copy()
    peaks["abs_score"] = peaks["raw_score"].abs()
    peaks = peaks.sort_values("abs_score", ascending=False).reset_index(drop=True)
    peaks.to_csv(tables_dir / "alphagenome2_peaks_live.tsv", sep="\t", index=False)

    print(f"  Unbiased adrenal-cortex enrichment (45 variants): Testosterone {t_adr}/{len(t_all)} vs Insomnia {i_adr}/{len(i_all)} "
          f"-> Fisher OR={or_adr:.2f}, P={p_adr:.4f}")
    print(f"  Top regulatory target: {peaks.iloc[0]['nominated_gene']} ({peaks.iloc[0]['rsid']}, "
          f"{peaks.iloc[0]['tissue']}:{peaks.iloc[0]['cell_type']}, logFC={peaks.iloc[0]['raw_score']:+.2f})")
    return {"or": float(or_adr), "p": float(p_adr), "t_adr": t_adr, "t_n": len(t_all), "i_adr": i_adr, "i_n": len(i_all), "peaks": peaks, "ccn3": ccn3}


# =============================================================================
# 4. GENERATE REPRODUCED SUMMARY FIGURES (VECTOR PDF + 300 DPI PNG)
# =============================================================================
def generate_figures(out_dir: Path, mr: Dict, sc: Dict, ag: Dict) -> List[Path]:
    print("\n[4/4] Rendering reproduced publication figures (PDF + PNG)...")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    RED, TEAL, BLUE, NAVY, SLATE, AMBER = "#C83E4D", "#1E7A66", "#2B5C8F", "#111827", "#64748B", "#D97724"
    saved = []

    # Figure 5 (Reproduced MR Forest + Scatter)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor="white")
    meta = mr["meta"]
    rows = []
    for _, r in meta.iterrows():
        rows.append((f"{r['exposure']} — FinnGen R13", r["fg_liab_beta"], r["fg_liab_se"], r["fg_p"], False))
        rows.append((f"{r['exposure']} — UKB Female",  r["ukb_liab_beta"], r["ukb_liab_se"], r["ukb_p"], False))
        rows.append((f"{r['exposure']} — Meta-analysis", r["meta_liab_beta"], r["meta_liab_se"], r["meta_p"], True))
    axL.axvline(0, color=SLATE, ls="--", lw=0.8)
    for i, (lbl, b, se, pv, is_m) in enumerate(rows):
        y = len(rows) - 1 - i
        col = (RED if b < 0 else TEAL) if pv < 0.05 else "white"
        axL.hlines(y, b - 1.96 * se, b + 1.96 * se, color=NAVY, lw=1.2 if is_m else 0.9)
        axL.scatter(b, y, marker="D" if is_m else "s", s=36 if is_m else 26, facecolor=col, edgecolor=NAVY, lw=0.7, zorder=3)
    axL.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7.5)
    axL.set_xlabel("Insomnia liability SD per SD exposure", fontsize=8.5)
    axL.set_title("a   Live two-sample MR (FinnGen R13 + UKB Female)", loc="left", fontsize=9.5, fontweight="bold", color=NAVY)

    bf = mr["bio_fg"]
    axR.axhline(0, color="#CBD5E1", lw=0.8)
    axR.errorbar(bf["beta_exp"], bf["beta_out"], xerr=bf["se_exp"], yerr=bf["se_out"], fmt="o", ms=3, color=SLATE, ecolor="#CBD5E1", elinewidth=0.5, alpha=0.8)
    xs = np.linspace(0, bf["beta_exp"].max() * 1.05, 60)
    u_bio = mr["univ"][(mr["univ"]["exposure"] == "Bioavailable T (F)") & (mr["univ"]["outcome"] == "FinnGen R13 F5_INSOMNIA")]
    for m_nm, col, ls in [("IVW", RED, "-"), ("Weighted median", BLUE, "--"), ("MR-Egger", TEAL, ":")]:
        rm = u_bio[u_bio["method"] == m_nm].iloc[0]
        axR.plot(xs, rm["beta"] * xs, color=col, ls=ls, lw=1.5, label=f"{m_nm} (OR={rm['OR']:.3f}, P={rm['pval']:.3g})")
    axR.set_xlabel("SNP effect on bioavailable testosterone (SD)", fontsize=8.5)
    axR.set_ylabel("SNP effect on FinnGen R13 insomnia (log-OR)", fontsize=8.5)
    axR.set_title(f"b   Bioavailable T -> FinnGen R13 (K = {len(bf)})", loc="left", fontsize=9.5, fontweight="bold", color=NAVY)
    axR.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig5_mr_reproduced.{ext}"
        fig.savefig(p, dpi=300, facecolor="white")
        if ext == "png": saved.append(p)
    plt.close(fig)

    # Figure 6 (Reproduced Ovary + Adrenal ZR Live MixedLM + Brain AR)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), facecolor="white")
    rng = np.random.default_rng(42)
    for ax, pb, lm, genes, title in [
        (axes[0], sc["ov_pb"], sc["ov_lm"], ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2"], "a   Ovary theca interna (live MixedLM)"),
        (axes[1], sc["adr_zr_pb"], sc["adr_zr_lm"], ["STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1"], "b   11F adrenal ZR (live MixedLM)"),
    ]:
        lm_m = lm.set_index("gene")
        for xi, g in enumerate(genes):
            sg = pb[pb["gene"] == g]
            for grp_lbl, off, col in [("<50", -0.17, TEAL), (">=50", +0.17, RED)]:
                vals = sg[sg["menopause"] == grp_lbl]["mean_expr"].values
                if len(vals):
                    ax.scatter(xi + off + rng.uniform(-0.04, 0.04, len(vals)), vals, s=22, fc=col, ec=NAVY, lw=0.5, zorder=3)
                    ax.plot([xi + off - 0.1, xi + off + 0.1], [np.median(vals)] * 2, color=NAVY, lw=1.6, zorder=4)
            pv = lm_m.loc[g, "p_adj"] if "Ovary" in title else lm_m.loc[g, "p_value"]
            st = "***" if pv < 1e-3 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
            ax.text(xi, sg["mean_expr"].max() + 0.15, st, ha="center", va="bottom", fontsize=8, fontweight="bold", color=RED if st != "ns" else SLATE)
        ax.set_xticks(range(len(genes)), genes, fontsize=8)
        ax.set_ylabel("Donor mean expression", fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    bt = sc["brain_top"].head(10).iloc[::-1]
    lbls = [s.split("____")[-1].replace("neuron_excitatory_", "Exc. ").replace("neuron_inhibitory_", "Inh. ").replace("_", " ")[:34] for s in bt["Celltype_unique"]]
    cols = [TEAL if t == "Hypothalamus" else BLUE for t in bt["tissue"]]
    axes[2].barh(range(len(bt)), bt["Strength"], color=cols, edgecolor=NAVY, lw=0.6)
    axes[2].set_yticks(range(len(bt)), lbls, fontsize=7.0)
    axes[2].set_xlabel("Normalised AR receiving strength", fontsize=8.5)
    axes[2].set_title("c   Female brain AR+ neurons (HCA)", loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig6_single_cell_reproduced.{ext}"
        fig.savefig(p, dpi=300, facecolor="white")
        if ext == "png": saved.append(p)
    plt.close(fig)

    # Figure 7 (Reproduced AlphaGenome 2 Enrichment + Top Targets)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.2, 4.2), facecolor="white", gridspec_kw={"width_ratios": [0.7, 1.3]})
    axA.bar(["Testosterone\nGWAS", "Insomnia\nGWAS"], [100 * ag["t_adr"] / ag["t_n"], 100 * ag["i_adr"] / ag["i_n"]], color=[RED, BLUE], edgecolor=NAVY, lw=0.8, width=0.52)
    axA.set_ylabel("Variants peaking in adrenal cortex (%)", fontsize=8.5)
    axA.set_title(f"a   Adrenal enrichment (OR={ag['or']:.1f}, P={ag['p']:.3f})", loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    top_ag = ag["peaks"].head(14).iloc[::-1]
    c_ag = [AMBER if g == "VDR" else (RED if t == "AdrenalGland" else TEAL) for g, t in zip(top_ag["nominated_gene"], top_ag["tissue"])]
    axB.barh(range(len(top_ag)), top_ag["raw_score"], color=c_ag, edgecolor=NAVY, lw=0.6)
    axB.axvline(0, color=NAVY, lw=0.7)
    axB.set_yticks(range(len(top_ag)), [f"{r['nominated_gene']} ({r['rsid']})" for _, r in top_ag.iterrows()], fontsize=7.5)
    axB.set_xlabel("Cell-conditioned AlphaGenome 2 log fold change", fontsize=8.5)
    axB.set_title("b   Top nominated regulatory targets (33 female pools)", loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig7_alphagenome_reproduced.{ext}"
        fig.savefig(p, dpi=300, facecolor="white")
        if ext == "png": saved.append(p)
    plt.close(fig)

    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description="1-click zero-cache reproduction of sleepMenopause analyses.")
    ap.add_argument("--out", default="outputs", help="Output directory (freshly generated every run)")
    ap.add_argument("--clump-r2", type=float, default=0.01, help="LD clumping threshold (0.01 or 0.001; default: 0.01)")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("sleepMenopause — 1-Click Zero-Cache Live Reproduction")
    print(f"Inputs : {DATA_DIR}")
    print(f"Outputs: {out_dir}")
    print("=" * 72)

    mr = run_stage1_mr(tables_dir, clump_r2=args.clump_r2)
    sc = run_stage2_single_cell(tables_dir)
    ag = run_stage3_alphagenome(tables_dir)
    figs = generate_figures(out_dir, mr, sc, ag)

    manifest = {
        "zero_cache": True,
        "clump_r2": args.clump_r2,
        "tables": sorted(p.name for p in tables_dir.glob("*.tsv")),
        "figures": [p.name for p in figs],
    }
    (out_dir / "reproduction_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE! Reproduced {len(manifest['tables'])} TSV tables and {len(figs)} PDF/PNG figures into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
