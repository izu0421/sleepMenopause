#!/usr/bin/env python3
"""
FinnGen R13 Companion Analysis Suite (UKB Female Exposures -> FinnGen R13 Insomnia only):
  1. Bivariate LDSC (r_g and cross-trait intercept gcov_int) across UK Biobank
     female exposures (BioT, Total T, SHBG, BMI) vs FinnGen R13 F5_INSOMNIA and
     all UKB exposure-exposure pairs (for covariance-aware MVMR F_SW and Q_A).
     Self-contained: reads GWAS files directly with zero within-cohort UKB insomnia
     or MRlap dependency.
  2. MVMR-IVW on FinnGen R13 (BioT/TotalT + SHBG +/- BMI) with covariance-aware
     Sanderson-Windmeijer conditional F-statistics (F_SW) and Q_A.
  3. Exact coloc.abf (Giambartolomei 2014 / Wallace coloc v5, allele-aware at
     multi-allelic sites) across +/-250 kb windows around all Female BioT and
     Total T instruments (r2 < 0.01) against FinnGen R13 F5_INSOMNIA.

Outputs -> remade_figures/data_cache/mr_r13_{ldsc,mvmr,coloc}.tsv
"""
import os
import glob
import gzip
import math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
MR_DATA = os.environ.get("MR_DATA_DIR", os.path.join(BASE, "mr_reproduction/data"))
RAW_DIR = os.environ.get("MR_RAW_DIR", "./data/mr_raw")
CACHE_DIR = os.environ.get("MR_R13_CACHE_DIR", "./cache/mr_r13")
OUT_DIR = os.path.join(BASE, "remade_figures/data_cache")
os.makedirs(OUT_DIR, exist_ok=True)

PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}

EXP_GWAS = {
    "BioT":   ("ruth",  os.path.join(MR_DATA, "gwascat/GCST90012102_buildGRCh37.tsv.gz"), 188507.0, "Bioavailable T (F)"),
    "TotalT": ("ruth",  os.path.join(MR_DATA, "gwascat/GCST90012112_buildGRCh37.tsv.gz"), 230454.0, "Total T (F)"),
    "SHBG":   ("ruth",  os.path.join(RAW_DIR, "GCST90012107_shbg_female_GRCh37.tsv.gz"),  189473.0, "SHBG (F)"),
    "BMI":    ("neale", os.path.join(RAW_DIR, "neale_21001_bmi_female.tsv.bgz"),          193570.0, "BMI (F)"),
}


# =============================================================================
# 1. SELF-CONTAINED BIVARIATE LDSC (EXPOSURE-OUTCOME & EXPOSURE-EXPOSURE)
# =============================================================================
def load_hm3_panel():
    ld_dir = os.path.join(RAW_DIR, "eur_w_ld_chr")
    hm3 = pd.read_csv(os.path.join(ld_dir, "w_hm3.snplist"), sep=r"\s+")
    hm3["A1"] = hm3["A1"].str.upper()
    hm3["A2"] = hm3["A2"].str.upper()
    is_pal = [((a1, a2) in PALINDROMES) for a1, a2 in zip(hm3["A1"], hm3["A2"])]
    hm3 = hm3.loc[~np.array(is_pal)].copy()
    ld_parts = []
    M_total = 0.0
    for c in range(1, 23):
        ld_parts.append(pd.read_csv(os.path.join(ld_dir, f"{c}.l2.ldscore.gz"), sep="\t",
                                    usecols=["CHR", "SNP", "BP", "MAF", "L2"]))
        with open(os.path.join(ld_dir, f"{c}.l2.M_5_50")) as f:
            M_total += float(f.read().strip())
    panel = pd.concat(ld_parts, ignore_index=True).merge(hm3, on="SNP", how="inner")
    mhc = (panel["CHR"] == 6) & (panel["BP"] >= 25_000_000) & (panel["BP"] <= 34_000_000)
    panel = panel.loc[~mhc & (panel["MAF"] > 0.01)].sort_values(["CHR", "BP"]).reset_index(drop=True)
    return panel, M_total


def extract_hm3_z(kind, path, n_nom, panel, snp_to_idx, key_to_idx):
    n_snps = len(panel)
    z_arr = np.full(n_snps, np.nan, dtype=np.float64)
    n_arr = np.full(n_snps, np.nan, dtype=np.float64)
    a1_arr = panel["A1"].values
    a2_arr = panel["A2"].values

    with gzip.open(path, "rt", errors="replace") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        col = {h: i for i, h in enumerate(hdr)}
        if kind == "ruth":
            i_snp, i_ea, i_oa, i_b, i_se = (
                col["variant_id"], col["effect_allele"], col["other_allele"],
                col["beta"], col["standard_error"]
            )
            for line in f:
                p = line.rstrip("\n").split("\t")
                idx = snp_to_idx.get(p[i_snp])
                if idx is None:
                    continue
                try:
                    b = float(p[i_b]); se = float(p[i_se])
                except ValueError:
                    continue
                if not (se > 0.0 and math.isfinite(b) and math.isfinite(se)):
                    continue
                ea = p[i_ea].upper(); oa = p[i_oa].upper()
                if ea == a1_arr[idx] and oa == a2_arr[idx]:
                    z_arr[idx] = b / se; n_arr[idx] = n_nom
                elif ea == a2_arr[idx] and oa == a1_arr[idx]:
                    z_arr[idx] = -b / se; n_arr[idx] = n_nom
        elif kind == "neale":
            i_v, i_lc, i_n, i_b, i_se = (
                col["variant"], col["low_confidence_variant"],
                col["n_complete_samples"], col["beta"], col["se"]
            )
            for line in f:
                p = line.rstrip("\n").split("\t")
                if p[i_lc] != "false":
                    continue
                vp = p[i_v].split(":")
                if len(vp) != 4:
                    continue
                idx = key_to_idx.get(vp[0] + ":" + vp[1])
                if idx is None:
                    continue
                try:
                    b = float(p[i_b]); se = float(p[i_se]); nv = float(p[i_n])
                except ValueError:
                    continue
                if not (se > 0.0 and math.isfinite(b) and math.isfinite(se)):
                    continue
                oa = vp[2].upper(); ea = vp[3].upper()
                if ea == a1_arr[idx] and oa == a2_arr[idx]:
                    z_arr[idx] = b / se; n_arr[idx] = nv
                elif ea == a2_arr[idx] and oa == a1_arr[idx]:
                    z_arr[idx] = -b / se; n_arr[idx] = nv
        elif kind == "finngen":
            i_rs, i_ref, i_alt, i_b, i_se = (
                col["rsids"], col["ref"], col["alt"], col["beta"], col["sebeta"]
            )
            for line in f:
                p = line.rstrip("\n").split("\t")
                rs = p[i_rs]
                if not rs:
                    continue
                idx = snp_to_idx.get(rs)
                if idx is None and "," in rs:
                    for tok in rs.split(","):
                        idx = snp_to_idx.get(tok)
                        if idx is not None:
                            break
                if idx is None:
                    continue
                try:
                    b = float(p[i_b]); se = float(p[i_se])
                except ValueError:
                    continue
                if not (se > 0.0 and math.isfinite(b) and math.isfinite(se)):
                    continue
                ea = p[i_alt].upper(); oa = p[i_ref].upper()
                if ea == a1_arr[idx] and oa == a2_arr[idx]:
                    z_arr[idx] = b / se; n_arr[idx] = n_nom
                elif ea == a2_arr[idx] and oa == a1_arr[idx]:
                    z_arr[idx] = -b / se; n_arr[idx] = n_nom
    return z_arr, n_arr


def ldsc_bivar_arrays(z1, n1, z2, n2, l2, M_ref, n_blocks=200):
    keep = np.isfinite(z1) & np.isfinite(z2) & np.isfinite(n1) & np.isfinite(n2) & (l2 > 0)
    c1_max = max(80.0, 0.001 * float(np.nanmedian(n1[keep])))
    c2_max = max(80.0, 0.001 * float(np.nanmedian(n2[keep])))
    keep = keep & ((z1 ** 2) < c1_max) & ((z2 ** 2) < c2_max)
    z1, z2, l2, N1, N2 = z1[keep], z2[keep], np.maximum(l2[keep], 1.0), n1[keep], n2[keep]
    n_snps = len(z1)

    def wls_fit(y, x, w):
        sw = np.sum(w); sx = np.sum(w * x); sy = np.sum(w * y)
        sxx = np.sum(w * x * x); sxy = np.sum(w * x * y)
        det = sw * sxx - sx * sx
        return (sxx * sy - sx * sxy) / det, (sw * sxy - sx * sy) / det

    w_base = 1.0 / l2
    x1 = N1 * l2 / M_ref; x2 = N2 * l2 / M_ref; sN = np.sqrt(N1 * N2); x12 = sN * l2 / M_ref
    y1 = z1 ** 2; y2 = z2 ** 2; y12 = z1 * z2

    a1, b1 = wls_fit(y1, x1, w_base)
    w1 = 1.0 / (2.0 * np.maximum(a1 + max(0.001, b1) * x1, 1.0) ** 2 * l2)
    a1, b1 = wls_fit(y1, x1, w1)

    a2, b2 = wls_fit(y2, x2, w_base)
    w2 = 1.0 / (2.0 * np.maximum(a2 + max(0.001, b2) * x2, 1.0) ** 2 * l2)
    a2, b2 = wls_fit(y2, x2, w2)

    a12, b12 = wls_fit(y12, x12, w_base)
    v1 = np.maximum(a1 + max(0.001, b1) * x1, 1.0)
    v2 = np.maximum(a2 + max(0.001, b2) * x2, 1.0)
    for _ in range(3):
        v12 = a12 + b12 * x12
        w12 = 1.0 / (np.maximum(v1 * v2 + v12 ** 2, 1.0) * l2)
        a12, b12 = wls_fit(y12, x12, w12)

    rg = b12 / math.sqrt(max(b1 * b2, 1e-12)) if (b1 > 0 and b2 > 0) else np.nan
    edges = np.linspace(0, n_snps, n_blocks + 1, dtype=int)
    sw1, sx1, sy1, sxx1, sxy1 = np.sum(w1), np.sum(w1*x1), np.sum(w1*y1), np.sum(w1*x1*x1), np.sum(w1*x1*y1)
    sw2, sx2, sy2, sxx2, sxy2 = np.sum(w2), np.sum(w2*x2), np.sum(w2*y2), np.sum(w2*x2*x2), np.sum(w2*x2*y2)
    sw0, sx0, sy0, sxx0, sxy0 = np.sum(w12), np.sum(w12*x12), np.sum(w12*y12), np.sum(w12*x12*x12), np.sum(w12*x12*y12)
    jk_rg, jk_int = [], []
    for i in range(n_blocks):
        s, e = edges[i], edges[i+1]
        d1w, d1x, d1y, d1xx, d1xy = sw1-np.sum(w1[s:e]), sx1-np.sum(w1[s:e]*x1[s:e]), sy1-np.sum(w1[s:e]*y1[s:e]), sxx1-np.sum(w1[s:e]*x1[s:e]**2), sxy1-np.sum(w1[s:e]*x1[s:e]*y1[s:e])
        d2w, d2x, d2y, d2xx, d2xy = sw2-np.sum(w2[s:e]), sx2-np.sum(w2[s:e]*x2[s:e]), sy2-np.sum(w2[s:e]*y2[s:e]), sxx2-np.sum(w2[s:e]*x2[s:e]**2), sxy2-np.sum(w2[s:e]*x2[s:e]*y2[s:e])
        d0w, d0x, d0y, d0xx, d0xy = sw0-np.sum(w12[s:e]), sx0-np.sum(w12[s:e]*x12[s:e]), sy0-np.sum(w12[s:e]*y12[s:e]), sxx0-np.sum(w12[s:e]*x12[s:e]**2), sxy0-np.sum(w12[s:e]*x12[s:e]*y12[s:e])
        h1_j = (d1w * d1xy - d1x * d1y) / (d1w * d1xx - d1x * d1x)
        h2_j = (d2w * d2xy - d2x * d2y) / (d2w * d2xx - d2x * d2x)
        det0 = d0w * d0xx - d0x * d0x
        int_j = (d0xx * d0y - d0x * d0xy) / det0
        cov_j = (d0w * d0xy - d0x * d0y) / det0
        jk_int.append(int_j)
        if h1_j > 0 and h2_j > 0:
            jk_rg.append(cov_j / math.sqrt(h1_j * h2_j))
    jk_int = np.array(jk_int); jk_rg = np.array(jk_rg)
    se_int = math.sqrt((len(jk_int) - 1) / len(jk_int) * np.sum((jk_int - jk_int.mean()) ** 2))
    se_rg = math.sqrt((len(jk_rg) - 1) / len(jk_rg) * np.sum((jk_rg - jk_rg.mean()) ** 2)) if len(jk_rg) > 10 else np.nan
    return {
        "n_hm3_snps": n_snps, "h2_exp": b1, "h2_out": b2,
        "rg": rg, "rg_se": se_rg, "rg_p": float(2.0 * stats.norm.sf(abs(rg / se_rg))) if (np.isfinite(rg) and se_rg > 0) else np.nan,
        "gcov_int": a12, "gcov_int_se": se_int, "gcov_int_p": float(2.0 * stats.norm.sf(abs(a12 / se_int))) if se_int > 0 else np.nan,
    }


def run_ldsc_r13():
    print("[1/3] Running self-contained bivariate LDSC (UKB exposures vs FinnGen R13 + exposure-exposure covariance) ...")
    panel, M_ref = load_hm3_panel()
    l2 = panel["L2"].to_numpy(dtype=np.float64)
    snp_to_idx = {str(s): i for i, s in enumerate(panel["SNP"].values)}
    key_to_idx = {f"{c}:{bp}": i for i, (c, bp) in enumerate(zip(panel["CHR"].values, panel["BP"].values))}

    meta_fg = pd.read_csv(os.path.join(CACHE_DIR, "finngen_meta.tsv"), sep="\t").set_index("outcome")
    n_fg13 = float(meta_fg.loc["FinnGen R13 Insomnia", "N"])

    z_map, n_map = {}, {}
    for tag, (kind, path, n_nom, lbl) in EXP_GWAS.items():
        z, n = extract_hm3_z(kind, path, n_nom, panel, snp_to_idx, key_to_idx)
        z_map[tag], n_map[tag] = z, n
        print(f"  Aligned {lbl:20s}: {int(np.isfinite(z).sum()):,} HM3 SNPs")
    z_fg, n_fg = extract_hm3_z("finngen", os.path.join(RAW_DIR, "finngen_R13_F5_INSOMNIA.gz"), n_fg13, panel, snp_to_idx, key_to_idx)
    print(f"  Aligned FinnGen R13 Insomnia: {int(np.isfinite(z_fg).sum()):,} HM3 SNPs (M_ref={M_ref:.0f})")

    rows = []
    # Exposure vs FinnGen R13 Insomnia
    for tag in ["BioT", "TotalT", "SHBG", "BMI"]:
        res = ldsc_bivar_arrays(z_map[tag], n_map[tag], z_fg, n_fg, l2, M_ref)
        res.update({
            "pair_type": "exposure_outcome",
            "tag1": tag, "tag2": "FG_R13",
            "exposure": EXP_GWAS[tag][3], "outcome": "FinnGen R13 Insomnia",
        })
        rows.append(res)

    # Exposure-exposure LDSC intercepts (UK Biobank sample covariance for MVMR F_SW and Q_A)
    exp_tags = ["BioT", "TotalT", "SHBG", "BMI"]
    ee_cov = {}
    for i in range(len(exp_tags)):
        for j in range(i + 1, len(exp_tags)):
            t1, t2 = exp_tags[i], exp_tags[j]
            res = ldsc_bivar_arrays(z_map[t1], n_map[t1], z_map[t2], n_map[t2], l2, M_ref)
            res.update({
                "pair_type": "exposure_exposure",
                "tag1": t1, "tag2": t2,
                "exposure": EXP_GWAS[t1][3], "outcome": EXP_GWAS[t2][3],
            })
            rows.append(res)
            ee_cov[(t1, t2)] = ee_cov[(t2, t1)] = float(res["gcov_int"])

    ldf = pd.DataFrame(rows)
    ldf.to_csv(os.path.join(OUT_DIR, "mr_r13_ldsc.tsv"), sep="\t", index=False)
    print(ldf[["pair_type", "exposure", "outcome", "rg", "rg_se", "rg_p", "gcov_int", "gcov_int_se", "gcov_int_p"]].to_string(index=False))
    return ldf, ee_cov


# =============================================================================
# 2. COVARIANCE-AWARE MVMR ON FINNGEN R13 (SANDERSON-WINDMEIJER F_SW & Q_A)
# =============================================================================
def sw_conditional_F(X, S, R, k, n_iter=50):
    K, L = X.shape
    other = [m for m in range(L) if m != k]
    Xo, xk = X[:, other], X[:, k]
    w = 1.0 / (S[:, k] ** 2)
    delta = np.linalg.solve((Xo.T * w) @ Xo, (Xo.T * w) @ xk)
    for _ in range(n_iter):
        c = np.zeros(L); c[k] = 1.0; c[other] = -delta
        Sc = S * c[None, :]
        v = np.maximum(np.sum((Sc @ R) * Sc, axis=1), 1e-12)
        d_new = np.linalg.solve((Xo.T / v) @ Xo, (Xo.T / v) @ xk)
        if np.max(np.abs(d_new - delta)) < 1e-10:
            delta = d_new
            break
        delta = d_new
    c = np.zeros(L); c[k] = 1.0; c[other] = -delta
    Sc = S * c[None, :]
    v = np.maximum(np.sum((Sc @ R) * Sc, axis=1), 1e-12)
    return float(np.sum((xk - Xo @ delta) ** 2 / v) / (K - L + 1))


def run_mvmr_r13(ee_cov):
    print("\n[2/3] Running MVMR-IVW on FinnGen R13 F5_INSOMNIA (covariance-aware F_SW, Q_A) ...")
    models = {
        "BioT_SHBG":       ["BioT", "SHBG"],
        "BioT_BMI":        ["BioT", "BMI"],
        "BioT_SHBG_BMI":   ["BioT", "SHBG", "BMI"],
        "TotalT_SHBG":     ["TotalT", "SHBG"],
        "TotalT_SHBG_BMI": ["TotalT", "SHBG", "BMI"],
    }
    rows = []
    for mn, exps in models.items():
        df = pd.read_csv(os.path.join(CACHE_DIR, f"mvmr_r13_{mn}.tsv"), sep="\t")
        need = ["beta_FG_R13", "se_FG_R13"] + [f"beta_{e}" for e in exps] + [f"se_{e}" for e in exps]
        d = df.dropna(subset=need).copy()
        d = d[(d["se_FG_R13"] > 0)]
        for e in exps:
            d = d[d[f"se_{e}"] > 0]
        K, L = len(d), len(exps)
        if K <= L + 2:
            continue
        X = np.column_stack([d[f"beta_{e}"].to_numpy(dtype=float) for e in exps])
        S = np.column_stack([d[f"se_{e}"].to_numpy(dtype=float) for e in exps])
        y = d["beta_FG_R13"].to_numpy(dtype=float)
        sy = d["se_FG_R13"].to_numpy(dtype=float)
        w = 1.0 / (sy ** 2)

        R = np.eye(L)
        for a, ta in enumerate(exps):
            for b, tb in enumerate(exps):
                if a != b:
                    R[a, b] = ee_cov[(ta, tb)]

        XtWX = (X.T * w) @ X
        XtWy = (X.T * w) @ y
        beta_hat = np.linalg.solve(XtWX, XtWy)
        resid = y - X @ beta_hat
        Q_ivw = float(np.sum(w * (resid ** 2)))
        df_Q = K - L
        phi = max(1.0, Q_ivw / df_Q)
        se_hat = np.sqrt(np.diag(np.linalg.inv(XtWX) * phi))

        Sb = S * beta_hat[None, :]
        var_A = sy ** 2 + np.sum((Sb @ R) * Sb, axis=1)
        Q_A = float(np.sum(resid ** 2 / var_A))
        Q_A_p = float(stats.chi2.sf(Q_A, df_Q))

        f_sw = {ej: sw_conditional_F(X, S, R, j) for j, ej in enumerate(exps)}

        for j, ej in enumerate(exps):
            z = beta_hat[j] / se_hat[j]
            p = float(2.0 * stats.norm.sf(abs(z)))
            rows.append({
                "model": mn, "exposure": ej, "outcome": "FinnGen R13 Insomnia",
                "K": K, "b": beta_hat[j], "se": se_hat[j],
                "OR": math.exp(beta_hat[j]),
                "OR_lo": math.exp(beta_hat[j] - 1.96 * se_hat[j]),
                "OR_hi": math.exp(beta_hat[j] + 1.96 * se_hat[j]),
                "pval": p, "F_SW": f_sw[ej],
                "Q_ivw": Q_ivw, "Q_ivw_pval": float(stats.chi2.sf(Q_ivw, df_Q)),
                "Q_A": Q_A, "Q_pval": Q_A_p,
                "rho_exposures": ";".join(f"{R[a, b]:.3f}" for a in range(L) for b in range(a + 1, L)),
            })

    mdf = pd.DataFrame(rows)
    mdf.to_csv(os.path.join(OUT_DIR, "mr_r13_mvmr.tsv"), sep="\t", index=False)
    print(mdf[["model", "exposure", "K", "OR", "OR_lo", "OR_hi", "pval", "F_SW", "Q_pval"]].to_string(index=False))
    return mdf


# =============================================================================
# 3. EXACT coloc.abf (Giambartolomei et al. 2014 / coloc v5.x)
# =============================================================================
def log_diff(a, b):
    if a <= b:
        return -np.inf
    return a + np.log1p(-np.exp(b - a))


def approx_bf_estimates(beta, varbeta, sd_prior):
    W = sd_prior ** 2
    r = W / (W + varbeta)
    z = beta / np.sqrt(varbeta)
    return 0.5 * (np.log(1.0 - r) + r * (z ** 2))


def coloc_abf_exact(b1, v1, b2, v2, snps, p1=1e-4, p2=1e-4, p12=1e-5,
                    sd_prior1=0.15, sd_prior2=0.20):
    l1 = approx_bf_estimates(b1, v1, sd_prior1)
    l2 = approx_bf_estimates(b2, v2, sd_prior2)
    lsum = l1 + l2
    lH0 = 0.0
    lH1 = math.log(p1) + float(logsumexp(l1))
    lH2 = math.log(p2) + float(logsumexp(l2))
    lH3 = math.log(p1) + math.log(p2) + log_diff(float(logsumexp(l1) + logsumexp(l2)), float(logsumexp(lsum)))
    lH4 = math.log(p12) + float(logsumexp(lsum))
    all_l = np.array([lH0, lH1, lH2, lH3, lH4])
    pp = np.exp(all_l - logsumexp(all_l))
    snp_pp_h4 = np.exp(lsum - logsumexp(lsum))
    top_idx = int(np.argmax(snp_pp_h4))
    return {
        "nsnps": len(snps),
        "PP.H0": pp[0], "PP.H1": pp[1], "PP.H2": pp[2], "PP.H3": pp[3], "PP.H4": pp[4],
        "top_snp_H4": str(snps[top_idx]),
        "top_snp_PP_H4": float(snp_pp_h4[top_idx]),
    }


def run_coloc_suite():
    print("\n[3/3] Running exact allele-matched coloc.abf across +/-250 kb instrument windows (FinnGen R13) ...")
    fg = pd.read_csv(os.path.join(CACHE_DIR, "coloc_out_FG_R13.tsv.gz"), sep="\t").set_index("SNP")
    ag_path = os.path.join(BASE, "alphagenome_variant_gene_celltype/variant_gene_celltype_contextualised.csv")
    ag_map = {}
    if os.path.exists(ag_path):
        ag = pd.read_csv(ag_path)
        if "rsid" in ag.columns and "gene" in ag.columns:
            ag_map = ag.groupby("rsid")["gene"].apply(lambda s: ",".join(sorted(set(s.dropna().astype(str))))).to_dict()

    all_rows = []
    for exp_label, tag in [("Bioavailable T (F)", "BioT_F"), ("Total T (F)", "TotalT_F")]:
        exp_df = pd.read_csv(os.path.join(CACHE_DIR, f"coloc_exp_{tag}.tsv.gz"), sep="\t")
        exp_df["lead_chr"] = exp_df["lead_chr"].astype(str)
        leads = exp_df[["lead", "lead_chr", "lead_pos"]].drop_duplicates().sort_values(["lead_chr", "lead_pos"])
        locus_id, prev_c, prev_p, loci = 0, None, -10**9, []
        for _, r in leads.iterrows():
            if r["lead_chr"] != prev_c or (r["lead_pos"] - prev_p) > 500_000:
                locus_id += 1
            loci.append(locus_id)
            prev_c, prev_p = r["lead_chr"], r["lead_pos"]
        leads["locus"] = loci
        locus_map = dict(zip(leads["lead"], leads["locus"]))

        for lead, grp in exp_df.groupby("lead", sort=False):
            m = grp.merge(fg, left_on="SNP", right_index=True, how="inner", suffixes=("", "_o")).reset_index(drop=True)
            if len(m) < 5:
                continue
            same = (m["effect_allele"] == m["effect_allele_o"]) & (m["other_allele"] == m["other_allele_o"])
            flip = (m["effect_allele"] == m["other_allele_o"]) & (m["other_allele"] == m["effect_allele_o"])
            m = m[same | flip].copy()
            m = m[~m["SNP"].duplicated()].reset_index(drop=True)
            if len(m) < 5:
                continue
            same = (m["effect_allele"] == m["effect_allele_o"]) & (m["other_allele"] == m["other_allele_o"])
            b1 = m["beta"].to_numpy(dtype=float)
            v1 = (m["se"].to_numpy(dtype=float)) ** 2
            b2 = np.where(same, m["beta_o"].to_numpy(dtype=float), -m["beta_o"].to_numpy(dtype=float))
            v2 = (m["se_o"].to_numpy(dtype=float)) ** 2
            ok = np.isfinite(b1) & np.isfinite(v1) & (v1 > 0) & np.isfinite(b2) & np.isfinite(v2) & (v2 > 0)
            if ok.sum() < 5:
                continue
            c = coloc_abf_exact(b1[ok], v1[ok], b2[ok], v2[ok], m["SNP"].to_numpy()[ok])
            h3, h4 = c["PP.H3"], c["PP.H4"]
            cond_ratio = h4 / (h3 + h4) if (h3 + h4) > 0 else np.nan
            conditional = bool(np.isfinite(cond_ratio) and cond_ratio > 0.8 and h3 < 0.2 and h4 < 0.2)
            cat = ("strong (H4>0.8)" if h4 > 0.8 else
                   "suggestive (H4>0.5)" if h4 > 0.5 else
                   "moderate (H4>0.3)" if h4 > 0.3 else
                   "conditional (H4/(H3+H4)>0.8)" if conditional else
                   "distinct (H3>0.5)" if h3 > 0.5 else "inconclusive")
            lead_row = grp.iloc[0]
            all_rows.append({
                "exposure": exp_label, "locus": locus_map[lead], "lead": lead,
                "chr": str(lead_row["lead_chr"]), "pos_grch37": int(lead_row["lead_pos"]),
                "nsnps": c["nsnps"], "H0": c["PP.H0"], "H1": c["PP.H1"], "H2": c["PP.H2"],
                "H3": h3, "H4": h4, "cond_ratio": cond_ratio, "conditional": conditional,
                "category": cat, "top_snp_H4": c["top_snp_H4"], "top_snp_PP_H4": c["top_snp_PP_H4"],
                "ag2_genes": ag_map.get(lead, ag_map.get(c["top_snp_H4"], "")),
                "min_fg_p": float(m["pval_o"].to_numpy(dtype=float)[ok].min()),
            })

    cdf = pd.DataFrame(all_rows).sort_values(["exposure", "H4"], ascending=[True, False])
    cdf.to_csv(os.path.join(OUT_DIR, "mr_r13_coloc.tsv"), sep="\t", index=False)
    for exp_label, g in cdf.groupby("exposure"):
        print(f"  COLOC {exp_label}: windows={len(g)} | H4>0.8: {(g['H4']>0.8).sum()} | "
              f"H4>0.5: {(g['H4']>0.5).sum()} | H4>0.3: {(g['H4']>0.3).sum()}")
        hits = g[(g["H4"] > 0.3) | (g["H3"] > 0.5)]
        if len(hits):
            print(hits[["lead", "chr", "pos_grch37", "nsnps", "H3", "H4", "category", "top_snp_H4"]].to_string(index=False))
    return cdf


if __name__ == "__main__":
    _, ee_cov = run_ldsc_r13()
    run_mvmr_r13(ee_cov)
    run_coloc_suite()
    print("\nAll FinnGen R13 LDSC, MVMR, and coloc outputs saved!")
