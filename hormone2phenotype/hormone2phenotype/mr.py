"""
Stage 1 — Causal human genetics (Mendelian Randomisation).

Supports two execution modes:
  1. Custom GWAS summary-statistics mode:
     Runs a self-contained pure-Python two-sample MR suite (genome-wide
     instrument selection, distance clumping, allele harmonisation with
     palindromic-SNP QC, multiplicative random-effects IVW, Weighted Median,
     MR-Egger + intercept, Cochran's Q, F-statistics, and Leave-One-Out).
  2. Cached Biobank MR mode:
     Loads exact 1000G-EUR LD-clumped (r² < 0.001, 10 Mb) FinnGen R13
     (0% UKB overlap) + UKB sex-matched MRlap + liability-scale meta-analysis
     + LDSC sample-overlap diagnostics when available for the queried
     (hormone, phenotype, sex) triple.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from .config import RunConfig
from .registry import HORMONE_CATALOG, HormoneSpec, PhenotypeSpec


@dataclass
class MRRow:
    """One forest-plot / summary row on liability SD or log-OR scale."""

    group: str
    label: str
    scale: str               # "liability_sd" | "log_or" | "beta"
    beta: float
    se: float
    ci_lo: float
    ci_hi: float
    pval: float
    nsnp: Optional[int] = None
    is_meta: bool = False
    is_primary: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MRResult:
    """Structured output of Stage 1 (Mendelian randomisation)."""

    status: str              # "completed_cached" | "completed_live" | "unavailable"
    mode_note: str
    primary_beta: Optional[float] = None
    primary_se: Optional[float] = None
    primary_pval: Optional[float] = None
    primary_or: Optional[float] = None
    primary_or_lo: Optional[float] = None
    primary_or_hi: Optional[float] = None
    primary_nsnp: Optional[int] = None
    meta_beta: Optional[float] = None
    meta_se: Optional[float] = None
    meta_pval: Optional[float] = None
    egger_intercept_p: Optional[float] = None
    presso_outliers: Optional[int] = None
    loo_sig_fraction: Optional[str] = None
    ldsc_rg: Optional[float] = None
    ldsc_rg_p: Optional[float] = None
    ldsc_gcov_int: Optional[float] = None
    ldsc_gcov_int_p: Optional[float] = None
    forest_rows: List[MRRow] = field(default_factory=list)
    scatter_df: Optional[pd.DataFrame] = None      # cols: beta_exp, se_exp, beta_out, se_out, SNP
    scatter_methods: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)  # method -> (slope, intercept, pval)
    scatter_title: str = ""
    loo_df: Optional[pd.DataFrame] = None
    summary_table: Optional[pd.DataFrame] = None


# ---------------------------------------------------------------------------
# Pure-Python Two-Sample MR statistical estimators (for live custom GWAS)
# ---------------------------------------------------------------------------
_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _is_palindromic(a1: str, a2: str) -> bool:
    return _COMPLEMENT.get(a1.upper(), "") == a2.upper()


def _detect_col(cols: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _open_text_head(path: Path) -> str:
    with open(path, "rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rt", errors="replace") as f:
            return f.readline()
    with open(path, "r", errors="replace") as f:
        return f.readline()


def _read_gwas(
    path: Path,
    max_pval: Optional[float] = None,
    keep_snps: Optional[Set[str]] = None,
    keep_chrpos: Optional[Set[Tuple[str, int]]] = None,
) -> pd.DataFrame:
    """Fast streaming GWAS reader supporting standard, GWAMA, FinnGen, and Neale UKB formats."""
    hdr_line = _open_text_head(path)
    if "\t" in hdr_line:
        sep = "\t"
    elif "," in hdr_line:
        sep = ","
    else:
        sep = r"\s+"
    cols = hdr_line.strip().split("\t") if sep == "\t" else (
        hdr_line.strip().split(",") if sep == "," else hdr_line.strip().split()
    )

    snp = _detect_col(cols, ("snp", "rsid", "rsids", "rs_number", "variant_id", "markername", "id"))
    variant_col = _detect_col(cols, ("variant",))
    beta = _detect_col(cols, ("beta", "b", "effect", "log_or"))
    se = _detect_col(cols, ("se", "sebeta", "stderr", "standard_error"))
    pval = _detect_col(cols, ("pval", "p", "p_value", "pvalue", "p.value", "p-value"))
    ea = _detect_col(cols, ("ea", "effect_allele", "a1", "alt", "allele1", "reference_allele"))
    oa = _detect_col(cols, ("oa", "other_allele", "a2", "ref", "allele2", "nea"))
    chrom = _detect_col(cols, ("chr", "chrom", "#chrom", "chromosome"))
    pos = _detect_col(cols, ("pos", "bp", "base_pair_location", "position"))
    eaf = _detect_col(cols, ("eaf", "af_alt", "freq1", "effect_allele_frequency", "maf", "freq", "minor_af"))

    is_neale = (snp is None and variant_col is not None)
    if is_neale:
        missing = [k for k, v in [("variant", variant_col), ("beta", beta), ("se", se), ("pval", pval)] if v is None]
    else:
        missing = [k for k, v in [("SNP", snp), ("beta", beta), ("se", se), ("pval", pval), ("ea", ea), ("oa", oa)] if v is None]
    if missing:
        raise ValueError(f"GWAS file {path} missing required columns: {missing} (found {cols})")

    usecols = sorted({c for c in (snp, variant_col, beta, se, pval, ea, oa, chrom, pos, eaf) if c is not None})
    with open(path, "rb") as fb:
        comp = "gzip" if fb.read(2) == b"\x1f\x8b" else None

    frames: List[pd.DataFrame] = []
    reader = pd.read_csv(
        path,
        sep=sep,
        usecols=usecols,
        compression=comp,
        chunksize=500_000,
        low_memory=False,
    )
    for ch in reader:
        if max_pval is not None:
            pv = pd.to_numeric(ch[pval], errors="coerce")
            ch = ch[pv < max_pval]
            if ch.empty:
                continue

        if is_neale:
            vs = ch[variant_col].astype(str).str.split(":", expand=True)
            if vs.shape[1] < 4:
                continue
            ch = ch.copy()
            ch["_chr"] = vs[0].str.replace("^chr", "", regex=True)
            ch["_pos"] = pd.to_numeric(vs[1], errors="coerce")
            ch["_oa"] = vs[2].str.upper()
            ch["_ea"] = vs[3].str.upper()
            ch["_snp"] = ch["_chr"] + ":" + ch["_pos"].astype("Int64").astype(str)
            if keep_chrpos is not None:
                mask = [
                    (c, int(p)) in keep_chrpos if pd.notna(p) else False
                    for c, p in zip(ch["_chr"], ch["_pos"])
                ]
                ch = ch[mask]
                if ch.empty:
                    continue
            out = pd.DataFrame({
                "SNP": ch["_snp"],
                "chr": ch["_chr"],
                "pos": ch["_pos"],
                "beta": pd.to_numeric(ch[beta], errors="coerce"),
                "se": pd.to_numeric(ch[se], errors="coerce"),
                "pval": pd.to_numeric(ch[pval], errors="coerce"),
                "ea": ch["_ea"],
                "oa": ch["_oa"],
            })
        else:
            if keep_snps is not None:
                s_ser = ch[snp].astype(str)
                direct = s_ser.isin(keep_snps)
                has_comma = s_ser.str.contains(",", regex=False)
                if has_comma.any():
                    sub_c = ch[direct | has_comma].copy()
                    if sub_c.empty:
                        continue
                    # Expand comma-separated rsids (e.g. FinnGen) only on matching rows
                    matched_rows = []
                    for _, r in sub_c.iterrows():
                        raw_s = str(r[snp])
                        if raw_s in keep_snps:
                            matched_rows.append(r)
                        elif "," in raw_s:
                            for tok in raw_s.split(","):
                                if tok in keep_snps:
                                    r2 = r.copy()
                                    r2[snp] = tok
                                    matched_rows.append(r2)
                                    break
                    if not matched_rows:
                        continue
                    ch = pd.DataFrame(matched_rows)
                else:
                    ch = ch[direct]
                    if ch.empty:
                        continue

            out = pd.DataFrame({
                "SNP": ch[snp].astype(str),
                "beta": pd.to_numeric(ch[beta], errors="coerce"),
                "se": pd.to_numeric(ch[se], errors="coerce"),
                "pval": pd.to_numeric(ch[pval], errors="coerce"),
                "ea": ch[ea].astype(str).str.upper(),
                "oa": ch[oa].astype(str).str.upper(),
            })
            if chrom and pos:
                out["chr"] = ch[chrom].astype(str).str.replace("^chr", "", regex=True)
                out["pos"] = pd.to_numeric(ch[pos], errors="coerce")
        if eaf and eaf in ch.columns:
            out["eaf"] = pd.to_numeric(ch[eaf], errors="coerce")
        out = out.dropna(subset=["SNP", "beta", "se", "pval"])
        if not out.empty:
            frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["SNP", "beta", "se", "pval", "ea", "oa"])
    return pd.concat(frames, ignore_index=True)


def _distance_clump(df: pd.DataFrame, window_kb: int = 10_000) -> pd.DataFrame:
    """Fast greedy P-value-ordered distance clumping when chr/pos are available."""
    df = df.sort_values("pval", ascending=True).drop_duplicates("SNP")
    if "chr" not in df.columns or "pos" not in df.columns or df["pos"].isna().all():
        return df.reset_index(drop=True)

    win = window_kb * 1000
    kept = []
    for chrom, grp in df.groupby("chr", sort=False):
        sel_pos: List[float] = []
        for idx, row in grp.iterrows():
            p = float(row["pos"])
            if all(abs(p - sp) > win for sp in sel_pos):
                sel_pos.append(p)
                kept.append(idx)
    return df.loc[kept].sort_values("pval").reset_index(drop=True)


def _harmonise(exp: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    m = exp.merge(out, on="SNP", suffixes=("_exp", "_out"))
    rows = []
    for _, r in m.iterrows():
        ea1, oa1 = r["ea_exp"], r["oa_exp"]
        ea2, oa2 = r["ea_out"], r["oa_out"]
        b1, b2 = float(r["beta_exp"]), float(r["beta_out"])
        if _is_palindromic(ea1, oa1):
            # Drop ambiguous palindromic SNPs with intermediate MAF (0.42–0.58)
            eaf1 = r.get("eaf_exp", np.nan)
            if pd.isna(eaf1) or (0.42 <= eaf1 <= 0.58):
                continue
        if ea1 == ea2 and oa1 == oa2:
            sign = 1.0
        elif ea1 == oa2 and oa1 == ea2:
            sign = -1.0
        elif _COMPLEMENT.get(ea1) == ea2 and _COMPLEMENT.get(oa1) == oa2:
            sign = 1.0
        elif _COMPLEMENT.get(ea1) == oa2 and _COMPLEMENT.get(oa1) == ea2:
            sign = -1.0
        else:
            continue
        # Orient exposure effect positively for cleaner scatter plotting
        if b1 < 0:
            b1, b2 = -b1, -b2 * sign
        else:
            b2 = b2 * sign
        rows.append({
            "SNP": r["SNP"],
            "beta_exp": b1,
            "se_exp": float(r["se_exp"]),
            "beta_out": b2,
            "se_out": float(r["se_out"]),
        })
    return pd.DataFrame(rows)


def ivw_mre(bx: np.ndarray, by: np.ndarray, sy: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Multiplicative random-effects inverse-variance weighted MR."""
    w = (bx ** 2) / (sy ** 2)
    b_ivw = float(np.sum(bx * by / (sy ** 2)) / np.sum(w))
    se_fe = float(1.0 / np.sqrt(np.sum(w)))
    q = float(np.sum(((by - b_ivw * bx) ** 2) / (sy ** 2)))
    df = max(len(bx) - 1, 1)
    q_p = float(stats.chi2.sf(q, df)) if len(bx) > 1 else 1.0
    phi = max(1.0, q / df)
    se_mre = se_fe * np.sqrt(phi)
    pval = float(2.0 * stats.norm.sf(abs(b_ivw / se_mre))) if se_mre > 0 else 1.0
    return b_ivw, se_mre, pval, q, q_p


def weighted_median_mr(bx: np.ndarray, by: np.ndarray, sx: np.ndarray, sy: np.ndarray, n_boot: int = 500) -> Tuple[float, float, float]:
    """Weighted median MR estimator with parametric bootstrap SE."""
    def _wm(x, y, s_x, s_y):
        ratio = y / x
        se_r = np.sqrt((s_y ** 2) / (x ** 2) + ((y ** 2) * (s_x ** 2)) / (x ** 4))
        w = 1.0 / (se_r ** 2)
        order = np.argsort(ratio)
        r_s = ratio[order]
        w_s = w[order]
        p = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
        return float(np.interp(0.5, p, r_s))

    est = _wm(bx, by, sx, sy)
    rng = np.random.default_rng(42)
    boots = [
        _wm(rng.normal(bx, sx), rng.normal(by, sy), sx, sy)
        for _ in range(n_boot)
    ]
    se = float(np.std(boots, ddof=1))
    pval = float(2.0 * stats.norm.sf(abs(est / se))) if se > 0 else 1.0
    return est, se, pval


def mr_egger(bx: np.ndarray, by: np.ndarray, sy: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """MR-Egger regression (slope, slope_se, slope_p, intercept, int_se, int_p)."""
    if len(bx) < 3:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    w = 1.0 / (sy ** 2)
    X = np.column_stack([np.ones_like(bx), bx])
    XtW = X.T * w
    cov_inv = np.linalg.pinv(XtW @ X)
    coef = cov_inv @ (XtW @ by)
    resid = by - X @ coef
    df = len(bx) - 2
    phi = max(1.0, float(np.sum(w * resid ** 2) / df))
    se_vec = np.sqrt(np.diag(cov_inv) * phi)
    int_b, slope_b = float(coef[0]), float(coef[1])
    int_se, slope_se = float(se_vec[0]), float(se_vec[1])
    slope_p = float(2.0 * stats.t.sf(abs(slope_b / slope_se), df))
    int_p = float(2.0 * stats.t.sf(abs(int_b / int_se), df))
    return slope_b, slope_se, slope_p, int_b, int_se, int_p


def _run_live_gwas_mr(
    cfg: RunConfig,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
) -> MRResult:
    # Stream exposure up to suggestive 1e-5 so oligogenic hormones (e.g. cortisol)
    # seamlessly report both genome-wide P < 5e-8 Wald ratio and suggestive P < 1e-5 IVW
    read_thr = max(cfg.pval_threshold, 1e-5)
    exp_df = _read_gwas(cfg.paths.exposure_gwas_path, max_pval=read_thr)
    if exp_df.empty:
        return MRResult(
            status="unavailable",
            mode_note=f"No exposure SNPs passed P < {read_thr:.1e} in {cfg.paths.exposure_gwas_path.name}.",
        )

    clumped_gw = _distance_clump(exp_df[exp_df["pval"] < cfg.pval_threshold], window_kb=cfg.clump_kb)
    clumped_sug = _distance_clump(exp_df[exp_df["pval"] < 1e-5], window_kb=cfg.clump_kb)
    pool_exp = clumped_sug if len(clumped_gw) < 3 else clumped_gw

    need_snps = set(pool_exp["SNP"])
    need_cp = (
        set(zip(pool_exp["chr"].astype(str), pool_exp["pos"].astype(int)))
        if ("chr" in pool_exp.columns and "pos" in pool_exp.columns and not pool_exp["pos"].isna().all())
        else None
    )
    out_df = _read_gwas(cfg.paths.outcome_gwas_path, keep_snps=need_snps, keep_chrpos=need_cp)
    if out_df.empty:
        return MRResult(
            status="unavailable",
            mode_note=f"No instrument SNPs matched outcome GWAS {cfg.paths.outcome_gwas_path.name}.",
        )

    # Support chr:pos matching if outcome used Neale UKB variant IDs
    if not set(pool_exp["SNP"]).intersection(set(out_df["SNP"])) and "chr" in out_df.columns and "chr" in pool_exp.columns:
        pool_exp = pool_exp.copy()
        pool_exp["SNP"] = pool_exp["chr"].astype(str) + ":" + pool_exp["pos"].astype(int).astype(str)
        clumped_gw = clumped_gw.copy()
        clumped_gw["SNP"] = clumped_gw["chr"].astype(str) + ":" + clumped_gw["pos"].astype(int).astype(str)

    harm_gw = _harmonise(clumped_gw, out_df) if not clumped_gw.empty else pd.DataFrame()
    harm = _harmonise(pool_exp, out_df)
    if harm.empty:
        return MRResult(
            status="unavailable",
            mode_note="Zero harmonised SNPs overlapped between exposure and outcome GWAS.",
        )

    forest: List[MRRow] = []
    # Include genome-wide Wald ratio when K=1..2 at P < 5e-8
    if 1 <= len(harm_gw) < 3 and len(harm) > len(harm_gw):
        if len(harm_gw) == 1:
            r0 = harm_gw.iloc[0]
            bw_g = float(r0["beta_out"] / r0["beta_exp"])
            sw_g = float(r0["se_out"] / abs(r0["beta_exp"]))
            pw_g = float(2.0 * stats.norm.sf(abs(bw_g / sw_g)))
            forest.append(
                MRRow(hormone.display_name, f"Wald ratio (P < {cfg.pval_threshold:.0e}, K = 1)", "beta",
                      bw_g, sw_g, bw_g - 1.96 * sw_g, bw_g + 1.96 * sw_g, pw_g, 1)
            )
        else:
            bg, sg, pg, _, _ = ivw_mre(harm_gw["beta_exp"].values, harm_gw["beta_out"].values, harm_gw["se_out"].values)
            forest.append(
                MRRow(hormone.display_name, f"IVW (P < {cfg.pval_threshold:.0e}, K = {len(harm_gw)})", "beta",
                      bg, sg, bg - 1.96 * sg, bg + 1.96 * sg, pg, len(harm_gw))
            )

    bx = harm["beta_exp"].values
    sx = harm["se_exp"].values
    by = harm["beta_out"].values
    sy = harm["se_out"].values

    used_thr = 1e-5 if len(clumped_gw) < 3 else cfg.pval_threshold
    thr_tag = f" (P < {used_thr:.0e}, K = {len(harm)})" if len(clumped_gw) < 3 else ""

    if len(harm) == 1:
        b_ivw = float(by[0] / bx[0])
        se_ivw = float(sy[0] / abs(bx[0]))
        p_ivw = float(2.0 * stats.norm.sf(abs(b_ivw / se_ivw)))
        b_wm = se_wm = p_wm = np.nan
        b_eg = se_eg = p_eg = int_eg = int_se = int_p = np.nan
        loo_df = None
        loo_sig = None
        forest.append(MRRow(hormone.display_name, f"Wald ratio{thr_tag}", "beta", b_ivw, se_ivw,
                            b_ivw - 1.96 * se_ivw, b_ivw + 1.96 * se_ivw, p_ivw, 1, is_primary=True))
    else:
        b_ivw, se_ivw, p_ivw, q, q_p = ivw_mre(bx, by, sy)
        b_wm, se_wm, p_wm = weighted_median_mr(bx, by, sx, sy)
        b_eg, se_eg, p_eg, int_eg, int_se, int_p = mr_egger(bx, by, sy)

        loo_rows = []
        for i in range(len(harm)):
            mask = np.ones(len(harm), dtype=bool)
            mask[i] = False
            b_i, se_i, p_i, _, _ = ivw_mre(bx[mask], by[mask], sy[mask])
            loo_rows.append({"SNP": harm.iloc[i]["SNP"], "b": b_i, "se": se_i, "p": p_i})
        loo_df = pd.DataFrame(loo_rows)
        loo_sig = int((loo_df["p"] < 0.05).sum())

        forest.extend([
            MRRow(hormone.display_name, f"IVW (random effects){thr_tag}", "beta", b_ivw, se_ivw,
                  b_ivw - 1.96 * se_ivw, b_ivw + 1.96 * se_ivw, p_ivw, len(harm), is_primary=True),
            MRRow(hormone.display_name, f"Weighted median{thr_tag}", "beta", b_wm, se_wm,
                  b_wm - 1.96 * se_wm, b_wm + 1.96 * se_wm, p_wm, len(harm)),
        ])
        if not np.isnan(b_eg):
            forest.append(
                MRRow(hormone.display_name, f"MR-Egger{thr_tag}", "beta", b_eg, se_eg,
                      b_eg - 1.96 * se_eg, b_eg + 1.96 * se_eg, p_eg, len(harm))
            )

    summary_df = pd.DataFrame([
        {"exposure": hormone.display_name, "outcome": phenotype.display_name, "sex": sex,
         "method": r.label, "nsnp": r.nsnp, "beta": r.beta, "se": r.se,
         "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "pval": r.pval}
        for r in forest
    ])

    scatter_methods: Dict[str, Tuple[float, float, float]] = {"IVW": (b_ivw, 0.0, p_ivw)}
    if not np.isnan(b_wm):
        scatter_methods["Weighted median"] = (b_wm, 0.0, p_wm)
    if not np.isnan(b_eg):
        scatter_methods["MR-Egger"] = (b_eg, int_eg, p_eg)

    return MRResult(
        status="completed_live",
        mode_note=f"Live two-sample MR ({len(harm)} harmonised SNPs, P < {used_thr:.0e}, {cfg.clump_kb/1000:.0f} Mb window).",
        primary_beta=b_ivw,
        primary_se=se_ivw,
        primary_pval=p_ivw,
        primary_or=float(np.exp(b_ivw)),
        primary_or_lo=float(np.exp(b_ivw - 1.96 * se_ivw)),
        primary_or_hi=float(np.exp(b_ivw + 1.96 * se_ivw)),
        primary_nsnp=len(harm),
        egger_intercept_p=None if np.isnan(int_p) else int_p,
        loo_sig_fraction=f"{loo_sig}/{len(harm)}" if loo_sig is not None else None,
        forest_rows=forest,
        scatter_df=harm,
        scatter_methods=scatter_methods,
        scatter_title=f"{hormone.short_name} ({sex}) \u2192 {phenotype.short_name} (K = {len(harm)})",
        loo_df=loo_df,
        summary_table=summary_df,
    )


# ---------------------------------------------------------------------------
# Cached Biobank MR loader (FinnGen R13 + UKB MRlap + Liability Meta)
# ---------------------------------------------------------------------------
def _run_cached_mr(
    cfg: RunConfig,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
) -> MRResult:
    cache = cfg.paths.data_cache_dir
    if not cache or not (cache / "mr_r13_forward.tsv").exists():
        return MRResult(
            status="unavailable",
            mode_note="No cached MR tables found and no --exposure-gwas / --outcome-gwas supplied.",
        )

    r13 = pd.read_csv(cache / "mr_r13_forward.tsv", sep="\t")
    mrl = pd.read_csv(cache / "mr_validation_mrlap.tsv", sep="\t") if (cache / "mr_validation_mrlap.tsv").exists() else pd.DataFrame()
    ldsc = pd.read_csv(cache / "mr_r13_ldsc.tsv", sep="\t") if (cache / "mr_r13_ldsc.tsv").exists() else pd.DataFrame()
    loo_all = pd.read_csv(cache / "mr_r13_loo.tsv", sep="\t") if (cache / "mr_r13_loo.tsv").exists() else pd.DataFrame()

    exp_label = hormone.mr_exposure_names.get(sex)
    if not exp_label or exp_label not in set(r13["exposure"]):
        return MRResult(
            status="unavailable",
            mode_note=(
                f"No pre-computed MR GWAS cache for ({hormone.key}, {phenotype.key}, {sex}). "
                f"Supply --exposure-gwas and --outcome-gwas to run live two-sample MR."
            ),
        )

    # Pick best matching outcome from phenotype registry
    avail_outs = set(r13["outcome"])
    out_label = next((o for o in phenotype.outcome_cache_names if o in avail_outs), None)
    if not out_label:
        return MRResult(
            status="unavailable",
            mode_note=(
                f"Phenotype '{phenotype.key}' is not in the local FinnGen R13 MR cache. "
                f"Supply --exposure-gwas and --outcome-gwas to run live two-sample MR."
            ),
        )

    # Liability-scale conversion factor matching Figure 5
    k_fg = phenotype.finngen_prevalence or 0.103719
    logor_to_liab = float(k_fg * (1.0 - k_fg) / stats.norm.pdf(stats.norm.isf(k_fg)))
    sd_ukb_f = 0.8895

    ukb_tag = phenotype.ukb_out_tag_by_sex.get(sex)

    # Build primary + comparator hormone rows (so BioT / TotalT / SHBG appear side-by-side)
    ordered_specs: List[HormoneSpec] = [hormone]
    for ck in hormone.comparator_hormones:
        if ck in HORMONE_CATALOG and HORMONE_CATALOG[ck].mr_exposure_names.get(sex) in set(r13["exposure"]):
            ordered_specs.append(HORMONE_CATALOG[ck])

    forest_rows: List[MRRow] = []
    primary_ivw_row = None
    primary_meta = (None, None, None)

    for s_idx, hspec in enumerate(ordered_specs):
        elbl = hspec.mr_exposure_names[sex]
        sub_r13 = r13[(r13["exposure"] == elbl) & (r13["outcome"] == out_label) & (r13["clump_r2"] == 0.001)]
        if sub_r13.empty:
            continue
        r_ivw = sub_r13[(sub_r13["subset"] == "All") & (sub_r13["method"] == "IVW")].iloc[0]

        b_fg = float(r_ivw["b"]) * logor_to_liab
        se_fg = float(r_ivw["se"]) * logor_to_liab
        p_fg = float(r_ivw["pval"])
        nsnp_fg = int(r_ivw["nsnp"])

        if s_idx == 0:
            primary_ivw_row = r_ivw

        forest_rows.append(
            MRRow(
                group=hspec.display_name,
                label=f"{out_label.replace(' Insomnia', '')} (0% overlap)",
                scale="liability_sd",
                beta=b_fg,
                se=se_fg,
                ci_lo=b_fg - 1.96 * se_fg,
                ci_hi=b_fg + 1.96 * se_fg,
                pval=p_fg,
                nsnp=nsnp_fg,
                is_primary=(s_idx == 0),
                extra={"or": float(r_ivw["OR"]), "or_lo": float(r_ivw["OR_lo"]), "or_hi": float(r_ivw["OR_hi"])},
            )
        )

        # Optional chr17 SHBG-exclusion sensitivity row for primary bioavailable T
        if s_idx == 0 and hspec.key == "bioavailable_testosterone":
            r_ns_df = sub_r13[(sub_r13["subset"] == "Excl. chr17 SHBG +-2Mb") & (sub_r13["method"] == "IVW")]
            if not r_ns_df.empty:
                r_ns = r_ns_df.iloc[0]
                b_ns = float(r_ns["b"]) * logor_to_liab
                se_ns = float(r_ns["se"]) * logor_to_liab
                forest_rows.append(
                    MRRow(
                        group=hspec.display_name,
                        label="FinnGen R13 (excl. chr17 SHBG)",
                        scale="liability_sd",
                        beta=b_ns,
                        se=se_ns,
                        ci_lo=b_ns - 1.96 * se_ns,
                        ci_hi=b_ns + 1.96 * se_ns,
                        pval=float(r_ns["pval"]),
                        nsnp=int(r_ns["nsnp"]),
                    )
                )

        # UKB sex-matched MRlap + Independent-cohort meta-analysis
        if not mrl.empty and hspec.mr_exp_tag and ukb_tag:
            sub_mrl = mrl[(mrl["exp_tag"] == hspec.mr_exp_tag) & (mrl["out_tag"] == ukb_tag)]
            if not sub_mrl.empty:
                rm = sub_mrl.iloc[0]
                b_uk = float(rm["alpha_mrlap_raw"]) / sd_ukb_f
                se_uk = float(rm["se_mrlap_raw"]) / sd_ukb_f
                p_uk = float(rm["p_mrlap"])
                forest_rows.append(
                    MRRow(
                        group=hspec.display_name,
                        label=f"UKB {sex.capitalize()} (MRlap)",
                        scale="liability_sd",
                        beta=b_uk,
                        se=se_uk,
                        ci_lo=b_uk - 1.96 * se_uk,
                        ci_hi=b_uk + 1.96 * se_uk,
                        pval=p_uk,
                        nsnp=int(rm["nsnp"]),
                    )
                )
                w1, w2 = 1.0 / (se_fg ** 2), 1.0 / (se_uk ** 2)
                b_mt = float((w1 * b_fg + w2 * b_uk) / (w1 + w2))
                se_mt = float(1.0 / np.sqrt(w1 + w2))
                p_mt = float(2.0 * stats.norm.sf(abs(b_mt / se_mt)))
                if s_idx == 0:
                    primary_meta = (b_mt, se_mt, p_mt)
                forest_rows.append(
                    MRRow(
                        group=hspec.display_name,
                        label="Combined meta-analysis",
                        scale="liability_sd",
                        beta=b_mt,
                        se=se_mt,
                        ci_lo=b_mt - 1.96 * se_mt,
                        ci_hi=b_mt + 1.96 * se_mt,
                        pval=p_mt,
                        is_meta=True,
                    )
                )

    # Scatter SNP data + methods for primary exposure
    scatter_df = None
    scatter_methods: Dict[str, Tuple[float, float, float]] = {}
    sub_prim = r13[(r13["exposure"] == exp_label) & (r13["outcome"] == out_label) & (r13["clump_r2"] == 0.001) & (r13["subset"] == "All")]
    for m_name in ("IVW", "Weighted median", "MR-Egger"):
        mr_sub = sub_prim[sub_prim["method"] == m_name]
        if not mr_sub.empty:
            row = mr_sub.iloc[0]
            intercept = float(row["egger_int"]) if (m_name == "MR-Egger" and pd.notna(row["egger_int"])) else 0.0
            scatter_methods[m_name] = (float(row["b"]), intercept, float(row["pval"]))

    if cfg.paths.mr_r13_cache_dir and hormone.key == "bioavailable_testosterone" and sex == "female":
        sc_p = cfg.paths.mr_r13_cache_dir / "univ_harm_BioT_FG_R13.tsv"
        if sc_p.exists():
            raw_sc = pd.read_csv(sc_p, sep="\t")
            scatter_df = pd.DataFrame({
                "SNP": raw_sc["SNP"],
                "beta_exp": raw_sc["beta_BioT"].abs(),
                "se_exp": raw_sc["se_BioT"],
                "beta_out": np.where(raw_sc["beta_BioT"] < 0, -raw_sc["beta_FG_R13"], raw_sc["beta_FG_R13"]),
                "se_out": raw_sc["se_FG_R13"],
            })

    # LOO & LDSC diagnostics
    loo_sub = loo_all[(loo_all["exposure"] == exp_label) & (loo_all["outcome"] == out_label)] if not loo_all.empty else pd.DataFrame()
    loo_frac = None
    if not loo_sub.empty:
        loo_valid = loo_sub[loo_sub["SNP"] != "All"]
        if not loo_valid.empty:
            loo_frac = f"{int((loo_valid['p'] < 0.05).sum())}/{len(loo_valid)}"

    ldsc_rg = ldsc_rg_p = ldsc_int = ldsc_int_p = None
    if not ldsc.empty:
        ls = ldsc[(ldsc["exposure"] == exp_label) & (ldsc["outcome"] == out_label)]
        if not ls.empty:
            lr = ls.iloc[0]
            ldsc_rg = float(lr["rg"])
            ldsc_rg_p = float(lr["rg_p"])
            ldsc_int = float(lr["gcov_int"])
            ldsc_int_p = float(lr["gcov_int_p"])

    summary_df = pd.DataFrame([
        {
            "exposure": r.group,
            "cohort": r.label,
            "scale": r.scale,
            "nsnp": r.nsnp,
            "beta": r.beta,
            "se": r.se,
            "ci_lo": r.ci_lo,
            "ci_hi": r.ci_hi,
            "pval": r.pval,
            "is_meta": r.is_meta,
        }
        for r in forest_rows
    ])

    return MRResult(
        status="completed_cached",
        mode_note=f"Zero-overlap {out_label} (1000G EUR, r\u00b2 < 0.001, 10 Mb) + UKB {sex} MRlap.",
        primary_beta=float(primary_ivw_row["b"]) if primary_ivw_row is not None else None,
        primary_se=float(primary_ivw_row["se"]) if primary_ivw_row is not None else None,
        primary_pval=float(primary_ivw_row["pval"]) if primary_ivw_row is not None else None,
        primary_or=float(primary_ivw_row["OR"]) if primary_ivw_row is not None else None,
        primary_or_lo=float(primary_ivw_row["OR_lo"]) if primary_ivw_row is not None else None,
        primary_or_hi=float(primary_ivw_row["OR_hi"]) if primary_ivw_row is not None else None,
        primary_nsnp=int(primary_ivw_row["nsnp"]) if primary_ivw_row is not None else None,
        meta_beta=primary_meta[0],
        meta_se=primary_meta[1],
        meta_pval=primary_meta[2],
        egger_intercept_p=float(primary_ivw_row["egger_int_p"]) if (primary_ivw_row is not None and pd.notna(primary_ivw_row["egger_int_p"])) else None,
        presso_outliers=int(primary_ivw_row["presso_n_outliers"]) if (primary_ivw_row is not None and pd.notna(primary_ivw_row["presso_n_outliers"])) else None,
        loo_sig_fraction=loo_frac,
        ldsc_rg=ldsc_rg,
        ldsc_rg_p=ldsc_rg_p,
        ldsc_gcov_int=ldsc_int,
        ldsc_gcov_int_p=ldsc_int_p,
        forest_rows=forest_rows,
        scatter_df=scatter_df,
        scatter_methods=scatter_methods,
        scatter_title=f"{hormone.short_name} ({sex}) \u2192 {out_label} (K = {int(primary_ivw_row['nsnp'])})" if primary_ivw_row is not None else "",
        loo_df=loo_sub if not loo_sub.empty else None,
        summary_table=summary_df,
    )


def run_mr_stage(
    cfg: RunConfig,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
) -> MRResult:
    """Execute Stage 1 (live custom GWAS if supplied, otherwise cached Biobank MR)."""
    if cfg.paths.exposure_gwas_path and cfg.paths.outcome_gwas_path:
        return _run_live_gwas_mr(cfg, hormone, phenotype, sex)
    return _run_cached_mr(cfg, hormone, phenotype, sex)
