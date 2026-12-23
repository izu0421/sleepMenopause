#!/usr/bin/env python3
"""
Re-run AlphaGenome 2 cell-conditioned variant scoring using the new 11-female-donor
adrenal cell pools (4 studies: ENCODE4, Le Floch 2022, Kastriti 2026, Iwahashi 2024)
and merge cleanly with the 41 unchanged Ovary, Hypothalamus, and Breast female HCA pools.

Saves all new outputs inside remade_figures/data_cache/ag2_multidonor/
(never modifies original alphagenome_variant_gene_celltype/ files).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, variant_scorers as vs

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
AG_ORIG = os.path.join(BASE, "alphagenome_variant_gene_celltype")
POOL_DIR = os.environ.get("AG2_POOL_DIR", "./cache/ag2_multidonor_pools")
CC_CACHE = os.environ.get("AG2_CACHE_DIR", "./cache/ag2_multidonor_cache")
OUT_DIR = os.path.join(BASE, "remade_figures/data_cache/ag2_multidonor")
POOL_CSV = os.path.join(BASE, "remade_figures/data_cache/adrenal_multidonor_pools.csv")

os.makedirs(CC_CACHE, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

N_TOP, N_SLEEP, WORKERS = 30, 20, 3


def load_api_key():
    key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
    if key:
        return key
    env_path = os.path.expanduser("~/.env")
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for ln in f:
                s = ln.strip()
                if s.startswith("ALPHAGENOME_API_KEY="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    sys.exit("ALPHAGENOME_API_KEY not found in environment or ~/.env")


def select_variants():
    pred = pd.read_csv(os.path.join(AG_ORIG, "variant_gene_celltype_predictions.csv"))
    top = (pred.sort_values("max_abs", ascending=False).drop_duplicates("rsid")
               .rename(columns={"gene": "nominated_gene", "max_abs": "tissue_effect"}))
    sel = pd.concat([top.head(N_TOP),
                     top[top.source.str.contains("sleep")].head(N_SLEEP)]).drop_duplicates("rsid")
    v = pd.read_csv(os.path.join(AG_ORIG, "variants.csv")).drop_duplicates("rsid")
    return sel[["rsid", "nominated_gene", "tissue_effect", "source"]].merge(
        v[["rsid", "chr", "pos_hg38", "ref", "alt"]], on="rsid")


SCORERS = [
    s for s in vs.get_recommended_scorers(
        dna_client.Organism.HOMO_SAPIENS.to_proto(), cell_conditioning=True
    )
    if type(s).__name__ == "GeneMaskLFCScorer"
    and s.requested_output.name == "SC_GENE_EXPRESSION_DENOISED"
]


def score_one(client, v, pool_name, pool):
    out = os.path.join(CC_CACHE, f"{v.rsid}__{pool_name}.csv")
    if os.path.exists(out):
        return pd.read_csv(out)
    var = genome.Variant(
        chromosome=f"chr{v.chr}",
        position=int(v.pos_hg38),
        reference_bases=v.ref,
        alternate_bases=v.alt,
    )
    last_err = None
    for attempt in range(4):
        try:
            res = client.score_variant(
                var.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB),
                var,
                variant_scorers=SCORERS,
                cell_conditioning=pool,
                cell_condition_name=pool_name,
            )
            df = vs.tidy_scores(res)
            df = df[df.gene_name.notna()][["gene_name", "gene_type", "raw_score"]].copy()
            df["rsid"], df["pool"] = v.rsid, pool_name
            df.to_csv(out, index=False)
            return df
        except Exception as e:
            last_err = e
            wait = 2.0 * (2 ** attempt)
            time.sleep(wait)
    raise last_err


def main():
    api_key = load_api_key()
    pmeta = pd.read_csv(POOL_CSV)
    pools = {p: ad.read_h5ad(os.path.join(POOL_DIR, f"{p}.h5ad")) for p in pmeta.pool}
    variants = select_variants()
    jobs = [(v, p) for v in variants.itertuples() for p in pmeta.pool]
    print(f"Scoring {len(variants)} variants x {len(pools)} new multi-donor adrenal pools = {len(jobs)} calls", flush=True)

    client = dna_client.create(api_key)
    frames, failed = [], 0
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(score_one, client, v, p, pools[p]): (v.rsid, p) for v, p in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                frames.append(fut.result())
            except Exception as e:
                failed += 1
                print(f"FAILED {futs[fut]}: {str(e)[:150]}", file=sys.stderr, flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"  Progress: {i}/{len(jobs)} ({time.time()-t0:.0f}s elapsed, failed={failed})", flush=True)

    new_all = pd.concat(frames, ignore_index=True).merge(
        pmeta[["pool", "tissue", "cell_type"]], on="pool", how="left"
    )
    print(f"Finished API scoring: {len(new_all)} rows, {new_all.rsid.nunique()} variants, failed={failed}", flush=True)

    # Split primary 9 AdrenalGland pools vs 8 sensitivity (assay-pure & age-stratified) pools
    new_primary = new_all[new_all["tissue"] == "AdrenalGland"].copy()
    new_sens    = new_all[new_all["tissue"] != "AdrenalGland"].copy()

    # Load unchanged 41 non-adrenal female pools from original cc_scores.csv
    orig_scores = pd.read_csv(os.path.join(AG_ORIG, "cc_scores.csv"))
    non_adr = orig_scores[orig_scores["tissue"] != "AdrenalGland"].copy()
    print(f"Unchanged non-adrenal pools: {non_adr['pool'].nunique()} | New multi-donor adrenal pools: {new_primary['pool'].nunique()}")

    # Combine into full 50-pool multi-donor table
    full_50 = pd.concat([non_adr, new_primary], ignore_index=True)
    full_50.to_csv(os.path.join(OUT_DIR, "cc_scores_multidonor.csv"), index=False)

    # Nominated gene table across all 50 pools with recomputed z_across_celltypes
    nom = full_50.merge(
        variants[["rsid", "nominated_gene", "source"]],
        left_on=["rsid", "gene_name"],
        right_on=["rsid", "nominated_gene"],
    )
    g = nom.groupby("rsid")["raw_score"]
    nom["z_across_celltypes"] = (nom["raw_score"] - g.transform("mean")) / g.transform("std")
    nom["grp"] = np.where(nom["source"].str.contains("sleep"), "insomnia", "testosterone")
    nom["adrenal_cortex"] = nom["cell_type"].str.startswith("adrenal_cortex")
    nom = nom.sort_values(
        ["rsid", "raw_score"],
        key=lambda c: c.abs() if c.name == "raw_score" else c,
        ascending=[True, False],
    )
    nom_cols = ["rsid", "nominated_gene", "source", "grp", "tissue", "cell_type", "adrenal_cortex", "raw_score", "z_across_celltypes"]
    nom[nom_cols].to_csv(os.path.join(OUT_DIR, "cc_nominated_gene_multidonor.csv"), index=False)

    # Variant summary (top cell type per variant)
    top = nom.groupby("rsid", as_index=False).first()[nom_cols].copy()
    top.to_csv(os.path.join(OUT_DIR, "cc_variant_summary_multidonor.csv"), index=False)

    # Sensitivity pools table (assay-pure snRNA/scRNA & age-stratified <50/>=50 for nominated genes)
    sens_nom = new_sens.merge(
        variants[["rsid", "nominated_gene", "source"]],
        left_on=["rsid", "gene_name"],
        right_on=["rsid", "nominated_gene"],
    )
    sens_nom["grp"] = np.where(sens_nom["source"].str.contains("sleep"), "insomnia", "testosterone")
    sens_nom.to_csv(os.path.join(OUT_DIR, "cc_adrenal_sensitivity_pools.csv"), index=False)

    # =========================================================================
    # REPORT COMPARISON: 11-DONOR MULTI-COHORT vs ORIGINAL 1-DONOR HCA
    # =========================================================================
    n_pools = full_50["pool"].nunique()
    p0 = full_50.drop_duplicates("pool")["cell_type"].str.startswith("adrenal_cortex").mean()
    print(f"\n================ MULTI-DONOR (11 FEMALES) AG2 RESULTS ({n_pools} pools, chance={p0*100:.1f}%) ================")
    for grp in ("testosterone", "insomnia"):
        sub = top[top["grp"] == grp]
        k = int(sub["adrenal_cortex"].sum())
        N = len(sub)
        pv = binomtest(k, N, p0, alternative="greater").pvalue
        k_zr = int((sub["cell_type"] == "adrenal_cortex_zona_reticularis").sum())
        k_zf = int((sub["cell_type"] == "adrenal_cortex_zona_fasciculata").sum())
        k_zg = int(sub["cell_type"].str.startswith("adrenal_cortex_zona_glomerulosa").sum())
        print(f"  {grp:12s}: {k:2d}/{N} ({100*k/N:4.1f}%) adrenal cortex (ZR={k_zr}, ZF={k_zf}, ZG={k_zg}), binom P = {pv:.3e}")
    tab = pd.crosstab(top["grp"], top["adrenal_cortex"])
    OR, pf = fisher_exact(tab.values)
    print(f"  Fisher exact (testosterone vs insomnia): OR = {OR:.2f}, P = {pf:.4f}")

    # Negative-control baseline check across the 4 tissues
    print("\nMean |log FC| by tissue (multi-donor 11F adrenal vs other tissues):")
    print(nom.assign(abs_s=nom["raw_score"].abs()).pivot_table(index="tissue", columns="grp", values="abs_s", aggfunc="mean").round(5).to_string())

    # Print all multi-donor adrenal cortex hits
    print("\nAll testosterone & insomnia hits peaking in 11-donor female adrenal cortex:")
    ah = top[top["adrenal_cortex"]].sort_values("raw_score", key=lambda s: s.abs(), ascending=False)
    print(ah[["rsid", "grp", "nominated_gene", "cell_type", "raw_score", "z_across_celltypes"]].to_string(index=False))

    # Compare key pathway loci across: 1-donor HCA vs 11F multi-donor vs pure snRNA vs pure scRNA vs <50y vs >=50y
    orig_nom = pd.read_csv(os.path.join(AG_ORIG, "cc_nominated_gene.csv"))
    key_snps = ["rs117913411", "rs112694713", "rs9506725", "rs9552597", "rs2152318", "rs35801460", "rs9319895", "rs77822621"]
    print("\nKey adrenal loci across single-donor vs 11F multi-donor vs assay-pure vs age-stratified pools:")
    rows_cmp = []
    for rs in key_snps:
        g_nm = top.loc[top["rsid"] == rs, "nominated_gene"].values[0]
        o_sub = orig_nom[(orig_nom["rsid"] == rs) & (orig_nom["cell_type"].str.startswith("adrenal_cortex"))]
        o_best = o_sub.loc[o_sub["raw_score"].abs().idxmax()]
        m_sub = nom[(nom["rsid"] == rs) & (nom["adrenal_cortex"])]
        m_best = m_sub.loc[m_sub["raw_score"].abs().idxmax()]
        s_sub = sens_nom[sens_nom["rsid"] == rs].set_index("pool")["raw_score"].to_dict()
        # Pick ZF or ZR matching best
        zt = "adrenal_cortex_zona_reticularis" if "reticularis" in m_best["cell_type"] else "adrenal_cortex_zona_fasciculata"
        rows_cmp.append({
            "gene": g_nm, "rsid": rs,
            "orig_1F": round(float(o_best["raw_score"]), 3),
            "multi_11F": round(float(m_best["raw_score"]), 3),
            "multi_zone": m_best["cell_type"].replace("adrenal_cortex_zona_", ""),
            "snRNA_5F": round(float(s_sub.get(f"AdrenalMulti_snRNA__{zt}", np.nan)), 3),
            "scRNA_6F": round(float(s_sub.get(f"AdrenalMulti_scRNA__{zt}", np.nan)), 3),
            "age_lt50": round(float(s_sub.get(f"AdrenalAge_lt50__{zt}", np.nan)), 3),
            "age_ge50": round(float(s_sub.get(f"AdrenalAge_ge50__{zt}", np.nan)), 3),
        })
    print(pd.DataFrame(rows_cmp).to_string(index=False))


if __name__ == "__main__":
    main()
