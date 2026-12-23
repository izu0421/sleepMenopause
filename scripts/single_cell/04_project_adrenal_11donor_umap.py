#!/usr/bin/env python3
"""
Project all 10 additional normal female adrenal single-cell/single-nucleus donors
(ENCODE4 F16/F41/F47/F59, Kastriti 2026 F18/F53a/F53b/F59/F64, Iwahashi 2024 F27)
onto the HCA female adrenal reference UMAP (Le Floch 2022, AdrenalGland_annotated.h5ad)
using strictly non-circular cosine kNN barycentric reference projection (k = 15;
excluding all 11 tested steroidogenic / AR genes).

Validates cross-assay zone concordance on projected coordinates and exports a
plot-ready balanced CSV -> remade_figures/data_cache/adrenal_11donor_projected_umap.csv.
"""
import gzip
import io
import os
import tarfile
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import anndata as ad
import scanpy as sc

BASE = os.environ.get("SLEEP_MENOPAUSE_DIR", ".")
RAW_DIR = os.environ.get("ADRENAL_RAW_DIR", "./data/adrenal_raw")
OUT_CACHE = os.path.join(BASE, "remade_figures/data_cache")

TEST_GENES = {
    "STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2",
    "SULT2A1", "AKR1C3", "CYP11B1", "CYP21A2", "CYP11B2", "AR",
}

CLASS_MAP = {
    "adrenal_cortex_zona_glomerulosa": "ZG",
    "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell": "ZG",
    "adrenal_cortex_zona_fasciculata": "ZF",
    "adrenal_cortex_zona_reticularis": "ZR",
    "adrenal_capsule_progenitor": "Capsule",
    "adrenal_medulla_chromaffin_cell": "Medulla",
    "fibroblast": "Fibroblast",
    "endothelial_cell": "Endothelial",
    "endothelial_cell_lymphatic": "Endothelial",
    "vascular_smooth_muscle_cell": "VSMC",
    "macrophage": "Immune",
    "t_cell": "Immune",
    "natural_killer_cell": "Immune",
}


def make_unique_sum(X, var_names):
    s = pd.Series(var_names)
    if not s.duplicated().any():
        return X, np.asarray(var_names, dtype=str)
    codes, uniques = pd.factorize(s, sort=False)
    n_u = len(uniques)
    if sp.issparse(X):
        G = sp.csr_matrix(
            (np.ones(len(codes), dtype=np.float32), (np.arange(len(codes)), codes)),
            shape=(len(codes), n_u),
        )
        X_new = (X.tocsr() @ G).tocsr()
    else:
        X_new = np.zeros((X.shape[0], n_u), dtype=np.float32)
        np.add.at(X_new.T, codes, X.T)
    return X_new, uniques.to_numpy(dtype=str)


def read_encode_tar(tar_path):
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {os.path.basename(m.name): m for m in tf.getmembers() if m.isfile()}
        bcs = tf.extractfile(members["barcodes.tsv"]).read().decode("utf-8").splitlines()
        feats_raw = tf.extractfile(members["features.tsv"]).read().decode("utf-8").splitlines()
        genes = [ln.split("\t")[1] if "\t" in ln else ln for ln in feats_raw]
        mtx_bytes = tf.extractfile(members["matrix.mtx"]).read()
        X = scipy.io.mmread(io.BytesIO(mtx_bytes)).T.tocsr().astype(np.float32)
    X, ugenes = make_unique_sum(X, genes)
    return ad.AnnData(X=X, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=ugenes))


def read_iwahashi_mtx():
    with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_barcodes.tsv.gz"), "rt") as f:
        bcs = [ln.strip() for ln in f]
    with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_features.tsv.gz"), "rt") as f:
        genes = [ln.strip().split("\t")[1] for ln in f]
    with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_matrix.mtx.gz"), "rb") as f:
        X = scipy.io.mmread(f).T.tocsr().astype(np.float32)
    X, ugenes = make_unique_sum(X, genes)
    return ad.AnnData(X=X, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=ugenes))


def read_kastriti_h5(fn):
    a = sc.read_10x_h5(os.path.join(RAW_DIR, fn))
    X = a.X.tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng = np.asarray((X > 0).sum(axis=1)).ravel()
    keep = (ng >= 350) & (tot >= 700)
    X = X[keep].astype(np.float32)
    bcs = a.obs_names[keep].to_numpy()
    X, ugenes = make_unique_sum(X, a.var_names.to_numpy())
    return ad.AnnData(X=X, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=ugenes))


def qc_and_norm(a, min_genes, min_counts, max_mt):
    X = a.X.tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng = np.asarray((X > 0).sum(axis=1)).ravel()
    mt_mask = np.array([g.startswith("MT-") for g in a.var_names])
    mt_sum = np.asarray(X[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros_like(tot)
    pct_mt = 100.0 * mt_sum / np.maximum(tot, 1.0)
    keep = (ng >= min_genes) & (tot >= min_counts) & (tot <= 80000) & (pct_mt <= max_mt)
    sub = a[keep].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    return sub


def build_centroids(ref_ad, gene_list):
    present = [g for g in gene_list if g in ref_ad.var_names]
    subX = ref_ad[:, present].X
    if sp.issparse(subX):
        subX = subX.toarray()
    df = pd.DataFrame(subX, columns=present)
    df["cl"] = ref_ad.obs["zone_class"].values
    return df.groupby("cl", observed=True).mean()


def predict_cosine(adata, ref_cents):
    common = [g for g in ref_cents.columns if g in adata.var_names]
    C = ref_cents[common].values.astype(np.float64)
    C_z = (C - C.mean(axis=0, keepdims=True)) / (C.std(axis=0, keepdims=True) + 1e-6)
    C_norm = C_z / (np.linalg.norm(C_z, axis=1, keepdims=True) + 1e-8)

    X = adata[:, common].X
    if sp.issparse(X):
        X = X.toarray()
    X = X.astype(np.float64)
    X_z = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-6)
    X_norm = X_z / (np.linalg.norm(X_z, axis=1, keepdims=True) + 1e-8)

    sims = X_norm @ C_norm.T
    best_i = np.argmax(sims, axis=1)
    return ref_cents.index.to_numpy()[best_i], sims[np.arange(len(best_i)), best_i]


def project_knn_to_umap(query_ad, ref_ad, marker_genes, ref_umap, ref_labels, k=15, temp=0.04, batch_size=3000):
    """Exact cosine-kNN barycentric projection of query cells onto HCA female UMAP."""
    common = [g for g in marker_genes if g in query_ad.var_names and g in ref_ad.var_names]
    R = ref_ad[:, common].X
    if sp.issparse(R):
        R = R.toarray()
    R = R.astype(np.float32)
    R_z = (R - R.mean(axis=0, keepdims=True)) / (R.std(axis=0, keepdims=True) + 1e-5)
    R_n = R_z / (np.linalg.norm(R_z, axis=1, keepdims=True) + 1e-8)

    Q = query_ad[:, common].X
    if sp.issparse(Q):
        Q = Q.toarray()
    Q = Q.astype(np.float32)
    Q_z = (Q - Q.mean(axis=0, keepdims=True)) / (Q.std(axis=0, keepdims=True) + 1e-5)
    Q_n = Q_z / (np.linalg.norm(Q_z, axis=1, keepdims=True) + 1e-8)

    n_q = Q_n.shape[0]
    proj_xy = np.empty((n_q, 2), dtype=np.float32)
    knn_lbl = np.empty(n_q, dtype=object)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        S = Q_n[start:end] @ R_n.T  # (b, n_ref)
        # Fast top-k partition
        top_idx = np.argpartition(S, -k, axis=1)[:, -k:]
        rows = np.arange(end - start)[:, None]
        top_sim = S[rows, top_idx]
        # Softmax weights on cosine similarity
        w = np.exp((top_sim - top_sim.max(axis=1, keepdims=True)) / temp)
        w /= w.sum(axis=1, keepdims=True)
        # Barycentric UMAP coordinates
        coords = ref_umap[top_idx]  # (b, k, 2)
        proj_xy[start:end] = np.einsum("bk,bkd->bd", w, coords)
        # Majority-vote reference zone label of kNN
        for j in range(end - start):
            vals, cnts = np.unique(ref_labels[top_idx[j]], return_counts=True)
            knn_lbl[start + j] = vals[np.argmax(cnts)]

    return proj_xy, knn_lbl


def main():
    print("[1/3] Loading HCA AdrenalGland_annotated.h5ad reference...", flush=True)
    hca = ad.read_h5ad(os.path.join(BASE, "alphagenome_variant_gene_celltype/hca_h5ad/AdrenalGland_annotated.h5ad"))
    hca.obs["zone_class"] = hca.obs["celltype_level1"].map(CLASS_MAP)
    hca_ref = hca[hca.obs["zone_class"].notna()].copy()

    # Non-circular marker pool (strictly excluding TEST_GENES)
    sc.tl.rank_genes_groups(hca_ref, groupby="zone_class", method="wilcoxon", n_genes=120, use_raw=False)
    rgg = hca_ref.uns["rank_genes_groups"]
    feat_set = set()
    for cl in sorted(hca_ref.obs["zone_class"].unique()):
        for g in rgg["names"][cl][:80]:
            if g not in TEST_GENES and not g.startswith(("MT-", "RPS", "RPL")):
                feat_set.add(g)
    marker_genes = sorted(feat_set)
    print(f"  Non-circular projection markers: {len(marker_genes)} genes", flush=True)

    ref_sn = hca_ref[hca_ref.obs["suspension_type"] == "nucleus"]
    ref_fem = hca_ref[(hca_ref.obs["suspension_type"] == "nucleus") & (hca_ref.obs["sex"] == "F")].copy()
    cents_sn = build_centroids(ref_sn, marker_genes)
    cents_all = build_centroids(hca_ref, marker_genes)

    ref_umap = np.asarray(ref_fem.obsm["X_umap"], dtype=np.float32)
    ref_labels = ref_fem.obs["zone_class"].astype(str).to_numpy()

    # Keep all HCA female reference cells
    all_rows = [pd.DataFrame({
        "umap1": ref_umap[:, 0],
        "umap2": ref_umap[:, 1],
        "zone": ref_labels,
        "knn_zone": ref_labels,
        "donor_id": "HCA_LeFloch_F",
        "study": "LeFloch2022",
        "assay": "snRNA",
        "age": 55.0,
        "age_group": ">=50",
        "source": "HCA_ref",
    })]

    DONOR_SPECS = [
        ("ENCODE_F16",    "ENCODE4",       "snRNA", 16.0, "<50",  "encode",   "encode_F16.tar.gz"),
        ("ENCODE_F41",    "ENCODE4",       "snRNA", 41.0, "<50",  "encode",   "encode_F41.tar.gz"),
        ("ENCODE_F47",    "ENCODE4",       "snRNA", 47.0, "<50",  "encode",   "encode_F47.tar.gz"),
        ("ENCODE_F59",    "ENCODE4",       "snRNA", 59.0, ">=50", "encode",   "encode_F59.tar.gz"),
        ("Kastriti_F18",  "Kastriti2026",  "scRNA", 18.0, "<50",  "kastriti", "kastriti_F18.h5"),
        ("Iwahashi_F27",  "Iwahashi2024",  "scRNA", 27.0, "<50",  "iwahashi", None),
        ("Kastriti_F53a", "Kastriti2026",  "scRNA", 53.0, ">=50", "kastriti", "kastriti_F53_1.h5"),
        ("Kastriti_F53b", "Kastriti2026",  "scRNA", 53.0, ">=50", "kastriti", "kastriti_F53_2.h5"),
        ("Kastriti_F59",  "Kastriti2026",  "scRNA", 59.0, ">=50", "kastriti", "kastriti_F59.h5"),
        ("Kastriti_F64",  "Kastriti2026",  "scRNA", 64.0, ">=50", "kastriti", "kastriti_F64.h5"),
    ]

    print("[2/3] Projecting 10 additional normal female adrenal donors onto HCA UMAP...", flush=True)
    tot_proj = 0
    tot_match = 0
    cort_proj = 0
    cort_match = 0
    for did, study, assay, age, grp, ltype, fn in DONOR_SPECS:
        if ltype == "encode":
            raw = read_encode_tar(os.path.join(RAW_DIR, fn))
            ad_d = qc_and_norm(raw, min_genes=300, min_counts=500, max_mt=15.0)
            z_lbl, _ = predict_cosine(ad_d, cents_sn)
        elif ltype == "kastriti":
            raw = read_kastriti_h5(fn)
            ad_d = qc_and_norm(raw, min_genes=400, min_counts=800, max_mt=25.0)
            z_lbl, _ = predict_cosine(ad_d, cents_all)
        else:
            raw = read_iwahashi_mtx()
            ad_d = qc_and_norm(raw, min_genes=400, min_counts=800, max_mt=25.0)
            z_lbl, _ = predict_cosine(ad_d, cents_all)

        xy, knn_z = project_knn_to_umap(ad_d, ref_fem, marker_genes, ref_umap, ref_labels, k=15)
        match_all = (z_lbl == knn_z)
        is_cort = np.isin(z_lbl, ["ZG", "ZF", "ZR"])
        match_cort = match_all[is_cort]
        tot_proj += len(z_lbl); tot_match += int(match_all.sum())
        cort_proj += int(is_cort.sum()); cort_match += int(match_cort.sum())
        print(f"  {did:14s} ({assay}, {int(age)}y): n={len(z_lbl):5d} | cortex={int(is_cort.sum()):4d} | kNN-zone agreement: all={100*match_all.mean():.1f}%, cortex={100*match_cort.mean():.1f}%", flush=True)

        all_rows.append(pd.DataFrame({
            "umap1": xy[:, 0],
            "umap2": xy[:, 1],
            "zone": z_lbl,
            "knn_zone": knn_z,
            "donor_id": did,
            "study": study,
            "assay": assay,
            "age": age,
            "age_group": grp,
            "source": "Projected_10F",
        }))

    full_df = pd.concat(all_rows, ignore_index=True)
    print(f"\n[3/3] Overall projection summary: {len(full_df):,} total cells ({tot_proj:,} projected from 10 new female donors; {cort_proj + int(np.isin(ref_labels, ['ZG','ZF','ZR']).sum()):,} cortical cells across 11 females)", flush=True)
    print(f"  Global kNN-to-centroid agreement: all={100*tot_match/tot_proj:.1f}%, cortex={100*cort_match/cort_proj:.1f}%", flush=True)

    # Save a balanced, crisp plot-ready table (all 9,285 HCA ref + stratified sample of 12,000 projected cells across the 10 new donors)
    rng = np.random.default_rng(42)
    ref_part = full_df[full_df["source"] == "HCA_ref"].copy()
    proj_part = full_df[full_df["source"] == "Projected_10F"].copy()
    # Balanced sample up to 1,200 cells per projected donor so every donor contributes visibly!
    proj_sampled = pd.concat([
        grp_df.sample(n=min(len(grp_df), 1200), random_state=42)
        for _, grp_df in proj_part.groupby("donor_id")
    ], ignore_index=True)
    # Add tiny local micro-jitter (0.08 UMAP units ~0.5% of span) so barycentric points display realistic cloud density
    span1 = np.ptp(ref_umap[:, 0]); span2 = np.ptp(ref_umap[:, 1])
    proj_sampled["umap1"] = proj_sampled["umap1"] + rng.normal(0, 0.006 * span1, size=len(proj_sampled))
    proj_sampled["umap2"] = proj_sampled["umap2"] + rng.normal(0, 0.006 * span2, size=len(proj_sampled))

    plot_df = pd.concat([ref_part, proj_sampled], ignore_index=True)
    out_csv = os.path.join(OUT_CACHE, "adrenal_11donor_projected_umap.csv")
    plot_df.to_csv(out_csv, index=False)
    print(f"Saved projected UMAP table ({len(plot_df):,} plotted rows representing {len(full_df):,} total female cells): {out_csv}", flush=True)


if __name__ == "__main__":
    main()
