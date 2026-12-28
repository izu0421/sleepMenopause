#!/usr/bin/env python3
"""
Process, QC, normalize (log1p CP10K), and non-circularly annotate 11 normal
female human adult adrenal single-cell / single-nucleus donors:

  snRNA-seq (n = 5 females: 3 <50 vs 2 >=50):
    - ENCODE4 F16 (ENCSR724KET / GSE286793), F41 (ENCSR620AJZ / GSE286763),
      F47 (ENCSR035BDI / GSE286595), F59 (ENCSR726IPC / GSE286794)
    - HCA Le Floch 2022 (PMID 36057693 / GSE210381): F50-59 (midpoint 55)

  scRNA-seq (n = 6 females: 2 <50 vs 4 >=50):
    - Kastriti et al., Nat Genet 2026 (GSE253849): F18, F53_1, F53_2, F59, F64
    - Iwahashi et al., Mol Metab 2024 (E-MTAB-13615): F27

Anti-circularity design:
  The HCA reference classifier excludes all 11 tested steroidogenic/AR genes
  (STAR, CYP11A1, CYP17A1, CYB5A, HSD3B2, SULT2A1, AKR1C3, CYP11B1, CYP21A2,
  CYP11B2, AR) so downstream zonal testing is strictly non-circular.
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
os.makedirs(OUT_CACHE, exist_ok=True)

TEST_GENES = [
    "STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2",
    "SULT2A1", "AKR1C3", "CYP11B1", "CYP21A2", "CYP11B2", "AR",
]
EXTRA_CHECK_GENES = [
    "NR5A1", "MC2R", "VSNL1", "KCNJ5", "SLC27A2", "SLC13A5", "GSTA1",
    "FDX1", "POR", "SOAT1", "GRAMD1B", "VDR", "PRLR", "FGF9", "ADCY6",
    "CHGA", "PECAM1", "DCN", "PTPRC", "CD163", "CD3D",
]
EXPORT_GENES = list(dict.fromkeys(TEST_GENES + EXTRA_CHECK_GENES))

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
    """Collapse duplicate gene symbols by summing counts (preserves sparse)."""
    s = pd.Series(var_names)
    if not s.duplicated().any():
        return X, np.asarray(var_names, dtype=str)
    # Keep first occurrence for speed if duplicates are rare, or sum via grouping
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
    """Read ENCODE STARsolo filtered sparse matrix tar.gz -> AnnData (raw counts)."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {os.path.basename(m.name): m for m in tf.getmembers() if m.isfile()}
        bcs = tf.extractfile(members["barcodes.tsv"]).read().decode("utf-8").splitlines()
        feats_raw = tf.extractfile(members["features.tsv"]).read().decode("utf-8").splitlines()
        genes = [ln.split("\t")[1] if "\t" in ln else ln for ln in feats_raw]
        mtx_bytes = tf.extractfile(members["matrix.mtx"]).read()
        X = scipy.io.mmread(io.BytesIO(mtx_bytes)).T.tocsr().astype(np.float32)
    X, ugenes = make_unique_sum(X, genes)
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=ugenes))
    return a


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
    # Immediately drop empty droplets BEFORE making unique/normalizing (6.7M -> ~8k!)
    X = a.X.tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng = np.asarray((X > 0).sum(axis=1)).ravel()
    keep = (ng >= 350) & (tot >= 700)
    X = X[keep].astype(np.float32)
    bcs = a.obs_names[keep].to_numpy()
    X, ugenes = make_unique_sum(X, a.var_names.to_numpy())
    return ad.AnnData(X=X, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=ugenes))


def qc_and_norm(a, assay, min_genes, min_counts, max_mt):
    X = a.X.tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng = np.asarray((X > 0).sum(axis=1)).ravel()
    mt_mask = np.array([g.startswith("MT-") for g in a.var_names])
    mt_sum = np.asarray(X[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros_like(tot)
    pct_mt = 100.0 * mt_sum / np.maximum(tot, 1.0)
    keep = (ng >= min_genes) & (tot >= min_counts) & (tot <= 80000) & (pct_mt <= max_mt)
    sub = a[keep].copy()
    sub.obs["n_genes"] = ng[keep]
    sub.obs["total_counts"] = tot[keep]
    sub.obs["pct_mt"] = pct_mt[keep]
    # Exact HCA normalization: CP10K + log1p
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    return sub


# =============================================================================
# 1. BUILD NON-CIRCULAR HCA REFERENCE CLASSIFIER (EXCLUDING ALL 11 TEST GENES!)
# =============================================================================
print("Loading HCA reference AdrenalGland_annotated.h5ad...")
hca = ad.read_h5ad(os.path.join(BASE, "alphagenome_variant_gene_celltype/hca_h5ad/AdrenalGland_annotated.h5ad"))
hca.obs["zone_class"] = hca.obs["celltype_level1"].map(CLASS_MAP)
hca_ref = hca[hca.obs["zone_class"].notna()].copy()

# Select top discriminative markers per class from HCA (strictly EXCLUDING TEST_GENES!)
sc.tl.rank_genes_groups(hca_ref, groupby="zone_class", method="wilcoxon", n_genes=120, use_raw=False)
rgg = hca_ref.uns["rank_genes_groups"]
classes = sorted(hca_ref.obs["zone_class"].unique())
feat_set = set()
for cl in classes:
    for g in rgg["names"][cl][:80]:
        if g not in TEST_GENES and not g.startswith(("MT-", "RPS", "RPL")):
            feat_set.add(g)
print(f"Non-circular classifier pool: {len(feat_set)} genes (0 overlap with TEST_GENES: {len(feat_set & set(TEST_GENES))})")

# Separate snRNA-based and scRNA-based centroids + combined centroids for assay-matched transfer
ref_sn = hca_ref[hca_ref.obs["suspension_type"] == "nucleus"]
ref_sc = hca_ref[hca_ref.obs["suspension_type"] == "cell"]

def build_centroids(ref_ad, gene_list):
    present = [g for g in gene_list if g in ref_ad.var_names]
    subX = ref_ad[:, present].X
    if sp.issparse(subX):
        subX = subX.toarray()
    df = pd.DataFrame(subX, columns=present)
    df["cl"] = ref_ad.obs["zone_class"].values
    cents = df.groupby("cl", observed=True).mean()
    return cents, present

# Validate non-circular classifier accuracy on HCA female donor itself (leave-one-out check)
def predict_cosine(adata, ref_cents):
    common = [g for g in ref_cents.columns if g in adata.var_names]
    C = ref_cents[common].values.astype(np.float64)
    # Z-score genes across centroids so zone-defining genes carry equal weight (prevents housekeeping domination)
    C_z = (C - C.mean(axis=0, keepdims=True)) / (C.std(axis=0, keepdims=True) + 1e-6)
    C_norm = C_z / (np.linalg.norm(C_z, axis=1, keepdims=True) + 1e-8)

    X = adata[:, common].X
    if sp.issparse(X):
        X = X.toarray()
    X = X.astype(np.float64)
    X_z = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-6)
    X_norm = X_z / (np.linalg.norm(X_z, axis=1, keepdims=True) + 1e-8)

    sims = X_norm @ C_norm.T  # (n_cells, n_classes)
    best_i = np.argmax(sims, axis=1)
    best_sim = sims[np.arange(len(best_i)), best_i]
    labels = ref_cents.index.to_numpy()[best_i]
    return labels, best_sim, sims, list(ref_cents.index)

# Quick self-check: train centroids on HCA male snRNA, test on HCA female snRNA
ref_male_sn = hca_ref[(hca_ref.obs["suspension_type"] == "nucleus") & (hca_ref.obs["sex"] == "M")]
ref_fem_sn  = hca_ref[(hca_ref.obs["suspension_type"] == "nucleus") & (hca_ref.obs["sex"] == "F")]
c_msn, _ = build_centroids(ref_male_sn, sorted(feat_set))
pred_f, sim_f, _, _ = predict_cosine(ref_fem_sn, c_msn)
acc_all = (pred_f == ref_fem_sn.obs["zone_class"].values).mean()
cort_mask = ref_fem_sn.obs["zone_class"].isin(["ZG", "ZF", "ZR"]).values
acc_cort = (pred_f[cort_mask] == ref_fem_sn.obs["zone_class"].values[cort_mask]).mean()
print(f"Cross-donor HCA validation (train male snRNA -> test female snRNA, ZERO test genes): overall={acc_all:.3f}, cortex ZG/ZF/ZR={acc_cort:.3f}")
print(pd.crosstab(pd.Series(ref_fem_sn.obs["zone_class"].values, name="HCA_true"),
                  pd.Series(pred_f, name="NonCirc_pred")))

# Build final non-circular centroids for snRNA (all HCA nuclei) and scRNA (all HCA cells + nuclei fallback)
cents_sn, _ = build_centroids(ref_sn, sorted(feat_set))
# For scRNA, HCA scRNA has all major classes too; check if any class missing in ref_sc
print("HCA scRNA class counts:", ref_sc.obs["zone_class"].value_counts().to_dict())
cents_all, _ = build_centroids(hca_ref, sorted(feat_set))

# =============================================================================
# 2. LOAD, QC, NORMALIZE, AND ANNOTATE ALL 11 FEMALE DONORS
# =============================================================================
DONOR_SPECS = [
    # (donor_id, study, assay, age, age_group, loader_type, filename)
    ("ENCODE_F16",    "ENCODE4",       "snRNA", 16.0, "<50",  "encode",   "encode_F16.tar.gz"),
    ("ENCODE_F41",    "ENCODE4",       "snRNA", 41.0, "<50",  "encode",   "encode_F41.tar.gz"),
    ("ENCODE_F47",    "ENCODE4",       "snRNA", 47.0, "<50",  "encode",   "encode_F47.tar.gz"),
    ("HCA_LeFloch_F", "LeFloch2022",   "snRNA", 55.0, ">=50", "hca_fem",  None),
    ("ENCODE_F59",    "ENCODE4",       "snRNA", 59.0, ">=50", "encode",   "encode_F59.tar.gz"),
    ("Kastriti_F18",  "Kastriti2026",  "scRNA", 18.0, "<50",  "kastriti", "kastriti_F18.h5"),
    ("Iwahashi_F27",  "Iwahashi2024",  "scRNA", 27.0, "<50",  "iwahashi", None),
    ("Kastriti_F53a", "Kastriti2026",  "scRNA", 53.0, ">=50", "kastriti", "kastriti_F53_1.h5"),
    ("Kastriti_F53b", "Kastriti2026",  "scRNA", 53.0, ">=50", "kastriti", "kastriti_F53_2.h5"),
    ("Kastriti_F59",  "Kastriti2026",  "scRNA", 59.0, ">=50", "kastriti", "kastriti_F59.h5"),
    ("Kastriti_F64",  "Kastriti2026",  "scRNA", 64.0, ">=50", "kastriti", "kastriti_F64.h5"),
]

comp_rows = []
pb_rows = []
lme_chunks = []

for did, study, assay, age, grp, ltype, fn in DONOR_SPECS:
    print(f"\n--- Processing {did} ({study}, {assay}, age={age}) ---")
    if ltype == "encode":
        raw = read_encode_tar(os.path.join(RAW_DIR, fn))
        ad_d = qc_and_norm(raw, assay, min_genes=300, min_counts=500, max_mt=15.0)
        labels, sims, _, _ = predict_cosine(ad_d, cents_sn)
    elif ltype == "hca_fem":
        ad_d = ref_fem_sn.copy()
        # Use BOTH HCA original label AND check non-circular label; use non-circular for 100% symmetry across donors!
        labels, sims, _, _ = predict_cosine(ad_d, cents_sn)
    elif ltype == "kastriti":
        raw = read_kastriti_h5(fn)
        # Steroidogenic adrenal cells are mitochondria-rich; use 25% MT cutoff matching Kastriti/Iwahashi
        ad_d = qc_and_norm(raw, assay, min_genes=400, min_counts=800, max_mt=25.0)
        labels, sims, _, _ = predict_cosine(ad_d, cents_all)
    elif ltype == "iwahashi":
        raw = read_iwahashi_mtx()
        ad_d = qc_and_norm(raw, assay, min_genes=400, min_counts=800, max_mt=25.0)
        labels, sims, _, _ = predict_cosine(ad_d, cents_all)

    ad_d.obs["zone"] = labels
    ad_d.obs["sim"] = sims
    vc = pd.Series(labels).value_counts()
    n_tot = len(labels)
    n_zg = int(vc.get("ZG", 0))
    n_zf = int(vc.get("ZF", 0))
    n_zr = int(vc.get("ZR", 0))
    n_cort = n_zg + n_zf + n_zr
    print(f"  QC cells={n_tot} | Cortex={n_cort} (ZG={n_zg}, ZF={n_zf}, ZR={n_zr}; ZR% of cortex={100*n_zr/max(n_cort,1):.1f}%) | median_sim={np.median(sims):.2f}")

    comp_rows.append({
        "donor_id": did, "study": study, "assay": assay, "age": age, "age_group": grp,
        "n_total": n_tot, "n_cortex": n_cort, "n_ZG": n_zg, "n_ZF": n_zf, "n_ZR": n_zr,
        "pct_ZG_of_cortex": 100.0 * n_zg / max(n_cort, 1),
        "pct_ZF_of_cortex": 100.0 * n_zf / max(n_cort, 1),
        "pct_ZR_of_cortex": 100.0 * n_zr / max(n_cort, 1),
        "n_medulla": int(vc.get("Medulla", 0)),
        "n_immune": int(vc.get("Immune", 0)),
        "n_fibroblast": int(vc.get("Fibroblast", 0)),
        "n_endothelial": int(vc.get("Endothelial", 0)),
    })

    # Extract expression matrix for EXPORT_GENES
    avail = [g for g in EXPORT_GENES if g in ad_d.var_names]
    Xg = ad_d[:, avail].X
    if sp.issparse(Xg):
        Xg = Xg.toarray()
    df_g = pd.DataFrame(Xg, columns=avail)
    for g in EXPORT_GENES:
        if g not in df_g.columns:
            df_g[g] = 0.0
    df_g = df_g[EXPORT_GENES]
    df_g["zone"] = labels

    # Print quick sanity check of canonical zone markers per donor!
    cort_df = df_g[df_g["zone"].isin(["ZG", "ZF", "ZR"])]
    chk = cort_df.groupby("zone")[["VSNL1", "CYP11B1", "HSD3B2", "CYB5A", "SULT2A1", "CYP17A1", "STAR"]].mean().round(2)
    print(chk.to_string())

    # Save pseudobulk rows for ZG, ZF, ZR, and All_Cortex
    for zname, sub in [("ZG", df_g[df_g["zone"] == "ZG"]),
                       ("ZF", df_g[df_g["zone"] == "ZF"]),
                       ("ZR", df_g[df_g["zone"] == "ZR"]),
                       ("All_Cortex", cort_df)]:
        nc = len(sub)
        if nc == 0:
            continue
        for g in EXPORT_GENES:
            vals = sub[g].values
            pb_rows.append({
                "donor_id": did, "study": study, "assay": assay, "age": age, "age_group": grp,
                "zone": zname, "n_cells": nc, "gene": g,
                "mean_expr": float(vals.mean()),
                "pct_expr": float((vals > 0).mean() * 100.0),
            })

    # Export cell-level rows for cortical cells (ZG, ZF, ZR) for exact REML lmer in R
    out_c = cort_df[TEST_GENES + ["zone"]].copy()
    out_c["donor_id"] = did
    out_c["study"] = study
    out_c["assay"] = assay
    out_c["age"] = age
    out_c["age_group"] = grp
    lme_chunks.append(out_c)

comp_df = pd.DataFrame(comp_rows)
pb_df = pd.DataFrame(pb_rows)
lme_df = pd.concat(lme_chunks, ignore_index=True)

import tempfile
tmp_dir = os.environ.get("SC_TMP_DIR", tempfile.gettempdir())
os.makedirs(tmp_dir, exist_ok=True)
comp_path = os.path.join(OUT_CACHE, "adrenal_female_donor_composition.csv")
pb_path   = os.path.join(OUT_CACHE, "adrenal_female_pseudobulk.csv")
lme_path  = os.path.join(tmp_dir, "adrenal_female_cells_lme.csv")

comp_df.to_csv(comp_path, index=False)
pb_df.to_csv(pb_path, index=False)
lme_df.to_csv(lme_path, index=False)
print(f"\nSaved composition ({len(comp_df)} donors): {comp_path}")
print(f"Saved pseudobulk ({len(pb_df)} rows): {pb_path}")
print(f"Saved cortical cell table ({len(lme_df)} cells): {lme_path}")
