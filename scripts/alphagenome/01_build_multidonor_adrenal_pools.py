#!/usr/bin/env python3
"""
Build multi-donor female adrenal raw-UMI cell-conditioning pools for AlphaGenome 2
from all 11 normal female donors (5 snRNA-seq [ENCODE4 + Le Floch 2022] +
6 scRNA-seq [Kastriti 2026 + Iwahashi 2024], ages 16-64).

Builds:
  - 9 primary 11-donor balanced pools matching exact HCA AdrenalGland celltype_level1
  - 4 assay-pure cortical pools (snRNA 5F & scRNA 6F for ZF and ZR)
  - 4 age-stratified cortical pools (<50y 5F & >=50y 6F for ZF and ZR)

All pools store exact int32 raw UMI counts keyed by unversioned GRCh38 Ensembl IDs
matching 05a_build_cell_pools.py.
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
POOL_OUT = os.environ.get("AG2_POOL_DIR", "./cache/ag2_multidonor_pools")
CACHE_OUT = os.path.join(BASE, "remade_figures/data_cache")
os.makedirs(POOL_OUT, exist_ok=True)
os.makedirs(CACHE_OUT, exist_ok=True)

N_CELLS = 256
SEED = 0

TARGET_9 = [
    "adrenal_cortex_zona_fasciculata",
    "adrenal_cortex_zona_reticularis",
    "adrenal_cortex_zona_glomerulosa",
    "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell",
    "adrenal_capsule_progenitor",
    "adrenal_medulla_chromaffin_cell",
    "endothelial_cell",
    "fibroblast",
    "macrophage",
]


def load_raw_with_ensg_and_sym(ltype, fn=None, hca_ad=None):
    """Return (X_raw_csr_int32, obs_names, ensg_ids, gene_symbols)."""
    if ltype == "hca_fem":
        fmask = (hca_ad.obs["sex"] == "F").values
        X = sp.csr_matrix(hca_ad.raw.X[fmask]).astype(np.int32)
        ensg = hca_ad.raw.var["gene_id"].astype(str).str.split(".").str[0].to_numpy()
        sym  = hca_ad.raw.var_names.astype(str).to_numpy()
        bcs  = hca_ad.obs_names[fmask].astype(str).to_numpy()
        return X, bcs, ensg, sym

    if ltype == "encode":
        with tarfile.open(os.path.join(RAW_DIR, fn), "r:gz") as tf:
            members = {os.path.basename(m.name): m for m in tf.getmembers() if m.isfile()}
            bcs = np.array(tf.extractfile(members["barcodes.tsv"]).read().decode().splitlines(), dtype=str)
            feats = tf.extractfile(members["features.tsv"]).read().decode().splitlines()
            ensg = np.array([ln.split("\t")[0].split(".")[0] for ln in feats], dtype=str)
            sym  = np.array([ln.split("\t")[1] if "\t" in ln else ln for ln in feats], dtype=str)
            X = scipy.io.mmread(io.BytesIO(tf.extractfile(members["matrix.mtx"]).read())).T.tocsr().astype(np.int32)
        return X, bcs, ensg, sym

    if ltype == "iwahashi":
        with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_barcodes.tsv.gz"), "rt") as f:
            bcs = np.array([ln.strip() for ln in f], dtype=str)
        with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_features.tsv.gz"), "rt") as f:
            feats = [ln.strip().split("\t") for ln in f]
        ensg = np.array([r[0].split(".")[0] for r in feats], dtype=str)
        sym  = np.array([r[1] for r in feats], dtype=str)
        with gzip.open(os.path.join(RAW_DIR, "iwahashi_F27_matrix.mtx.gz"), "rb") as f:
            X = scipy.io.mmread(f).T.tocsr().astype(np.int32)
        return X, bcs, ensg, sym

    if ltype == "kastriti":
        a = sc.read_10x_h5(os.path.join(RAW_DIR, fn))
        X = a.X.tocsr()
        tot = np.asarray(X.sum(axis=1)).ravel()
        ng = np.asarray((X > 0).sum(axis=1)).ravel()
        keep = (ng >= 400) & (tot >= 800)
        X = X[keep].astype(np.int32)
        bcs = a.obs_names[keep].astype(str).to_numpy()
        ensg = a.var["gene_ids"].astype(str).str.split(".").str[0].to_numpy()
        sym  = a.var_names.astype(str).to_numpy()
        return X, bcs, ensg, sym


def qc_mask(X, sym, min_genes, min_counts, max_mt):
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng  = np.asarray((X > 0).sum(axis=1)).ravel()
    mt  = np.array([s.startswith("MT-") for s in sym])
    mt_sum = np.asarray(X[:, mt].sum(axis=1)).ravel() if mt.any() else np.zeros_like(tot)
    pct_mt = 100.0 * mt_sum / np.maximum(tot, 1.0)
    return (ng >= min_genes) & (tot >= min_counts) & (tot <= 80000) & (pct_mt <= max_mt)


# =============================================================================
# 1. BUILD 9-CLASS HCA REFERENCE CENTROIDS (ON EXACT HCA TARGET_9 CLASSES)
# =============================================================================
print("Loading HCA reference AdrenalGland_annotated.h5ad...")
hca = ad.read_h5ad(os.path.join(BASE, "alphagenome_variant_gene_celltype/hca_h5ad/AdrenalGland_annotated.h5ad"))
hca9 = hca[hca.obs["celltype_level1"].isin(TARGET_9)].copy()

sc.tl.rank_genes_groups(hca9, groupby="celltype_level1", method="wilcoxon", n_genes=100, use_raw=False)
rgg = hca9.uns["rank_genes_groups"]
feat_set = set()
for cl in TARGET_9:
    for g in rgg["names"][cl][:80]:
        if not g.startswith(("MT-", "RPS", "RPL")):
            feat_set.add(g)
feat_list = sorted(feat_set)
print(f"9-class HCA marker panel: {len(feat_list)} genes")

def build_centroids(ref_ad):
    present = [g for g in feat_list if g in ref_ad.var_names]
    X = ref_ad[:, present].X
    if sp.issparse(X):
        X = X.toarray()
    df = pd.DataFrame(X, columns=present)
    df["cl"] = ref_ad.obs["celltype_level1"].astype(str).values
    return df.groupby("cl").mean()

cents_sn  = build_centroids(hca9[hca9.obs["suspension_type"] == "nucleus"])
cents_all = build_centroids(hca9)

def classify_raw(X_raw, sym, ref_cents):
    # Map unique first occurrence of needed symbols for fast log1p(CP10K) classification
    sym_to_idx = {}
    for i, s in enumerate(sym):
        if s not in sym_to_idx:
            sym_to_idx[s] = i
    common = [g for g in ref_cents.columns if g in sym_to_idx]
    col_idx = [sym_to_idx[g] for g in common]

    tot = np.asarray(X_raw.sum(axis=1)).ravel().astype(np.float64)
    X_sub = X_raw[:, col_idx].toarray().astype(np.float64)
    X_norm = np.log1p(X_sub * (1e4 / np.maximum(tot[:, None], 1.0)))

    C = ref_cents[common].values.astype(np.float64)
    C_z = (C - C.mean(axis=0, keepdims=True)) / (C.std(axis=0, keepdims=True) + 1e-6)
    C_u = C_z / (np.linalg.norm(C_z, axis=1, keepdims=True) + 1e-8)

    X_z = (X_norm - X_norm.mean(axis=0, keepdims=True)) / (X_norm.std(axis=0, keepdims=True) + 1e-6)
    X_u = X_z / (np.linalg.norm(X_z, axis=1, keepdims=True) + 1e-8)

    sims = X_u @ C_u.T
    return ref_cents.index.to_numpy()[np.argmax(sims, axis=1)]

# =============================================================================
# 2. LOAD ALL 11 FEMALE DONORS (RAW INT32 UMI + ENSG + 9-CLASS LABELS)
# =============================================================================
DONOR_SPECS = [
    ("ENCODE_F16",    "snRNA", 16, "<50",  "encode",   "encode_F16.tar.gz"),
    ("ENCODE_F41",    "snRNA", 41, "<50",  "encode",   "encode_F41.tar.gz"),
    ("ENCODE_F47",    "snRNA", 47, "<50",  "encode",   "encode_F47.tar.gz"),
    ("HCA_LeFloch_F", "snRNA", 55, ">=50", "hca_fem",  None),
    ("ENCODE_F59",    "snRNA", 59, ">=50", "encode",   "encode_F59.tar.gz"),
    ("Kastriti_F18",  "scRNA", 18, "<50",  "kastriti", "kastriti_F18.h5"),
    ("Iwahashi_F27",  "scRNA", 27, "<50",  "iwahashi", None),
    ("Kastriti_F53a", "scRNA", 53, ">=50", "kastriti", "kastriti_F53_1.h5"),
    ("Kastriti_F53b", "scRNA", 53, ">=50", "kastriti", "kastriti_F53_2.h5"),
    ("Kastriti_F59",  "scRNA", 59, ">=50", "kastriti", "kastriti_F59.h5"),
    ("Kastriti_F64",  "scRNA", 64, ">=50", "kastriti", "kastriti_F64.h5"),
]

# First determine common valid unique ENSG universe across all 11 donors
donor_data = []
common_ensg = None

for did, assay, age, grp, ltype, fn in DONOR_SPECS:
    X, bcs, ensg, sym = load_raw_with_ensg_and_sym(ltype, fn, hca_ad=hca)
    if ltype == "hca_fem":
        # Use HCA's own annotations for Le Floch 2022 female donor (already QC'd!)
        labels = hca.obs.loc[hca.obs["sex"] == "F", "celltype_level1"].astype(str).to_numpy()
        keep = np.isin(labels, TARGET_9)
        X, bcs, labels = X[keep], bcs[keep], labels[keep]
    else:
        if assay == "snRNA":
            keep = qc_mask(X, sym, min_genes=300, min_counts=500, max_mt=15.0)
            X, bcs = X[keep], bcs[keep]
            labels = classify_raw(X, sym, cents_sn)
        else:
            keep = qc_mask(X, sym, min_genes=400, min_counts=800, max_mt=25.0)
            X, bcs = X[keep], bcs[keep]
            labels = classify_raw(X, sym, cents_all)

    # Filter to valid unique ENSG IDs
    s_ensg = pd.Series(ensg)
    ok_g = s_ensg.str.match(r"^ENS[A-Z]*G\d{11}$").values & ~s_ensg.duplicated().values
    ensg_ok = ensg[ok_g]
    X_ok = X[:, ok_g].tocsr()

    gset = set(ensg_ok)
    common_ensg = gset if common_ensg is None else (common_ensg & gset)

    donor_data.append({
        "donor_id": did, "assay": assay, "age": age, "age_group": grp,
        "X": X_ok, "bcs": bcs, "ensg": ensg_ok, "labels": labels,
    })
    vc = pd.Series(labels).value_counts()
    print(f"  {did:14s} ({assay}, {age}y): n={len(labels):5d} | ZF={vc.get('adrenal_cortex_zona_fasciculata',0):4d}, ZR={vc.get('adrenal_cortex_zona_reticularis',0):4d}, ZG={vc.get('adrenal_cortex_zona_glomerulosa',0):4d}, ZG_aldo={vc.get('adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell',0):4d}")

# Use the exact HCA 30,783 valid Ensembl gene universe so all 50 pools share identical
# gene dimensionality (zero-filling any gene absent from a donor's feature table, e.g. Iwahashi)
ref_ensg_raw = hca.raw.var["gene_id"].astype(str).str.split(".").str[0]
ref_ok = ref_ensg_raw.str.match(r"^ENS[A-Z]*G\d{11}$").values & ~ref_ensg_raw.duplicated().values
common_ensg = ref_ensg_raw[ref_ok].to_numpy(dtype=str)
target_idx_map = {g: i for i, g in enumerate(common_ensg)}
print(f"\nTarget HCA ENSG gene universe: {len(common_ensg)} genes")

# Align every donor's sparse matrix onto the exact 30,783 HCA ENSG columns
for d in donor_data:
    src_cols, dst_cols = [], []
    for si, g in enumerate(d["ensg"]):
        di = target_idx_map.get(g)
        if di is not None:
            src_cols.append(si)
            dst_cols.append(di)
    M = sp.csr_matrix(
        (np.ones(len(src_cols), dtype=np.int32), (src_cols, dst_cols)),
        shape=(d["X"].shape[1], len(common_ensg)),
    )
    d["X"] = (d["X"] @ M).tocsr().astype(np.int32)
    print(f"  Aligned {d['donor_id']:14s}: {len(src_cols):5d} / {len(common_ensg)} HCA genes mapped")
    del d["ensg"]

# =============================================================================
# 3. BUILD BALANCED MULTI-DONOR POOLS (MAX 256 RAW-UMI CELLS EACH)
# =============================================================================
rng = np.random.default_rng(SEED)

def build_balanced_pool(pool_name, tissue_lbl, ct_target, eligible_donors):
    """Sample up to 256 cells balanced equally across eligible donors."""
    avail_by_d = []
    for d in eligible_donors:
        idx = np.where(d["labels"] == ct_target)[0]
        if len(idx) > 0:
            avail_by_d.append((d, idx))
    if not avail_by_d:
        return None
    total_avail = sum(len(idx) for _, idx in avail_by_d)
    if total_avail < 50:
        return None

    # Water-filling balanced allocation up to N_CELLS across donors
    target = min(N_CELLS, total_avail)
    alloc = {d["donor_id"]: 0 for d, _ in avail_by_d}
    rem = target
    caps = {d["donor_id"]: len(idx) for d, idx in avail_by_d}
    while rem > 0:
        open_ds = [did for did, cap in caps.items() if alloc[did] < cap]
        if not open_ds:
            break
        share = max(1, rem // len(open_ds))
        for did in open_ds:
            if rem <= 0:
                break
            take = min(share, caps[did] - alloc[did], rem)
            alloc[did] += take
            rem -= take

    X_parts, obs_parts = [], []
    for d, idx in avail_by_d:
        k = alloc[d["donor_id"]]
        if k <= 0:
            continue
        pick = np.sort(rng.choice(idx, k, replace=False))
        X_parts.append(d["X"][pick])
        obs_parts.append(pd.DataFrame({
            "donor_id": d["donor_id"],
            "assay": d["assay"],
            "age": d["age"],
            "age_group": d["age_group"],
            "celltype_level1": ct_target,
        }, index=[f"{d['donor_id']}_{bc}" for bc in d["bcs"][pick]]))

    X_cat = sp.vstack(X_parts, format="csr").astype(np.int32)
    X_cat.eliminate_zeros()
    keep = np.diff(X_cat.indptr) > 0
    obs_cat = pd.concat(obs_parts).iloc[keep]
    pool_ad = ad.AnnData(X=X_cat[keep], obs=obs_cat, var=pd.DataFrame(index=common_ensg))
    pool_ad.write_h5ad(os.path.join(POOL_OUT, f"{pool_name}.h5ad"))

    return {
        "pool": pool_name,
        "tissue": tissue_lbl,
        "cell_type": ct_target,
        "n_female": total_avail,
        "n_pool": int(keep.sum()),
        "n_donors": int(obs_cat["donor_id"].nunique()),
        "donors_included": ",".join(sorted(obs_cat["donor_id"].unique())),
    }

pool_rows = []

# A. 9 primary drop-in replacement multi-donor pools (all 11 females)
for ct in TARGET_9:
    r = build_balanced_pool(f"AdrenalGland__{ct}", "AdrenalGland", ct, donor_data)
    if r:
        pool_rows.append(r)

# B. 4 assay-pure multi-donor ZF & ZR pools (snRNA 5F vs scRNA 6F)
sn_donors = [d for d in donor_data if d["assay"] == "snRNA"]
sc_donors = [d for d in donor_data if d["assay"] == "scRNA"]
for tag, ds in [("AdrenalMulti_snRNA", sn_donors), ("AdrenalMulti_scRNA", sc_donors)]:
    for ct in ("adrenal_cortex_zona_fasciculata", "adrenal_cortex_zona_reticularis"):
        r = build_balanced_pool(f"{tag}__{ct}", tag, ct, ds)
        if r:
            pool_rows.append(r)

# C. 4 age-stratified multi-donor ZF & ZR pools (<50y 5F vs >=50y 6F)
lt50_donors = [d for d in donor_data if d["age_group"] == "<50"]
ge50_donors = [d for d in donor_data if d["age_group"] == ">=50"]
for tag, ds in [("AdrenalAge_lt50", lt50_donors), ("AdrenalAge_ge50", ge50_donors)]:
    for ct in ("adrenal_cortex_zona_fasciculata", "adrenal_cortex_zona_reticularis"):
        r = build_balanced_pool(f"{tag}__{ct}", tag, ct, ds)
        if r:
            pool_rows.append(r)

pdf = pd.DataFrame(pool_rows)
out_csv = os.path.join(CACHE_OUT, "adrenal_multidonor_pools.csv")
pdf.to_csv(out_csv, index=False)
print(f"\nWrote {len(pdf)} multi-donor female adrenal pools -> {POOL_OUT}")
print(pdf[["pool", "n_female", "n_pool", "n_donors"]].to_string(index=False))
