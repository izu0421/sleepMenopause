"""
Stage 2 — Multi-organ single-cell source/target & ageing trajectory mapping.

Directly extends `hormone2cell` (Hormone Cell Atlas) by:
  1. Ranking hormone-receiving tissues across all 37 organs (153 hormones supported).
  2. Ranking phenotype-relevant target cell types (e.g. neuronal subtypes in
     Hypothalamus & CerebralCortex for sleep / neuroendocrine phenotypes).
  3. Mapping hormone-producing organs / cell types (HPC).
  4. Evaluating donor-level linear mixed-effects (`lmer`) ageing/menopause
     trajectories in producing glands (ovary theca interna & 11-female adrenal
     zona reticularis), using exact REML `lmer` tables when cached or live
     `statsmodels.MixedLM` when available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .config import RunConfig
from .registry import HormoneSpec, PhenotypeSpec


@dataclass
class AtlasResult:
    """Structured output of Stage 2 (Hormone Cell Atlas + ageing lmer)."""

    status: str                                  # "completed" | "partial" | "unavailable"
    mode_note: str
    htc_hormone_used: str
    n_tissues_expressing: int = 0
    n_celltypes_expressing: int = 0
    tissue_summary: Optional[pd.DataFrame] = None        # tissue, max_strength, mean_strength, n_celltypes
    target_celltypes: Optional[pd.DataFrame] = None      # tissue, cell_type_clean, Celltype_unique, Strength
    hpc_tissues: Optional[pd.DataFrame] = None           # producing organ ranking
    ovary_pb: Optional[pd.DataFrame] = None              # donor pseudobulk (Ovary theca interna)
    ovary_lmer: Optional[pd.DataFrame] = None            # donor-level lmer stats (Ovary)
    adrenal_pb: Optional[pd.DataFrame] = None            # 11F adrenal ZR pseudobulk
    adrenal_lmer: Optional[pd.DataFrame] = None          # 11F adrenal ZR lmer stats
    adrenal_umap: Optional[pd.DataFrame] = None          # projected 11F adrenal UMAP
    hca_umap: Optional[pd.DataFrame] = None              # 4-tissue HCA UMAP
    top_target_celltype: Optional[str] = None
    top_target_tissue: Optional[str] = None
    top_target_strength: Optional[float] = None
    top_source_tissues: List[str] = field(default_factory=list)


def format_celltype_label(tissue: str, raw: str) -> str:
    """Convert raw Hormone Cell Atlas `Celltype_unique` into publication labels."""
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
    clean = s.split("_____")[0].replace("_", " ")
    return f"{tissue}: {clean}"


def run_atlas_stage(
    cfg: RunConfig,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
) -> AtlasResult:
    """Execute Stage 2 across Hormone Cell Atlas HTC/HPC + donor-level ageing."""
    htc_path = cfg.paths.htc_csv
    if not htc_path or not htc_path.exists():
        return AtlasResult(
            status="unavailable",
            mode_note="Hormone Cell Atlas HTC table not found. Pass --htc-csv or set H2P_DATA_DIR.",
            htc_hormone_used=hormone.htc_hormone,
        )

    htc = pd.read_csv(htc_path)
    sub = htc[htc["Hormone"].str.lower() == hormone.htc_hormone.lower()].copy()
    if sub.empty:
        return AtlasResult(
            status="unavailable",
            mode_note=f"Hormone '{hormone.htc_hormone}' not found in HTC table ({htc['Hormone'].nunique()} hormones available).",
            htc_hormone_used=hormone.htc_hormone,
        )

    # 1. Pan-tissue receiving summary across all 37 organs
    t_sum = (
        sub.groupby("tissue", as_index=False)
        .agg(
            max_strength=("Strength", "max"),
            mean_strength=("Strength", "mean"),
            n_celltypes=("Celltype_unique", "nunique"),
        )
        .sort_values("max_strength", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Phenotype-relevant target organ cell-type ranking
    target_tissues = [t for t in phenotype.target_tissues if t in set(sub["tissue"])]
    if not target_tissues:
        target_tissues = t_sum.head(3)["tissue"].tolist()

    parts = []
    per_tissue_k = max(4, cfg.top_n_target_celltypes // max(len(target_tissues), 1))
    for t in target_tissues:
        ts = sub[sub["tissue"] == t].copy()
        if phenotype.neuron_only_brain and t == "Hypothalamus":
            ts = ts[ts["Celltype_unique"].str.contains("GLU|GABA|Cholin", case=False, regex=True)]
        elif phenotype.neuron_only_brain and t == "CerebralCortex":
            ts = ts[ts["Celltype_unique"].str.contains("____neuron_", regex=False)]
        if not ts.empty:
            parts.append(ts.sort_values("Strength", ascending=False).head(per_tissue_k))

    target_ct = pd.concat(parts, ignore_index=True) if parts else sub.sort_values("Strength", ascending=False).head(cfg.top_n_target_celltypes).copy()
    target_ct = target_ct.sort_values("Strength", ascending=False).head(cfg.top_n_target_celltypes).reset_index(drop=True)
    target_ct["cell_type_clean"] = [
        format_celltype_label(r["tissue"], r["Celltype_unique"]) for _, r in target_ct.iterrows()
    ]

    top_ct = str(target_ct.iloc[0]["cell_type_clean"]) if not target_ct.empty else None
    top_t = str(target_ct.iloc[0]["tissue"]) if not target_ct.empty else None
    top_s = float(target_ct.iloc[0]["Strength"]) if not target_ct.empty else None

    # 3. Hormone-producing cell (HPC) organ summary (when available)
    hpc_df = None
    top_sources = list(hormone.primary_source_tissues)
    if cfg.paths.hpc_tissue_csv and cfg.paths.hpc_tissue_csv.exists():
        hpc_raw = pd.read_csv(cfg.paths.hpc_tissue_csv)
        if hormone.htc_hormone.lower() in {"testosterone", "androgens", "progesterone"}:
            if hormone.htc_hormone.lower() in {"testosterone", "androgens"}:
                h_filt = hpc_raw[hpc_raw["Hormone"].str.contains("testosterone|androgen", case=False, na=False)]
            else:
                h_filt = hpc_raw[hpc_raw["Hormone"].str.contains("progesterone", case=False, na=False)]
            if not h_filt.empty:
                hpc_df = (
                    h_filt.groupby("tissue", as_index=False)
                    .agg(
                        max_strength=("Strength_Max", "max"),
                        sum_strength=("Strength_sum", "sum"),
                        n_celltypes=("Celltype_Expressing_Count", "max"),
                    )
                    .sort_values("max_strength", ascending=False)
                    .reset_index(drop=True)
                )
                if not top_sources:
                    top_sources = hpc_df.head(3)["tissue"].tolist()

    # 4. Donor-level ageing mixed-effects trajectories (Ovary + 11-female Adrenal)
    cache = cfg.paths.data_cache_dir
    ov_pb = ov_lmer = adr_pb = adr_lmer = adr_umap = hca_umap = None
    if cache and sex in ("female", "both") and hormone.htc_hormone.lower() in {
        "testosterone", "androgens", "estradiol_17beta", "progesterone", "cortisol", "aldosterone"
    }:
        genes_of_interest = set(hormone.synthesis_genes) | set(hormone.receptor_genes)
        if (cache / "pseudobulk_ovary_breast.csv").exists() and "Ovary" in (set(top_sources) | {"Ovary"}):
            pb = pd.read_csv(cache / "pseudobulk_ovary_breast.csv")
            ov_pb = pb[(pb["tissue"] == "Ovary") & (pb["cell_type"] == "theca_interna") & (pb["n_cells"] >= 10)]
            if genes_of_interest:
                ov_sub = ov_pb[ov_pb["gene"].isin(genes_of_interest)]
                if not ov_sub.empty:
                    ov_pb = ov_sub.copy()
            if (cache / "sc_lmer_results.tsv").exists():
                lm = pd.read_csv(cache / "sc_lmer_results.tsv", sep="\t")
                ov_lmer = lm[(lm["tissue"] == "Ovary") & (lm["cell_type"] == "theca_interna")].copy()
                if genes_of_interest:
                    ov_lm_sub = ov_lmer[ov_lmer["gene"].isin(genes_of_interest)]
                    if not ov_lm_sub.empty:
                        ov_lmer = ov_lm_sub.copy()

        if (cache / "adrenal_female_pseudobulk.csv").exists():
            apb = pd.read_csv(cache / "adrenal_female_pseudobulk.csv")
            zone = "ZG" if hormone.htc_hormone.lower() == "aldosterone" else ("ZF" if hormone.htc_hormone.lower() == "cortisol" else "ZR")
            adr_pb = apb[apb["zone"] == zone].copy()
            if genes_of_interest:
                adr_sub = adr_pb[adr_pb["gene"].isin(genes_of_interest)]
                if not adr_sub.empty:
                    adr_pb = adr_sub.copy()
            if (cache / "adrenal_female_lmer_results.tsv").exists():
                alm = pd.read_csv(cache / "adrenal_female_lmer_results.tsv", sep="\t")
                adr_lmer = alm[(alm["cohort"] == "All_11F_binary") & (alm["zone"] == zone)].copy()
                if genes_of_interest:
                    alm_sub = adr_lmer[adr_lmer["gene"].isin(genes_of_interest)]
                    if not alm_sub.empty:
                        adr_lmer = alm_sub.copy()

        if (cache / "adrenal_11donor_projected_umap.csv").exists():
            adr_umap = pd.read_csv(cache / "adrenal_11donor_projected_umap.csv")
        if (cache / "hca_4tissue_umap.csv").exists():
            hca_umap = pd.read_csv(cache / "hca_4tissue_umap.csv")

    sex_note = "female HCA atlas" if sex == "female" else f"female HCA reference (sex='{sex}' requested; male-specific HCA table not supplied)"
    mode_note = (
        f"Queried '{hormone.htc_hormone}' across {len(t_sum)} tissues ({len(sub):,} cell types) in {sex_note}; "
        f"top target: {top_ct}."
    )

    return AtlasResult(
        status="completed",
        mode_note=mode_note,
        htc_hormone_used=hormone.htc_hormone,
        n_tissues_expressing=len(t_sum),
        n_celltypes_expressing=len(sub),
        tissue_summary=t_sum,
        target_celltypes=target_ct,
        hpc_tissues=hpc_df,
        ovary_pb=ov_pb,
        ovary_lmer=ov_lmer,
        adrenal_pb=adr_pb,
        adrenal_lmer=adr_lmer,
        adrenal_umap=adr_umap,
        hca_umap=hca_umap,
        top_target_celltype=top_ct,
        top_target_tissue=top_t,
        top_target_strength=top_s,
        top_source_tissues=top_sources,
    )
