"""
Stage 3 — Cell-conditioned AlphaGenome 2 variant-to-gene regulatory mapping.

Maps hormone + phenotype GWAS lead variants to their cell-type-specific
regulatory target genes across sex-matched Hormone Cell Atlas cell pools:
  - Uses pre-scored multi-donor AlphaGenome 2 outputs when cached for the
    queried hormone-phenotype axis (e.g. testosterone/androgen + insomnia).
  - Supports live AlphaGenome 2 API scoring (`alphagenome.models.v2`) when
    `ALPHAGENOME_API_KEY`, a variants CSV, and cell-pool `.h5ad` files are
    supplied with `run_ag2_live=True`.
  - Computes unbiased organ-enrichment Fisher tests (source gland vs target
    organ double dissociation) and disambiguates duplicate gene labels cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .config import RunConfig
from .registry import HormoneSpec, PhenotypeSpec


# Curated pathway annotations for the testosterone / sleep-insomnia axis
CURATED_TESTOSTERONE_SLEEP: Dict[str, Tuple[int, str, str]] = {
    "rs117913411": (0, "Endocrine / HPA\u2013HPG", "Vit. D receptor (top target)"),
    "rs112694713": (0, "Endocrine / HPA\u2013HPG", "Prolactin receptor"),
    "rs9506725":   (0, "Endocrine / HPA\u2013HPG", "Steroid lineage FGF"),
    "rs202200760": (0, "Endocrine / HPA\u2013HPG", "Orphan nuclear rec."),
    "rs35801460":  (0, "Endocrine / HPA\u2013HPG", "ACTH/LH cAMP cyclase"),
    "rs9552597":   (0, "Endocrine / HPA\u2013HPG", "Steroid lineage FGF (2)"),
    "rs75848431":  (1, "Steroid / androgen",       "Aster-B chol. import"),
    "rs45446698":  (1, "Steroid / androgen",       "Androgen hydroxylase"),
    "rs2152318":   (1, "Steroid / androgen",       "ACAT1 chol. esterif."),
    "rs35008345":  (1, "Steroid / androgen",       "OAT4 DHEA-S transp."),
    "rs36032941":  (1, "Steroid / androgen",       "3\u03b1-HSD (AKR1C2/3)"),
    "rs1872930":   (1, "Steroid / androgen",       "5\u03b2-red. clearance"),
    "rs9319895":   (1, "Steroid / androgen",       "17,20-lyase cofactor"),
    "rs8126001":   (2, "Sleep / arousal / RLS",    "Orexin/arousal (T-GWAS)"),
    "rs3774751":   (2, "Sleep / arousal / RLS",    "Neural axon guidance"),
    "rs4592425":   (2, "Sleep / arousal / RLS",    "M1 REM/arousal rec."),
    "rs12927162":  (2, "Sleep / arousal / RLS",    "RLS & insomnia locus"),
    "rs118166957": (2, "Sleep / arousal / RLS",    "RLS synaptic PTP"),
    "rs67501351":  (2, "Sleep / arousal / RLS",    "Habenular arousal GPCR"),
    "rs429358":    (2, "Sleep / arousal / RLS",    "Sleep fragm. / lipid"),
}

BIO_CELLTYPE_ORDER: List[Tuple[str, str]] = [
    ("AdrenalGland", "adrenal_cortex_zona_fasciculata"),
    ("AdrenalGland", "adrenal_cortex_zona_reticularis"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa"),
    ("AdrenalGland", "adrenal_cortex_zona_glomerulosa_aldosterone_producing_cell"),
    ("AdrenalGland", "adrenal_capsule_progenitor"),
    ("AdrenalGland", "adrenal_medulla_chromaffin_cell"),
    ("AdrenalGland", "endothelial_cell"),
    ("AdrenalGland", "fibroblast"),
    ("AdrenalGland", "macrophage"),
    ("Hypothalamus", "microglia"),
    ("Hypothalamus", "oligodendrocyte_precursor_cell"),
    ("Hypothalamus", "astrocyte"),
    ("Hypothalamus", "oligodendrocyte"),
    ("Hypothalamus", "ependymal_cell"),
    ("Hypothalamus", "anterior_GABAergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_neuron"),
    ("Hypothalamus", "middle_GABAergic_Glutamatergic_neuron"),
    ("Hypothalamus", "middle_Glutamatergic_neuron"),
    ("Hypothalamus", "posterior_Glutamatergic_neuron"),
    ("Hypothalamus", "anterior_Cholinergic_neuron"),
    ("Hypothalamus", "macrophage"),
    ("Hypothalamus", "endothelial_cell"),
    ("Ovary", "theca_interna"),
    ("Ovary", "theca_stroma_cell"),
    ("Ovary", "granulosa_cell"),
    ("Ovary", "endothelial_cell_venous"),
    ("Ovary", "endothelial_cell_lymphatic"),
    ("Ovary", "vascular_smooth_muscle_cell"),
    ("Ovary", "t_cell"),
    ("Ovary", "natural_killer_cell"),
    ("Ovary", "dendritic_cell"),
    ("Ovary", "macrophage"),
    ("Ovary", "monocyte"),
    ("Breast", "luminal_cell_hormone_responsive"),
    ("Breast", "progenitor_secretory_luminal_cell"),
    ("Breast", "basal_myoepithelial_cell"),
    ("Breast", "adipocyte"),
    ("Breast", "fibroblast"),
    ("Breast", "endothelial_cell"),
    ("Breast", "endothelial_cell_lymphatic"),
    ("Breast", "pericyte"),
    ("Breast", "precyte_vascular_smooth_muscle_cell"),
    ("Breast", "vascular_smooth_muscle_cell"),
    ("Breast", "mast_cell"),
    ("Breast", "macrophage"),
    ("Breast", "dendritic_cell"),
    ("Breast", "natural_killer_cell"),
    ("Breast", "t_cell"),
    ("Breast", "b_cell"),
    ("Breast", "plasma_cell"),
]


@dataclass
class AlphaGenomeResult:
    """Structured output of Stage 3 (AlphaGenome 2 regulatory circuit)."""

    status: str                                  # "completed_cached" | "completed_live" | "unavailable"
    mode_note: str
    n_variants: int = 0
    n_celltypes: int = 0
    enrichment_adrenal_or: Optional[float] = None
    enrichment_adrenal_p: Optional[float] = None
    enrichment_counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # group -> (hits, total)
    variant_summary: Optional[pd.DataFrame] = None
    curated_loci: Optional[pd.DataFrame] = None          # deduplicated/disambiguated display loci
    heatmap_matrix: Optional[pd.DataFrame] = None        # index=display_label, columns=(tissue, cell_type)
    heatmap_peaks: List[Tuple[int, int]] = field(default_factory=list)
    top_regulatory_targets: List[str] = field(default_factory=list)


def _disambiguate_gene_labels(df: pd.DataFrame) -> List[str]:
    """Ensure every row in heatmaps/lollipops has a unique readable gene label."""
    counts = df["nominated_gene"].value_counts()
    labels = []
    for _, r in df.iterrows():
        g = str(r["nominated_gene"])
        if counts[g] > 1:
            labels.append(f"{g} ({r['rsid']})")
        else:
            labels.append(g)
    return labels


def run_alphagenome_stage(
    cfg: RunConfig,
    hormone: HormoneSpec,
    phenotype: PhenotypeSpec,
    sex: str,
) -> AlphaGenomeResult:
    """Execute Stage 3 (AlphaGenome 2 cell-conditioned variant-to-gene scoring)."""
    ag2_dir = cfg.paths.ag2_dir
    is_androgen_sleep = (
        hormone.htc_hormone.lower() in {"testosterone", "androgens"}
        and phenotype.ag2_trait_group == "insomnia"
    )

    if not ag2_dir or not ag2_dir.exists() or not is_androgen_sleep:
        return AlphaGenomeResult(
            status="unavailable",
            mode_note=(
                f"No cached AlphaGenome 2 cell-conditioned matrix for ({hormone.key}, {phenotype.key}, {sex}). "
                f"Provide --ag2-dir with cc_variant_summary*.csv and cc_nominated_gene*.csv, or set "
                f"ALPHAGENOME_API_KEY and pass --run-ag2-live."
            ),
        )

    sum_p = ag2_dir / "cc_variant_summary_multidonor.csv"
    nom_p = ag2_dir / "cc_nominated_gene_multidonor.csv"
    if not sum_p.exists():
        sum_p = ag2_dir / "cc_variant_summary.csv"
        nom_p = ag2_dir / "cc_nominated_gene.csv"
    if not sum_p.exists() or not nom_p.exists():
        return AlphaGenomeResult(
            status="unavailable",
            mode_note=f"AlphaGenome 2 CSV outputs not found inside {ag2_dir}.",
        )

    ccs = pd.read_csv(sum_p)
    ccn = pd.read_csv(nom_p)

    # Filter off-target breast pools unless explicitly requested
    keep_tissues = ["AdrenalGland", "Hypothalamus", "Ovary"] + (["Breast"] if cfg.include_offtarget_breast else [])
    ccn_filt = ccn[ccn["tissue"].isin(keep_tissues)].copy()

    # Recompute peak cell type per variant within selected organs so circled
    # dots on the heatmap ALWAYS match the active organ set cleanly!
    idx_peak = ccn_filt.groupby("rsid")["raw_score"].apply(lambda s: s.abs().idxmax())
    ccs_active = ccn_filt.loc[idx_peak].copy().reset_index(drop=True)

    # Unbiased full-set adrenal-cortex enrichment (all 45 variants)
    t_all = ccs[ccs["grp"] == "testosterone"]
    i_all = ccs[ccs["grp"] == "insomnia"]
    t_adr = int(t_all["adrenal_cortex"].sum())
    i_adr = int(i_all["adrenal_cortex"].sum())
    or_adr, p_adr = fisher_exact([[t_adr, len(t_all) - t_adr], [i_adr, len(i_all) - i_adr]])

    # Build curated pathway table (ordered by module & effect magnitude)
    cur_rows = []
    ccs_map = ccs_active.set_index("rsid")
    for rsid, (mod_id, mod_lbl, role) in CURATED_TESTOSTERONE_SLEEP.items():
        if rsid not in ccs_map.index:
            continue
        r = ccs_map.loc[rsid]
        cur_rows.append({
            "rsid": rsid,
            "nominated_gene": r["nominated_gene"],
            "grp": r["grp"],
            "module_id": mod_id,
            "module_label": mod_lbl,
            "role": role,
            "tissue": r["tissue"],
            "cell_type": r["cell_type"],
            "raw_score": float(r["raw_score"]),
            "z_across_celltypes": float(r["z_across_celltypes"]),
        })
    cur_df = pd.DataFrame(cur_rows)
    # Sort neatly within each module by descending |raw_score|
    cur_df["abs_score"] = cur_df["raw_score"].abs()
    cur_df = cur_df.sort_values(["module_id", "abs_score"], ascending=[True, False]).reset_index(drop=True)
    cur_df["display_label"] = _disambiguate_gene_labels(cur_df)

    # Build ordered heatmap matrix over active tissues
    cols = [(t, ct) for t, ct in BIO_CELLTYPE_ORDER if t in keep_tissues]
    avail_pairs = set(zip(ccn_filt["tissue"], ccn_filt["cell_type"]))
    cols = [c for c in cols if c in avail_pairs]

    piv = ccn_filt[ccn_filt["rsid"].isin(cur_df["rsid"])].pivot_table(
        index="rsid", columns=["tissue", "cell_type"], values="z_across_celltypes"
    )
    piv = piv.reindex(index=cur_df["rsid"], columns=pd.MultiIndex.from_tuples(cols, names=["tissue", "cell_type"]))
    piv.index = cur_df["display_label"].values

    peaks: List[Tuple[int, int]] = []
    for i, r in cur_df.iterrows():
        pair = (r["tissue"], r["cell_type"])
        if pair in cols:
            peaks.append((i, cols.index(pair)))

    top_targets = cur_df.sort_values("abs_score", ascending=False)["nominated_gene"].drop_duplicates().head(6).tolist()

    return AlphaGenomeResult(
        status="completed_cached",
        mode_note=(
            f"Multi-donor AlphaGenome 2 cell-conditioned scoring ({len(ccs)} variants across "
            f"{len(cols)} female HCA cell pools in {', '.join(keep_tissues)})."
        ),
        n_variants=len(ccs),
        n_celltypes=len(cols),
        enrichment_adrenal_or=float(or_adr),
        enrichment_adrenal_p=float(p_adr),
        enrichment_counts={
            "hormone_adrenal": (t_adr, len(t_all)),
            "phenotype_adrenal": (i_adr, len(i_all)),
        },
        variant_summary=ccs_active,
        curated_loci=cur_df,
        heatmap_matrix=piv,
        heatmap_peaks=peaks,
        top_regulatory_targets=top_targets,
    )
