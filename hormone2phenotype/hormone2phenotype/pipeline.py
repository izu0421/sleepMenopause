"""End-to-end orchestrator for hormone2phenotype."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from .alphagenome import AlphaGenomeResult, run_alphagenome_stage
from .atlas import AtlasResult, run_atlas_stage
from .config import RunConfig
from .mr import MRResult, run_mr_stage
from .plotting import (
    plot_alphagenome_figure,
    plot_circuit_summary,
    plot_mr_figure,
    plot_single_cell_figure,
    write_html_report,
)
from .registry import HormoneSpec, PhenotypeSpec, resolve_hormone, resolve_phenotype, resolve_sex


@dataclass
class PipelineResult:
    """Complete result bundle returned by `run_pipeline()`."""

    hormone: HormoneSpec
    phenotype: PhenotypeSpec
    sex: str
    out_dir: Path
    mr: MRResult
    atlas: AtlasResult
    alphagenome: AlphaGenomeResult
    figures: Dict[str, Dict[str, Path]] = field(default_factory=dict)
    report_html: Optional[Path] = None
    summary_json: Optional[Path] = None


def run_pipeline(cfg: RunConfig, verbose: bool = True) -> PipelineResult:
    """Run all 4 stages of hormone2phenotype for a (hormone, phenotype, sex) query."""
    sex = resolve_sex(cfg.sex)
    hormone = resolve_hormone(cfg.hormone, htc_csv=cfg.paths.htc_csv)
    phenotype = resolve_phenotype(cfg.phenotype)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = cfg.out_dir / "tables"
    tables_dir.mkdir(exist_ok=True)

    if verbose:
        print(f"[hormone2phenotype] Query: hormone={hormone.display_name} | phenotype={phenotype.display_name} | sex={sex}")
        print(f"[hormone2phenotype] Output: {cfg.out_dir}")

    # Stage 1 — Causal genetics (MR)
    mr = run_mr_stage(cfg, hormone, phenotype, sex)
    if mr.summary_table is not None:
        mr.summary_table.to_csv(tables_dir / "mr_summary.tsv", sep="\t", index=False)
    if mr.scatter_df is not None:
        mr.scatter_df.to_csv(tables_dir / "mr_harmonised_snps.tsv", sep="\t", index=False)
    if verbose:
        print(f"  [1/4 MR]          {mr.status} — {mr.mode_note}")

    # Stage 2 — Hormone Cell Atlas source/target & ageing
    atlas = run_atlas_stage(cfg, hormone, phenotype, sex)
    if atlas.tissue_summary is not None:
        atlas.tissue_summary.to_csv(tables_dir / "hca_tissue_summary.tsv", sep="\t", index=False)
    if atlas.target_celltypes is not None:
        atlas.target_celltypes.to_csv(tables_dir / "hca_target_celltypes.tsv", sep="\t", index=False)
    if verbose:
        print(f"  [2/4 Atlas]       {atlas.status} — {atlas.mode_note}")

    # Stage 3 — AlphaGenome 2 cell-conditioned variant-to-gene circuit
    ag2 = run_alphagenome_stage(cfg, hormone, phenotype, sex)
    if ag2.curated_loci is not None:
        ag2.curated_loci.to_csv(tables_dir / "ag2_curated_loci.tsv", sep="\t", index=False)
    if verbose:
        print(f"  [3/4 AlphaGenome] {ag2.status} — {ag2.mode_note}")

    # Stage 4 — Publication-grade figures & HTML summary dashboard
    figs: Dict[str, Dict[str, Path]] = {}
    f1 = plot_mr_figure(mr, hormone, phenotype, sex, cfg)
    if f1:
        figs["fig1_mr_causality"] = f1
    f2 = plot_single_cell_figure(atlas, hormone, phenotype, sex, cfg)
    if f2:
        figs["fig2_single_cell_axis"] = f2
    f3 = plot_alphagenome_figure(ag2, hormone, phenotype, sex, cfg)
    if f3:
        figs["fig3_alphagenome_circuit"] = f3
    figs["fig4_circuit_summary"] = plot_circuit_summary(mr, atlas, ag2, hormone, phenotype, sex, cfg)

    report_p = write_html_report(cfg.out_dir, hormone, phenotype, sex, mr, atlas, ag2, figs)

    summary_payload: Dict[str, Any] = {
        "query": {
            "hormone": hormone.key,
            "hormone_display": hormone.display_name,
            "phenotype": phenotype.key,
            "phenotype_display": phenotype.display_name,
            "sex": sex,
        },
        "mr": {
            "status": mr.status,
            "mode_note": mr.mode_note,
            "primary_beta": mr.primary_beta,
            "primary_se": mr.primary_se,
            "primary_pval": mr.primary_pval,
            "primary_or": mr.primary_or,
            "primary_nsnp": mr.primary_nsnp,
            "meta_beta": mr.meta_beta,
            "meta_pval": mr.meta_pval,
            "loo_sig_fraction": mr.loo_sig_fraction,
            "ldsc_rg": mr.ldsc_rg,
            "ldsc_gcov_int": mr.ldsc_gcov_int,
        },
        "atlas": {
            "status": atlas.status,
            "htc_hormone": atlas.htc_hormone_used,
            "n_tissues_expressing": atlas.n_tissues_expressing,
            "n_celltypes_expressing": atlas.n_celltypes_expressing,
            "top_source_tissues": atlas.top_source_tissues,
            "top_target_tissue": atlas.top_target_tissue,
            "top_target_celltype": atlas.top_target_celltype,
            "top_target_strength": atlas.top_target_strength,
        },
        "alphagenome": {
            "status": ag2.status,
            "n_variants": ag2.n_variants,
            "n_celltypes": ag2.n_celltypes,
            "enrichment_adrenal_or": ag2.enrichment_adrenal_or,
            "enrichment_adrenal_p": ag2.enrichment_adrenal_p,
            "top_regulatory_targets": ag2.top_regulatory_targets,
        },
        "figures": {k: {ext: str(p) for ext, p in v.items()} for k, v in figs.items()},
        "report_html": str(report_p),
    }
    json_p = cfg.out_dir / "circuit_summary.json"
    json_p.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    if verbose:
        print(f"  [4/4 Figures]     Wrote {len(figs)} publication figures + {report_p.name}")

    return PipelineResult(
        hormone=hormone,
        phenotype=phenotype,
        sex=sex,
        out_dir=cfg.out_dir,
        mr=mr,
        atlas=atlas,
        alphagenome=ag2,
        figures=figs,
        report_html=report_p,
        summary_json=json_p,
    )
