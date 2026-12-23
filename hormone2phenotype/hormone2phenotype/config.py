"""Configuration and automatic data-path discovery for hormone2phenotype."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _default_project_root() -> Optional[Path]:
    """Locate the parent project directory containing HTC/, HPC/, and data_cache/."""
    env_dir = os.environ.get("H2P_DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.exists():
            return p

    # Package sits in <project>/hormone2phenotype/hormone2phenotype/config.py
    pkg_parent = Path(__file__).resolve().parents[2]
    if (pkg_parent / "HTC").exists() or (pkg_parent / "remade_figures" / "data_cache").exists():
        return pkg_parent
    return None


@dataclass
class DataPaths:
    """Resolved paths to optional local reference datasets & caches."""

    project_root: Optional[Path] = None
    data_cache_dir: Optional[Path] = None
    htc_csv: Optional[Path] = None
    hpc_tissue_csv: Optional[Path] = None
    hpc_broad_csv: Optional[Path] = None
    ag2_dir: Optional[Path] = None
    mr_r13_cache_dir: Optional[Path] = None
    mr_val_cache_dir: Optional[Path] = None
    exposure_gwas_path: Optional[Path] = None
    outcome_gwas_path: Optional[Path] = None

    @classmethod
    def discover(
        cls,
        data_dir: Optional[str | Path] = None,
        htc_csv: Optional[str | Path] = None,
        hpc_tissue_csv: Optional[str | Path] = None,
        ag2_dir: Optional[str | Path] = None,
        exposure_gwas: Optional[str | Path] = None,
        outcome_gwas: Optional[str | Path] = None,
    ) -> "DataPaths":
        root = Path(data_dir).expanduser().resolve() if data_dir else _default_project_root()
        cache = (root / "remade_figures" / "data_cache") if root and (root / "remade_figures" / "data_cache").exists() else None

        def _pick(explicit, default_rel) -> Optional[Path]:
            if explicit:
                p = Path(explicit).expanduser().resolve()
                return p if p.exists() else None
            if root:
                p = root / default_rel
                return p if p.exists() else None
            return None

        htc_p = _pick(htc_csv, "HTC/HTC_female_final_thresh_included_initiald005thresh_excluded015.csv")
        hpc_t = _pick(hpc_tissue_csv, "HPC/HPC_female_final_androgen_testo_proges_only_Tissue.csv")
        hpc_b = _pick(None, "HPC/HPC_female_final_androgen_testo_proges_only_broadCT.csv")

        ag2_p: Optional[Path] = None
        if ag2_dir:
            p = Path(ag2_dir).expanduser().resolve()
            ag2_p = p if p.exists() else None
        elif cache and (cache / "ag2_multidonor").exists():
            ag2_p = cache / "ag2_multidonor"
        elif root and (root / "alphagenome_variant_gene_celltype").exists():
            ag2_p = root / "alphagenome_variant_gene_celltype"

        # Optional MR SNP-level cache discovery via env var or data_cache/
        mr_r13 = None
        mr_val = None
        for env_k, attr in [("H2P_MR_R13_CACHE", "r13"), ("H2P_MR_VAL_CACHE", "val")]:
            v = os.environ.get(env_k, "").strip()
            if v and Path(v).exists():
                if attr == "r13":
                    mr_r13 = Path(v)
                else:
                    mr_val = Path(v)

        if mr_r13 is None and cache and (cache / "mr_r13_cache").exists():
            mr_r13 = cache / "mr_r13_cache"

        if mr_val is None and cache and (cache / "mr_validation_cache").exists():
            mr_val = cache / "mr_validation_cache"

        return cls(
            project_root=root,
            data_cache_dir=cache,
            htc_csv=htc_p,
            hpc_tissue_csv=hpc_t,
            hpc_broad_csv=hpc_b,
            ag2_dir=ag2_p,
            mr_r13_cache_dir=mr_r13,
            mr_val_cache_dir=mr_val,
            exposure_gwas_path=Path(exposure_gwas).expanduser().resolve() if exposure_gwas else None,
            outcome_gwas_path=Path(outcome_gwas).expanduser().resolve() if outcome_gwas else None,
        )


@dataclass
class RunConfig:
    """Complete specification for one hormone2phenotype pipeline execution."""

    hormone: str
    phenotype: str
    sex: str = "female"
    out_dir: Path = field(default_factory=lambda: Path("h2p_output"))
    paths: DataPaths = field(default_factory=DataPaths.discover)

    # MR parameters (default: 1000G EUR standard)
    pval_threshold: float = 5e-8
    clump_kb: int = 10_000
    clump_r2: float = 0.001
    run_reverse_mr: bool = True

    # Single-cell & AlphaGenome parameters
    top_n_tissues: int = 12
    top_n_target_celltypes: int = 12
    include_offtarget_breast: bool = False
    run_ag2_live: bool = False

    # Figure output formats
    formats: tuple[str, ...] = ("pdf", "png", "svg")
    dpi: int = 300

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir).expanduser().resolve()
