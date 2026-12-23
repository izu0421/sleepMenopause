"""Command-line interface for `hormone2phenotype`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import DataPaths, RunConfig
from .pipeline import run_pipeline
from .registry import list_supported_hormones, list_supported_phenotypes


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hormone2phenotype",
        description=(
            "Map a clinical (hormone, phenotype, sex) hypothesis to a causal "
            "multi-organ endocrine circuit across Mendelian randomisation, "
            "Hormone Cell Atlas single-cell transcriptomics, and AlphaGenome 2."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # `run`
    r = sub.add_parser("run", help="Run the end-to-end hormone2phenotype pipeline and generate figures.")
    r.add_argument("--hormone", "-H", required=True, help="Hormone name (e.g. bioavailable_testosterone, shbg, estradiol, cortisol)")
    r.add_argument("--phenotype", "-P", required=True, help="Phenotype name (e.g. insomnia, mood_depression, metabolic_bmi)")
    r.add_argument("--sex", "-S", default="female", choices=["female", "male", "both"], help="Biological sex stratification (default: female)")
    r.add_argument("--out", "-o", default=None, help="Output directory (default: ./h2p_<hormone>_<phenotype>_<sex>)")
    r.add_argument("--data-dir", default=None, help="Project directory containing HTC/, HPC/, and remade_figures/data_cache/")
    r.add_argument("--exposure-gwas", default=None, help="Optional custom exposure GWAS TSV/TSV.gz for live two-sample MR")
    r.add_argument("--outcome-gwas", default=None, help="Optional custom outcome GWAS TSV/TSV.gz for live two-sample MR")
    r.add_argument("--htc-csv", default=None, help="Optional explicit path to Hormone Cell Atlas HTC CSV")
    r.add_argument("--ag2-dir", default=None, help="Optional explicit path to AlphaGenome 2 cell-conditioned output directory")
    r.add_argument("--pval-threshold", type=float, default=5e-8, help="GWAS P-value threshold for live MR instruments (default: 5e-8)")
    r.add_argument("--clump-kb", type=int, default=10_000, help="Distance clumping window in kb for live MR (default: 10000)")
    r.add_argument("--include-breast", action="store_true", help="Include off-target breast cell pools in AlphaGenome 2 heatmap")
    r.add_argument("--formats", default="pdf,png,svg", help="Comma-separated figure formats (default: pdf,png,svg)")
    r.add_argument("--quiet", action="store_true", help="Suppress progress output")

    # `list-hormones`
    lh = sub.add_parser("list-hormones", help="List supported hormones (curated + 153 Hormone Cell Atlas entries).")
    lh.add_argument("--data-dir", default=None, help="Optional project data directory")

    # `list-phenotypes`
    sub.add_parser("list-phenotypes", help="List built-in clinical phenotype presets.")

    # `check-env`
    ce = sub.add_parser("check-env", help="Inspect discovered local data caches and optional dependencies.")
    ce.add_argument("--data-dir", default=None, help="Optional project data directory")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-hormones":
        paths = DataPaths.discover(data_dir=args.data_dir)
        hs = list_supported_hormones(htc_csv=paths.htc_csv)
        print(f"Supported hormones ({len(hs)}):")
        for h in hs:
            print(f"  - {h}")
        return 0

    if args.command == "list-phenotypes":
        ps = list_supported_phenotypes()
        print(f"Built-in phenotype presets ({len(ps)}):")
        for p in ps:
            print(f"  - {p}")
        return 0

    if args.command == "check-env":
        paths = DataPaths.discover(data_dir=args.data_dir)
        print("hormone2phenotype environment check:")
        for k in ("project_root", "data_cache_dir", "htc_csv", "hpc_tissue_csv", "ag2_dir", "mr_r13_cache_dir"):
            v = getattr(paths, k)
            mark = "OK" if (v and Path(v).exists()) else "missing"
            print(f"  {k:<18} [{mark:<7}] {v}")
        return 0

    if args.command == "run":
        paths = DataPaths.discover(
            data_dir=args.data_dir,
            htc_csv=args.htc_csv,
            ag2_dir=args.ag2_dir,
            exposure_gwas=args.exposure_gwas,
            outcome_gwas=args.outcome_gwas,
        )
        default_out = f"h2p_{args.hormone.lower()}_{args.phenotype.lower()}_{args.sex.lower()}"
        cfg = RunConfig(
            hormone=args.hormone,
            phenotype=args.phenotype,
            sex=args.sex,
            out_dir=Path(args.out or default_out),
            paths=paths,
            pval_threshold=args.pval_threshold,
            clump_kb=args.clump_kb,
            include_offtarget_breast=args.include_breast,
            formats=tuple(f.strip().lower() for f in args.formats.split(",") if f.strip()),
        )
        run_pipeline(cfg, verbose=not args.quiet)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
