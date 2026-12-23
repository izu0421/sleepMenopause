"""Automated unit and integration tests for hormone2phenotype."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from hormone2phenotype import RunConfig, DataPaths, run_pipeline, resolve_hormone, resolve_phenotype, resolve_sex
from hormone2phenotype.mr import ivw_mre, weighted_median_mr, mr_egger


def test_registry_resolution():
    assert resolve_sex("women") == "female"
    assert resolve_sex("M") == "male"
    assert resolve_sex("combined") == "both"
    assert resolve_hormone("BioT").key == "bioavailable_testosterone"
    assert resolve_hormone("oestradiol").htc_hormone == "estradiol_17beta"
    assert resolve_phenotype("sleep").key == "insomnia"


def test_live_mr_estimators_synthetic(tmp_path: Path):
    """Verify pure-Python live MR engine recovers a known negative causal slope."""
    rng = np.random.default_rng(7)
    n = 30
    true_slope = -0.25
    bx = rng.uniform(0.05, 0.20, size=n)
    sx = rng.uniform(0.008, 0.015, size=n)
    sy = rng.uniform(0.010, 0.020, size=n)
    by = true_slope * bx + rng.normal(0.0, sy * 0.5)

    b_ivw, se_ivw, p_ivw, _, _ = ivw_mre(bx, by, sy)
    b_wm, _, p_wm = weighted_median_mr(bx, by, sx, sy, n_boot=100)
    b_eg, _, _, _, _, int_p = mr_egger(bx, by, sy)
    assert abs(b_ivw - true_slope) < 0.04
    assert p_ivw < 1e-6
    assert abs(b_wm - true_slope) < 0.06
    assert p_wm < 1e-4
    assert abs(b_eg - true_slope) < 0.12
    assert int_p > 0.05

    # End-to-end live GWAS file harmonisation + allele flip check
    exp_df = pd.DataFrame({
        "SNP": [f"rs{i}" for i in range(n)],
        "chr": [1] * n,
        "pos": [i * 20_000_000 for i in range(n)],
        "ea": ["A"] * n,
        "oa": ["G"] * n,
        "beta": bx,
        "se": sx,
        "pval": [1e-12] * n,
    })
    out_df = pd.DataFrame({
        "SNP": [f"rs{i}" for i in range(n)],
        "ea": ["G" if i % 3 == 0 else "A" for i in range(n)],  # flip every 3rd allele
        "oa": ["A" if i % 3 == 0 else "G" for i in range(n)],
        "beta": [-by[i] if i % 3 == 0 else by[i] for i in range(n)],
        "se": sy,
        "pval": [0.01] * n,
    })
    exp_p = tmp_path / "exp.tsv"
    out_p = tmp_path / "out.tsv"
    exp_df.to_csv(exp_p, sep="\t", index=False)
    out_df.to_csv(out_p, sep="\t", index=False)

    paths = DataPaths.discover(exposure_gwas=exp_p, outcome_gwas=out_p)
    res = run_pipeline(
        RunConfig(hormone="cortisol", phenotype="mood_depression", sex="female",
                  out_dir=tmp_path / "live_run", paths=paths, formats=("png",)),
        verbose=False,
    )
    assert res.mr.status == "completed_live"
    assert res.mr.primary_nsnp == n
    assert abs(res.mr.primary_beta - true_slope) < 0.04
    assert (tmp_path / "live_run" / "fig1_mr_causality.png").exists()
    assert (tmp_path / "live_run" / "fig4_circuit_summary.png").exists()
    assert (tmp_path / "live_run" / "report.html").exists()


def test_full_cached_testosterone_insomnia_female(tmp_path: Path):
    """Integration test against the real local multi-modal datasets."""
    paths = DataPaths.discover()
    if not paths.data_cache_dir or not paths.htc_csv:
        return  # Skip gracefully if run outside data environment

    res = run_pipeline(
        RunConfig(
            hormone="bioavailable_testosterone",
            phenotype="insomnia",
            sex="female",
            out_dir=tmp_path / "bioT_insomnia_F",
            paths=paths,
            formats=("png",),
        ),
        verbose=False,
    )
    assert res.mr.status == "completed_cached"
    assert res.mr.primary_nsnp == 137
    assert res.mr.primary_pval < 0.03
    assert res.atlas.status == "completed"
    assert "GLU-3" in (res.atlas.top_target_celltype or "")
    assert res.alphagenome.status == "completed_cached"
    assert "VDR" in res.alphagenome.top_regulatory_targets
    # Ensure ZERO duplicate gene labels in heatmap index
    assert res.alphagenome.heatmap_matrix.index.is_unique
    for stem in ("fig1_mr_causality", "fig2_single_cell_axis", "fig3_alphagenome_circuit", "fig4_circuit_summary"):
        assert (tmp_path / "bioT_insomnia_F" / f"{stem}.png").exists()
    payload = json.loads((tmp_path / "bioT_insomnia_F" / "circuit_summary.json").read_text())
    assert payload["query"]["sex"] == "female"
