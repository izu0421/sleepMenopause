# hormone2phenotype

**From clinical hormone–phenotype observations to causal multi-organ endocrine circuits.**

Named in direct continuation of [`hormone2cell`](https://github.com/Teichlab/hormone2cell) (Human Hormone Cell Atlas), **`hormone2phenotype`** takes a simple biological query — **`(hormone, phenotype, sex)`** — and integrates four layers into publication-ready figures and machine-readable tables:

1. **Causal human genetics (Mendelian randomisation)** — Sex-stratified, zero-overlap two-sample MR (built-in FinnGen R13 + UKB MRlap + liability-scale meta-analysis, plus a self-contained pure-Python MR engine for any user-supplied exposure & outcome GWAS TSV/TSV.gz).
2. **Multi-organ single-cell axis (Hormone Cell Atlas)** — Queries 153 hormones across 37 human tissues to rank producing glands, phenotype-relevant target cell types, and donor-level linear mixed-effects (`lmer`) ageing trajectories.
3. **Regulatory variant-to-gene circuit (AlphaGenome 2)** — Cell-type-conditioned scoring of hormone and phenotype GWAS variants across sex-matched HCA cell pools, with unbiased organ-enrichment testing and druggable target nomination (e.g. *VDR*, *CYB5A*, *SOAT1*, *CHRM1*).
4. **Publication-grade outputs** — Automatically renders vector PDF/SVG + 300-DPI PNG figures (`fig1_mr_causality`, `fig2_single_cell_axis`, `fig3_alphagenome_circuit`, `fig4_circuit_summary`), machine-readable `tables/*.tsv`, `circuit_summary.json`, and a self-contained `report.html` dashboard.

---

## Installation

```bash
cd hormone2phenotype
pip install -e .
```

## Quickstart

> **Interactive walkthrough:** Open [`examples/hormone2phenotype_quickstart.ipynb`](examples/hormone2phenotype_quickstart.ipynb) directly on GitHub to view executed outputs, tables, and inline figures for bioavailable testosterone, oestradiol, and custom GWAS inputs.

### 1. Reproduce the menopausal testosterone → insomnia circuit
```bash
hormone2phenotype run \
  --hormone bioavailable_testosterone \
  --phenotype insomnia \
  --sex female \
  --out outputs/bioavailable_t_insomnia_female
```

### 2. Query any of the 153 Hormone Cell Atlas hormones
```bash
# Built-in SHBG risk-increasing mirror signal + androgen axis
hormone2phenotype run --hormone shbg --phenotype insomnia --sex female --out outputs/shbg_insomnia_female

# Oestradiol across 37 tissues + brain target neurons
hormone2phenotype run --hormone estradiol --phenotype insomnia --sex female --out outputs/estradiol_insomnia_female

# Run live two-sample MR on any custom exposure + outcome GWAS
hormone2phenotype run \
  --hormone cortisol \
  --phenotype mood_depression \
  --sex female \
  --exposure-gwas path/to/cortisol_gwas.tsv.gz \
  --outcome-gwas path/to/depression_gwas.tsv.gz \
  --out outputs/cortisol_depression_female
```

### 3. Discover available hormones, phenotypes, and local caches
```bash
hormone2phenotype check-env
hormone2phenotype list-hormones
hormone2phenotype list-phenotypes
```

### 4. Python API
```python
from hormone2phenotype import RunConfig, run_pipeline

res = run_pipeline(RunConfig(
    hormone="bioavailable_testosterone",
    phenotype="insomnia",
    sex="female",
    out_dir="outputs/demo",
))
print(res.summary_json, res.report_html)
```

---

## Outputs

```
<out_dir>/
├── fig1_mr_causality.{pdf,png,svg}        # MR forest plot + table + SNP scatter
├── fig2_single_cell_axis.{pdf,png,svg}    # HCA pan-tissue + donor lmer ageing + target cell types
├── fig3_alphagenome_circuit.{pdf,png,svg} # Unbiased organ enrichment + lollipops + cell-type heatmap
├── fig4_circuit_summary.{pdf,png,svg}     # Automated Cell-style graphical abstract
├── report.html                            # Self-contained visual summary dashboard
├── circuit_summary.json                   # Machine-readable circuit statistics
└── tables/
    ├── mr_summary.tsv
    ├── mr_harmonised_snps.tsv
    ├── hca_tissue_summary.tsv
    ├── hca_target_celltypes.tsv
    └── ag2_curated_loci.tsv
```
