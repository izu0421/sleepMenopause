# sleepMenopause

Analysis code for the study **"Multimodal mapping associates age-related
androgen decline with perimenopausal sleep-onset disruption."**

The project integrates population and clinical cohort analyses, sex-stratified
Mendelian randomisation, multi-donor single-cell transcriptomics, and
cell-conditioned variant-to-gene modelling (AlphaGenome2) to dissect
perimenopausal sleep disruption and the role of bioavailable androgens in
sleep regulation. This repository contains analysis and figure scripts only —
**no raw or participant-level data are included** (see
[Data availability](#data-availability)).

---

## Repository structure

```
sleepMenopause/
├── README.md                  # this file (index)
├── index.html                 # GitHub Pages site (mirrors this README)
├── LICENSE                    # academic / non-commercial use license
├── CITATION.cff               # how to cite this work
├── .gitignore                 # excludes raw data, caches, secrets and outputs
├── HCA_Sub2_Table2C_hormones_v1.0.6_20260106_edited_testosterone_process.csv
│                              # curated hormone->gene table (androgen/testosterone biosynthesis)
└── scripts/
    ├── 01_population_age_sleep_comparison.py
    ├── 02_cohort_preprocessing_and_regression.Rmd
    ├── 03_hormone_cell_atlas_overview.R
    ├── mr/                                   # Mendelian randomisation (Figure 5 & Suppl. Fig. 6)
    │   ├── run_mr_pipeline.sh                # runs 01–04 + MR figures from scratch
    │   ├── 01_run_mr_ukb_and_finngen_validation.R
    │   ├── 02_run_mrlap_ldsc_mvmr.py
    │   ├── 03_run_mr_finngen_r13.R
    │   └── 04_run_r13_coloc_mvmr_ldsc.py
    ├── single_cell/                          # Single-cell & multi-donor adrenal atlas (Figure 6 & Suppl. Figs. 3, 7)
    │   ├── 01_run_ovary_breast_lmer.R
    │   ├── 02_process_female_adrenal_atlas.py
    │   ├── 03_run_adrenal_female_lmer.R
    │   └── 04_project_adrenal_11donor_umap.py
    ├── alphagenome/                          # Cell-conditioned AlphaGenome2 variant-to-gene (Figure 7 & Suppl. Figs. 4–5)
    │   ├── 01_build_multidonor_adrenal_pools.py
    │   └── 02_run_ag2_multidonor_adrenal.py
    └── figures/                              # Publication figure generation (vector PDF/SVG/PNG & A4 artboards)
        ├── _a4_helper.py
        ├── make_fig1_age_sleep.py
        ├── make_fig5_mr.py
        ├── make_fig6_single_cell.py
        ├── make_fig7_alphagenome.py
        ├── make_suppl_fig3_hca.py
        ├── make_suppl_fig4_ag2_flow.py
        ├── make_suppl_fig5_sc_ag2_qc.py
        ├── make_suppl_fig6_mr_validation.py
        ├── make_suppl_fig7_adrenal_female.py
        └── make_suppl_fig8_cortisol_h2p.py
```

## Companion tool: `hormone2phenotype`

Extending [`hormone2cell`](https://github.com/Teichlab/hormone2cell) from cell-type expression atlases to causal neuroendocrine circuits, our standalone companion Python package, CLI, and interactive Google Colab app live at **[`izu0421/hormone2phenotype`](https://github.com/izu0421/hormone2phenotype)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/izu0421/hormone2phenotype/blob/main/colab/hormone2phenotype_colab_app.ipynb)

```bash
pip install "git+https://github.com/izu0421/hormone2phenotype.git#egg=hormone2phenotype[singlecell]"
hormone2phenotype run --hormone bioavailable_testosterone --phenotype insomnia --sex female --h5ad female_endocrine_axis --out outputs/bioT_insomnia_female
```

---

## Scripts index

### Population & clinical cohorts
| Script | Language | What it does | Manuscript |
|--------|----------|--------------|------------|
| `scripts/01_population_age_sleep_comparison.py` | Python | Age-stratified comparison of sleep outcomes in women (<40 vs ≥40 y); Mann–Whitney U, Welch's t-tests and ordinal models. | Figure 1 |
| `scripts/02_cohort_preprocessing_and_regression.Rmd` | R Markdown | Cleans the perimenopausal sleep-survey responses and models hormonal use and clinical triggers via ordinal logistic regression (`MASS::polr`) and Spearman correlations. | Figures 2–4 |
| `scripts/03_hormone_cell_atlas_overview.R` | R | Summarises donor counts, cell-type counts, cell totals and age composition across Hormone Cell Atlas tissues. | Suppl. Fig. 3 |

### Mendelian randomisation (`scripts/mr/`)
| Script | Language | What it does | Manuscript |
|--------|----------|--------------|------------|
| `scripts/mr/run_mr_pipeline.sh` | Bash | Clears caches and runs 01–04 plus Figure 5 and Suppl. Fig. 6 in order; logs and package versions are written to `remade_figures/logs/`. | Figure 5, Suppl. Fig. 6 |
| `scripts/mr/01_run_mr_ukb_and_finngen_validation.R` | R | Two-sample MR across female Bioavailable T, Total T and BMI (Ruth et al. 2020; Neale UKB; SHBG enters only as an MVMR exposure) vs sex-matched UKB Female/Male insomnia and FinnGen R13 insomnia / sleep disorders using 1000G EUR (`r² < 0.01`, `10 Mb`, both-sides `r² ≥ 0.8` proxies), MVMR adjusting for SHBG and BMI, and reverse MR. | Figure 5, Suppl. Fig. 6 |
| `scripts/mr/02_run_mrlap_ldsc_mvmr.py` | Python | Exact bivariate LDSC (`gcov_int` empirical overlap and `r_g`), `MRlap` overlap/Winner's-curse correction on the UKB insomnia outcomes only (FinnGen has no sample overlap), and Sanderson–Windmeijer multivariable MR (`F_SW`). | Figure 5, Suppl. Fig. 6 |
| `scripts/mr/03_run_mr_finngen_r13.R` | R | Two-sample FinnGen R13 `F5_INSOMNIA` MR (1000G EUR, `r² < 0.01`, both-sides `r² ≥ 0.8` proxies), MR-PRESSO (10,000 draws), leave-one-out IVW, MVMR (SHBG, BMI), reverse MR (fixed seed before every MR-PRESSO / weighted-median call) and ±250 kb locus slicing for colocalisation. | Figure 5, Suppl. Fig. 6 |
| `scripts/mr/04_run_r13_coloc_mvmr_ldsc.py` | Python | Exact `coloc.abf` across every instrument locus, FinnGen R13 female MVMR-IVW (covariance-aware `F_SW` and `Q_A`), LDSC genetic correlation diagnostics, and independent-cohort liability-scale meta-analysis (UKB Female + FinnGen R13). | Figure 5, Suppl. Fig. 6 |

### Single-cell transcriptomics (`scripts/single_cell/`)
| Script | Language | What it does | Manuscript |
|--------|----------|--------------|------------|
| `scripts/single_cell/01_run_ovary_breast_lmer.R` | R | Donor-random-intercept REML linear mixed-effects models (`nlme::lme`) for pre- vs postmenopausal (`<50` vs `≥50 y`) steroidogenic gene expression in ovarian theca interna, theca stroma and breast epithelium. | Figure 6, Suppl. Fig. 3 |
| `scripts/single_cell/02_process_female_adrenal_atlas.py` | Python | Integrates 11 normal female human adrenal single-cell/single-nucleus donors across 4 independent cohorts (ENCODE4, Le Floch, Kastriti 2026, Iwahashi 2024; 73,123 QC'd cells) and annotates cortical zones (ZG, ZF, ZR). | Figure 6, Suppl. Fig. 7 |
| `scripts/single_cell/03_run_adrenal_female_lmer.R` | R | Assay-adjusted REML donor-random-intercept mixed-effects models (`<50` vs `≥50 y` and continuous per-decade age) across female adrenal cortical zones (`STAR`, `CYP11A1`, `CYP17A1`, `CYB5A`, `HSD3B2`, `SULT2A1`, `AR`). | Figure 6, Suppl. Fig. 7 |
| `scripts/single_cell/04_project_adrenal_11donor_umap.py` | Python | Non-circular cosine-kNN (`k = 15`, excluding tested steroidogenic/`AR` genes) projection of all 10 additional normal female adrenal donors onto the HCA female adrenal reference UMAP. | Figure 6 |

### Cell-conditioned AlphaGenome2 (`scripts/alphagenome/`)
| Script | Language | What it does | Manuscript |
|--------|----------|--------------|------------|
| `scripts/alphagenome/01_build_multidonor_adrenal_pools.py` | Python | Constructs balanced multi-donor, assay-pure and age-stratified female adrenal cortical cell pools for cell-conditioned variant-to-gene scoring. | Figure 7, Suppl. Fig. 5 |
| `scripts/alphagenome/02_run_ag2_multidonor_adrenal.py` | Python | Runs AlphaGenome2 cell-conditioned variant-to-gene scoring across multi-donor female adrenal cortical pools (requires `ALPHAGENOME_API_KEY` in environment). | Figure 7, Suppl. Figs. 4–5 |

### Publication figures (`scripts/figures/`)
| Script | Output | Manuscript |
|--------|--------|------------|
| `scripts/figures/make_fig1_age_sleep.py` | Age-stratified female sleep domains | Figure 1 |
| `scripts/figures/make_fig5_mr.py` | MR study-design schematic (with GWAS Ns), bioavailable T SNP scatters (FinnGen R13 and UKB female) and liability-SD forest + table (FinnGen R13 methods and MVMR adj. SHBG, UKB female methods and `MRlap`, meta-analysis) | Figure 5 |
| `scripts/figures/make_fig6_single_cell.py` | 3-organ schematic, projected 11-female adrenal UMAP, ovary/adrenal `lmer`, and neurons-only brain `AR` | Figure 6 |
| `scripts/figures/make_fig7_alphagenome.py` | Cell-conditioned AlphaGenome2 adrenal/ovary/hypothalamic variant-to-gene targets | Figure 7 |
| `scripts/figures/make_suppl_fig3_hca.py` | Pan-tissue female `AR` expression, breast sensitivity and HCA overview | Suppl. Fig. 3 |
| `scripts/figures/make_suppl_fig4_ag2_flow.py` | AlphaGenome2 testosterone-to-sleep pathway flow diagram | Suppl. Fig. 4 |
| `scripts/figures/make_suppl_fig5_sc_ag2_qc.py` | Single-cell and AlphaGenome2 multi-donor concordance QC | Suppl. Fig. 5 |
| `scripts/figures/make_suppl_fig6_mr_validation.py` | 4-panel MR sensitivity figure (LDSC intercept and `r_g`, MVMR incl. SHBG and BMI, reverse MR, leave-one-out) | Suppl. Fig. 6 |
| `scripts/figures/make_suppl_fig7_adrenal_female.py` | 11-female 4-study adrenal cortical validation and age trajectories | Suppl. Fig. 7 |
| `scripts/figures/make_suppl_fig8_cortisol_h2p.py` | `hormone2phenotype` CLI generalisability benchmark (CORNET cortisol → FinnGen R13 & UKB female depression, HCA reception & 11-female adrenal ZF) | Suppl. Fig. 8 |

## Included data table

| File | What it is | Manuscript |
|------|------------|------------|
| [`HCA_Sub2_Table2C_hormones_v1.0.6_20260106_edited_testosterone_process.csv`](HCA_Sub2_Table2C_hormones_v1.0.6_20260106_edited_testosterone_process.csv) | Curated hormone→gene definition table mapping biosynthetic enzymes (`hpc_include1–8`, `hpc_exclude1–2`) and receptors used to score hormone-production strength per cell type. | Methods (single-cell analysis) |

## Configuration & environment variables

All analysis and figure scripts read paths from environment variables with portable repository-relative defaults (no machine-specific paths are hardcoded):

```bash
export SLEEP_MENOPAUSE_DIR="."                    # root containing input data & results
export MR_RAW_DIR="./data/mr_raw"                 # external GWAS summary stats & HapMap3 LD scores (eur_w_ld_chr/)
export MR_DATA_DIR="./mr_reproduction/data"       # gwascat/GCST9001210{2,12}_buildGRCh37.tsv.gz, neale/1200 both_sexes
export MR_CACHE_DIR="./cache/mr_validation"       # UKB / FinnGen validation MR intermediate cache
export MR_R13_CACHE_DIR="./cache/mr_r13"          # FinnGen R13 MR & coloc cache
export ADRENAL_RAW_DIR="./data/adrenal_raw"       # raw female adrenal snRNA/scRNA files
export PLINK_BIN="$(which plink)"                 # PLINK 1.9 binary
export LD_EUR_BFILE="$HOME/.cache/mr_ld1kg/EUR"   # 1000G Phase 3 EUR PLINK fileset
export ALPHAGENOME_API_KEY="..."                  # required only for scripts/alphagenome/02_*.py
```

## Data availability

Raw and participant-level data are **not** distributed with this repository for
privacy and ethical reasons. Survey data were collected under the study's
ethical approval. Public external resources used across the pipeline include:

- **GWAS summary statistics:** Ruth et al. (2020) sex-stratified testosterone and SHBG (GWAS Catalog `GCST90012102`, `GCST90012112`, `GCST90012107`); Neale Lab UK Biobank round 2 insomnia (`1200`, female / male / both sexes) and female BMI (`21001_irnt`); FinnGen R13 `F5_INSOMNIA` and `SLEEP`; Ruth et al. male and sex-combined testosterone (`GCST90012103`, `GCST90012104`, `GCST90012113`, `GCST90012114`); MRC IEU 1000 Genomes Phase 3 EUR reference panel; 1000G EUR HapMap3 LD scores.
- **Single-cell atlases:** Hormone Cell Atlas (Fei et al., 2026); ENCODE4 human adrenal snRNA-seq; Le Floch et al.; Kastriti et al. (2026); Iwahashi et al. (2024); HYPOMAP (Tadross et al., 2025).

## Requirements

**R** (≥ 4.3 recommended)

```r
install.packages(c("dplyr", "tidyr", "readr", "caret", "ggplot2", "stringr",
                   "MASS", "broom", "data.table", "scales", "cowplot",
                   "patchwork", "nlme", "rcartocolor"))

# Mendelian randomisation (scripts/mr/) — from GitHub:
remotes::install_github(c("MRCIEU/TwoSampleMR", "MRCIEU/ieugwasr",
                          "rondolab/MR-PRESSO"))
```

**Python** (≥ 3.10)

```bash
pip install pandas numpy scipy statsmodels matplotlib anndata scanpy h5py scikit-learn
```

## Citation

If you use this code, please cite the study (see `CITATION.cff`).

## Authors

Suleyman Noordeen, Lijiang Fei, Mariam Bihnam, Isabel Huang-Doran, Dan Reisel,
Kari Nightingale, Louise Newson and Yizhou Yu.

Correspondence: Yizhou Yu and Louise Newson.

## License

Free for academic and non-commercial use with attribution.
**Commercial use requires a paid commercial license** from the authors — see
[`LICENSE`](LICENSE).
