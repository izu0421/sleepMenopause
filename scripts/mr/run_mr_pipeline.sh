#!/usr/bin/env bash
# ==============================================================================
# Run the full UKB-hormone -> FinnGen R13 clinical insomnia MR pipeline from
# scratch (Figure 5 & Extended Data Fig. 6). Within-cohort UKB insomnia is
# excluded.
#
# Required environment variables:
#   SLEEP_MENOPAUSE_DIR  output root (remade_figures/ is written here)
#   MR_RAW_DIR           GWAS summary statistics + eur_w_ld_chr/
#   MR_DATA_DIR          folder with gwascat/GCST9001210{2,12}_buildGRCh37.tsv.gz
#   MR_R13_CACHE_DIR     FinnGen R13 working directory
#   PLINK_BIN            PLINK 1.9 binary
#   LD_EUR_BFILE         1000G Phase 3 EUR PLINK prefix (GRCh37)
# ==============================================================================
set -euo pipefail
RSCRIPT="${RSCRIPT:-Rscript}"
PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SLEEP_MENOPAUSE_DIR}/remade_figures/logs"
mkdir -p "$LOG_DIR"

if [ "${FRESH:-1}" = "1" ]; then
  echo "Clearing working directory: $MR_R13_CACHE_DIR"
  rm -rf "$MR_R13_CACHE_DIR"
fi

"$RSCRIPT" "$HERE/03_run_mr_finngen_r13.R" > "$LOG_DIR/03_r13_mr.log" 2>&1 || { echo "03 failed, see $LOG_DIR/03_r13_mr.log"; exit 1; }
echo "03 (FinnGen R13 forward/reverse MR + MVMR tables) done"
"$PYTHON" "$HERE/04_run_r13_coloc_mvmr_ldsc.py" > "$LOG_DIR/04_r13_mvmr_ldsc_coloc.log" 2>&1 || { echo "04 failed, see $LOG_DIR/04_r13_mvmr_ldsc_coloc.log"; exit 1; }
echo "04 (FinnGen R13 LDSC, covariance-aware MVMR, coloc.abf) done"
"$PYTHON" "$HERE/../figures/make_fig5_mr.py" > "$LOG_DIR/fig5.log" 2>&1 || { echo "Fig 5 failed"; exit 1; }
"$PYTHON" "$HERE/../figures/make_suppl_fig6_mr_validation.py" > "$LOG_DIR/sfig6.log" 2>&1 || { echo "Extended Data Fig 6 failed"; exit 1; }
echo "Figures done."
