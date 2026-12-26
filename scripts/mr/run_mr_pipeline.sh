#!/usr/bin/env bash
# ==============================================================================
# Run the full MR pipeline from scratch (Figure 5 & Suppl. Fig. 6).
#
# Required environment variables (see README):
#   SLEEP_MENOPAUSE_DIR  output root (remade_figures/ is written here)
#   MR_RAW_DIR           GWAS summary statistics + eur_w_ld_chr/
#   MR_DATA_DIR          folder with gwascat/GCST9001210{2,12}_buildGRCh37.tsv.gz
#                        and neale/1200.gwas.imputed_v3.both_sexes.tsv.bgz
#   MR_CACHE_DIR         UKB / FinnGen validation cache
#   MR_R13_CACHE_DIR     FinnGen R13 cache
#   PLINK_BIN            PLINK 1.9 binary
#   LD_EUR_BFILE         1000G Phase 3 EUR PLINK prefix (GRCh37)
# Optional:
#   RSCRIPT, PYTHON      interpreters (default: Rscript, python)
#   FRESH=1              delete both caches first (default 1)
# ==============================================================================
set -euo pipefail
RSCRIPT="${RSCRIPT:-Rscript}"
PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SLEEP_MENOPAUSE_DIR}/remade_figures/logs"
mkdir -p "$LOG_DIR"

if [ "${FRESH:-1}" = "1" ]; then
  echo "Clearing caches: $MR_CACHE_DIR $MR_R13_CACHE_DIR"
  rm -rf "$MR_CACHE_DIR" "$MR_R13_CACHE_DIR"
fi

# 01 (UKB / FinnGen validation) and 03 (FinnGen R13 main) are independent
"$RSCRIPT" "$HERE/01_run_mr_ukb_and_finngen_validation.R" > "$LOG_DIR/01.log" 2>&1 &
p1=$!
"$RSCRIPT" "$HERE/03_run_mr_finngen_r13.R" > "$LOG_DIR/03.log" 2>&1 &
p3=$!
wait $p1 || { echo "01 failed, see $LOG_DIR/01.log"; exit 1; }
echo "01 done"
"$PYTHON" "$HERE/02_run_mrlap_ldsc_mvmr.py" > "$LOG_DIR/02.log" 2>&1 || { echo "02 failed"; exit 1; }
echo "02 done"
wait $p3 || { echo "03 failed, see $LOG_DIR/03.log"; exit 1; }
echo "03 done"
"$PYTHON" "$HERE/04_run_r13_coloc_mvmr_ldsc.py" > "$LOG_DIR/04.log" 2>&1 || { echo "04 failed"; exit 1; }
echo "04 done"
"$PYTHON" "$HERE/../figures/make_fig5_mr.py" > "$LOG_DIR/fig5.log" 2>&1 || { echo "Fig 5 failed"; exit 1; }
"$PYTHON" "$HERE/../figures/make_suppl_fig6_mr_validation.py" > "$LOG_DIR/sfig6.log" 2>&1 || { echo "Suppl Fig 6 failed"; exit 1; }
echo "Figures done. Session info:"
"$RSCRIPT" -e 'for (p in c("TwoSampleMR","ieugwasr","MRPRESSO","data.table","dplyr")) cat(p, as.character(packageVersion(p)), "\n"); cat(R.version.string, "\n")' | tee "$LOG_DIR/versions.txt"
"$PYTHON" -c 'import sys,numpy,pandas,scipy,matplotlib; print(sys.version.split()[0], "numpy", numpy.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__, "matplotlib", matplotlib.__version__)' | tee -a "$LOG_DIR/versions.txt"
