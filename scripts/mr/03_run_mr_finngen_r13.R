#!/usr/bin/env Rscript
# ==============================================================================
# Upgraded Zero-Overlap MR Validation on FinnGen R13 F5_INSOMNIA
#   Combines our gold-standard MR technical settings:
#     - Selection:  p < 5e-8, action = 2 harmonisation
#     - Clumping:   r2 < 0.001, 10 Mb (plus r2 < 0.01 EUR sensitivity comparison)
#     - Reference:  1000 Genomes Phase 3 EUR (n = 503, ancestry-matched)
#     - Proxies:    EUR r2 >= 0.8 within +/-500 kb, proxy must be p < 5e-8 in
#                   exposure and replaces missing SNP on BOTH sides
#   With the high-value additions from testosterone_insomnia_mr.R:
#     - FinnGen R13 F5_INSOMNIA (zero-overlap outcome; R12 is a subset of R13
#       and is no longer used)
#     - Male T & Sex-combined T negative/specificity controls (Ruth 2020)
#     - Leave-one-out IVW + MR-PRESSO (10,000 draws for headline exposures;
#       fixed seed set immediately before every MR-PRESSO / weighted-median
#       call so results do not depend on run order or cache state)
#     - SHBG +/-250 kb AND +/-2 Mb + BMI-GWS + SHBG-GWS exclusions
#     - SHBG is used only as a second exposure in MVMR and as a pleiotropy
#       filter; it is not analysed as a univariable exposure
#     - Reverse MR (FinnGen R13 F5_INSOMNIA -> testosterone & BMI)
#     - Exports +/-250 kb locus slices for exact coloc.abf + MVMR/LDSC tables
#
# 2026-12 fixes:
#     - FinnGen multi-allelic sites: all rows per rsID are kept and the outcome
#       row whose alleles match the exposure instrument is used (previously the
#       most significant row was kept, which could be a different alt allele)
#     - Caches carry a signature (input files, sizes, settings); a stale cache
#       is rebuilt automatically
#     - Writes univ_harm_BioT_FG_R13.tsv (needed by make_fig5_mr.py)
#
# Never modifies original project files.
# Outputs -> remade_figures/data_cache/mr_r13_*.tsv
# ==============================================================================

suppressPackageStartupMessages({
  library(TwoSampleMR)
  library(ieugwasr)
  library(MRPRESSO)
  library(data.table)
  library(dplyr)
})

SEED <- 20261222L
set.seed(SEED)
options(datatable.showProgress = FALSE)
CACHE_VERSION <- "2026-12-26.1"

BASE_DIR  <- Sys.getenv("SLEEP_MENOPAUSE_DIR", ".")
RAW_DIR   <- Sys.getenv("MR_RAW_DIR", "./data/mr_raw")
# Ruth et al. GRCh37 female BioT / Total T files (GWAS Catalog originals)
MR_DATA   <- Sys.getenv("MR_DATA_DIR", file.path(BASE_DIR, "mr_reproduction/data"))
CACHE_DIR <- Sys.getenv("MR_R13_CACHE_DIR", "./cache/mr_r13")
OUT_DIR   <- file.path(BASE_DIR, "remade_figures/data_cache")
dir.create(CACHE_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(OUT_DIR,   showWarnings = FALSE, recursive = TRUE)

PLINK <- Sys.getenv("PLINK_BIN", Sys.which("plink"))
BFILE <- Sys.getenv("LD_EUR_BFILE", path.expand("~/.cache/mr_ld1kg/EUR"))
stopifnot(file.exists(PLINK), file.exists(paste0(BFILE, ".bed")))

# ---- Load 1000G EUR .bim (GRCh37) --------------------------------------------
message("[1/7] Loading 1000G EUR .bim ...")
bim <- fread(paste0(BFILE, ".bim"), header = FALSE,
             col.names = c("chr", "rsid", "cm", "pos", "a1", "a2"))
bim[, chr := as.character(chr)]
bim[, key := paste(chr, pos, sep = ":")]
setkey(bim, key)

# ---- Helpers: auto-detecting Ruth (GRCh37 or harmonised GRCh38) & Neale ------
load_ruth <- function(path, N_val, label) {
  message("  Reading Ruth GWAS: ", label)
  hdr <- names(fread(path, nrows = 0))
  snp_col <- if ("variant_id" %in% hdr) "variant_id" else "hm_rsid"
  # Detect whether file is GRCh38 harmonised vs GRCh37
  is_hm <- ("hm_rsid" %in% hdr) && !("variant_id" %in% hdr)
  chr_col <- if (is_hm && "hm_chrom" %in% hdr) "hm_chrom" else "chromosome"
  pos_col <- if (is_hm && "hm_pos" %in% hdr) "hm_pos" else "base_pair_location"
  ea_col  <- if (is_hm && "hm_effect_allele" %in% hdr) "hm_effect_allele" else "effect_allele"
  oa_col  <- if (is_hm && "hm_other_allele" %in% hdr) "hm_other_allele" else "other_allele"
  eaf_col <- if (is_hm && "hm_effect_allele_frequency" %in% hdr) "hm_effect_allele_frequency" else "effect_allele_frequency"
  b_col   <- if (is_hm && "hm_beta" %in% hdr) "hm_beta" else "beta"
  dt <- fread(path, select = c(snp_col, chr_col, pos_col, ea_col, oa_col, eaf_col, b_col, "standard_error", "p_value"))
  setnames(dt, c("SNP", "chr", "pos", "effect_allele", "other_allele", "eaf", "beta", "se", "pval"))
  dt[, chr := as.character(chr)]
  dt[, pos := as.integer(pos)]
  dt[, pval := suppressWarnings(as.numeric(pval))]
  dt <- dt[grepl("^rs", SNP) & !is.na(beta) & !is.na(se) & se > 0 & !is.na(pval)]
  dt[, pval := pmax(pval, 1e-300)]
  dt[, `:=`(effect_allele = toupper(effect_allele), other_allele = toupper(other_allele), N = N_val)]
  dt[, build := if (is_hm) "GRCh38" else "GRCh37"]
  dt
}

load_neale <- function(path, label) {
  message("  Reading Neale GWAS: ", label)
  dt <- fread(path, select = c("variant", "minor_allele", "minor_AF", "low_confidence_variant",
                               "n_complete_samples", "beta", "se", "pval"))
  dt <- dt[low_confidence_variant == FALSE & !is.na(beta) & !is.na(se) & se > 0]
  dt[, c("chr", "pos", "other_allele", "effect_allele") := tstrsplit(variant, ":", fixed = TRUE)]
  dt[, pos := as.integer(pos)]
  dt[, eaf := fifelse(minor_allele == effect_allele, minor_AF, 1 - minor_AF)]
  dt[, pval := pmax(as.numeric(pval), 1e-300)]
  dt[, key := paste(chr, pos, sep = ":")]
  dt[, N := as.numeric(n_complete_samples)]
  dt[, build := "GRCh37"]
  dt[, c("variant", "minor_allele", "minor_AF", "low_confidence_variant", "n_complete_samples") := NULL]
  dt
}

# Pick, for each SNP, the outcome row whose alleles match the instrument
# (handles multi-allelic sites with several rows per rsID); ties -> highest MAF.
match_alleles <- function(out_rows, inst) {
  out_rows <- as.data.table(out_rows)
  if (!nrow(out_rows)) return(out_rows)
  ref <- unique(as.data.table(inst)[, .(SNP, ea_ref = toupper(effect_allele), oa_ref = toupper(other_allele))], by = "SNP")
  m <- merge(out_rows, ref, by = "SNP")
  m[, ok_ := (effect_allele == ea_ref & other_allele == oa_ref) | (effect_allele == oa_ref & other_allele == ea_ref)]
  m[, maf_ := pmin(eaf, 1 - eaf)]
  setorder(m, SNP, -ok_, -maf_, na.last = TRUE)
  m <- m[!duplicated(SNP)]
  m[, c("ea_ref", "oa_ref", "ok_", "maf_") := NULL]
  m[]
}

# Cache signature: invalidates cached intermediates when inputs or settings change
cache_signature <- function(files, extra = list()) {
  files <- unique(files)
  list(version = CACHE_VERSION, files = setNames(file.size(files), basename(files)),
       bfile = normalizePath(paste0(BFILE, ".bim"), mustWork = FALSE), extra = extra)
}
read_cache <- function(path, sig) {
  if (!file.exists(path)) return(NULL)
  obj <- readRDS(path)
  if (!identical(obj$.sig, sig)) { message("  Cache stale or unsigned, rebuilding: ", basename(path)); return(NULL) }
  obj
}

map_neale_rsid <- function(dt_sig) {
  m <- merge(dt_sig, bim[, .(key, rsid, a1, a2)], by = "key", allow.cartesian = TRUE)
  m <- m[(effect_allele == a1 & other_allele == a2) | (effect_allele == a2 & other_allele == a1)]
  m <- m[order(pval)][!duplicated(rsid)]
  m[, SNP := rsid]
  m[, c("rsid", "a1", "a2") := NULL]
  m
}

# ---- Step 2: Load & clump exposures on 1000G EUR -----------------------------
message("[2/7] Loading and clumping exposures on 1000G EUR ...")
exp_specs <- list(
  "Bioavailable T (F)"        = list(type = "ruth",  file = file.path(MR_DATA, "gwascat/GCST90012102_buildGRCh37.tsv.gz"), N = 188507),
  "Total T (F)"               = list(type = "ruth",  file = file.path(MR_DATA, "gwascat/GCST90012112_buildGRCh37.tsv.gz"), N = 230454),
  "SHBG (F)"                  = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012107_shbg_female_GRCh37.tsv.gz"),  N = 189473),
  "BMI (F)"                   = list(type = "neale", file = file.path(RAW_DIR, "neale_21001_bmi_female.tsv.bgz"),         N = 193570),
  "Bioavailable T (M)"        = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012103_bioavT_male_GRCh37.tsv.gz"), N = 178782),
  "Total T (M)"               = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012113_totalT_male_GRCh37.tsv.gz"), N = 194453),
  "Bioavailable T (Combined)" = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012104_bioavT_combined_GRCh37.tsv.gz"), N = 382988),
  "Total T (Combined)"        = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012114_totalT_combined_GRCh37.tsv.gz"), N = 425097)
)

# SHBG is loaded (MVMR + pleiotropy filter) but not clumped/analysed as a univariable exposure
NO_UNIVARIABLE <- c("SHBG (F)")
FG13_FILE <- file.path(RAW_DIR, "finngen_R13_F5_INSOMNIA.gz")
input_files <- c(unlist(lapply(exp_specs, `[[`, "file")), FG13_FILE)
stopifnot(all(file.exists(input_files)))

clump_rds <- file.path(CACHE_DIR, "clumped_r13_exposures.rds")
clump_sig <- cache_signature(input_files, list(p = 5e-8, kb = 10000, r2 = c(0.001, 0.01), no_univ = NO_UNIVARIABLE))
clumped_data <- read_cache(clump_rds, clump_sig)
if (!is.null(clumped_data)) {
  message("  Loading cached clumped exposures ...")
} else {
  sig_list     <- list()
  clumped_list <- list()

  for (nm in names(exp_specs)) {
    sp <- exp_specs[[nm]]
    dt <- if (sp$type == "ruth") load_ruth(sp$file, sp$N, nm) else load_neale(sp$file, nm)
    sig <- dt[pval < 5e-8]
    if (sp$type == "neale") sig <- map_neale_rsid(sig)
    sig <- sig[order(pval)][!duplicated(SNP)]
    sig_list[[nm]] <- sig
    message("    ", nm, " [", sig$build[1], "]: ", nrow(sig), " genome-wide sig SNPs")

    r2_grid <- if (nm %in% c("Bioavailable T (F)", "Total T (F)")) c(0.001, 0.01) else c(0.001)
    if (nm %in% NO_UNIVARIABLE) r2_grid <- numeric(0)
    for (r2 in r2_grid) {
      cl <- ld_clump(tibble(rsid = sig$SNP, pval = sig$pval),
                     clump_kb = 10000, clump_r2 = r2, clump_p = 5e-8,
                     plink_bin = PLINK, bfile = BFILE)
      inst <- sig[SNP %in% cl$rsid]
      clumped_list[[paste(nm, r2, sep = "|")]] <- inst
      message("    ", nm, " EUR r2 < ", r2, ": ", nrow(inst), " clumped SNPs")
    }
    rm(dt); gc(FALSE)
  }

  # MVMR union clumped sets at EUR r2 < 0.001 (female exposures)
  mvmr_models <- list(
    "BioT_SHBG"       = c("Bioavailable T (F)", "SHBG (F)"),
    "BioT_BMI"        = c("Bioavailable T (F)", "BMI (F)"),
    "BioT_SHBG_BMI"   = c("Bioavailable T (F)", "SHBG (F)", "BMI (F)"),
    "TotalT_SHBG"     = c("Total T (F)", "SHBG (F)"),
    "TotalT_SHBG_BMI" = c("Total T (F)", "SHBG (F)", "BMI (F)")
  )
  mvmr_snps <- list()
  for (mn in names(mvmr_models)) {
    exps <- mvmr_models[[mn]]
    comb <- rbindlist(lapply(exps, function(e) sig_list[[e]][, .(SNP, chr, pos, effect_allele, other_allele, pval)]),
                      use.names = TRUE)
    comb <- comb[order(pval)][!duplicated(SNP)]
    cl <- ld_clump(tibble(rsid = comb$SNP, pval = comb$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 5e-8,
                   plink_bin = PLINK, bfile = BFILE)
    mvmr_snps[[mn]] <- comb[SNP %in% cl$rsid, .(SNP, chr, pos, effect_allele, other_allele, min_pval = pval)]
    message("    MVMR union [", mn, "] EUR r2 < 0.001: ", nrow(mvmr_snps[[mn]]), " SNPs")
  }

  # Reverse MR instruments from FinnGen R13 F5_INSOMNIA (p < 5e-8 & suggestive p < 1e-6)
  message("  Extracting reverse-MR instruments from FinnGen R13 F5_INSOMNIA ...")
  fg13 <- fread(FG13_FILE,
                select = c("#chrom", "pos", "ref", "alt", "rsids", "pval", "beta", "sebeta", "af_alt"))
  fg13_sig <- fg13[pval < 5e-8 & rsids != "" & !is.na(beta) & sebeta > 0]
  fg13_sig[, SNP := sub(",.*$", "", rsids)]
  fg13_sig <- fg13_sig[grepl("^rs", SNP) & nchar(ref) == 1 & nchar(alt) == 1][order(pval)][!duplicated(SNP)]
  rev_fg13_5e8 <- if (nrow(fg13_sig) > 0) {
    cl <- ld_clump(tibble(rsid = fg13_sig$SNP, pval = fg13_sig$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 5e-8, plink_bin = PLINK, bfile = BFILE)
    fg13_sig[SNP %in% cl$rsid]
  } else data.table()

  fg13_sug <- fg13[pval < 1e-6 & rsids != "" & !is.na(beta) & sebeta > 0]
  fg13_sug[, SNP := sub(",.*$", "", rsids)]
  fg13_sug <- fg13_sug[grepl("^rs", SNP) & nchar(ref) == 1 & nchar(alt) == 1][order(pval)][!duplicated(SNP)]
  rev_fg13_1e6 <- if (nrow(fg13_sug) > 0) {
    cl <- ld_clump(tibble(rsid = fg13_sug$SNP, pval = fg13_sug$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 1e-6, plink_bin = PLINK, bfile = BFILE)
    fg13_sug[SNP %in% cl$rsid]
  } else data.table()
  message("    Reverse FinnGen R13 F5_INSOMNIA: ", nrow(rev_fg13_5e8), " (p<5e-8), ", nrow(rev_fg13_1e6), " (p<1e-6)")
  rm(fg13, fg13_sig, fg13_sug); gc(FALSE)

  clumped_data <- list(
    clumped_list = clumped_list,
    mvmr_models  = mvmr_models,
    mvmr_snps    = mvmr_snps,
    rev_fg13_5e8 = rev_fg13_5e8,
    rev_fg13_1e6 = rev_fg13_1e6,
    .sig         = clump_sig
  )
  saveRDS(clumped_data, clump_rds)
}

# ---- Step 3: Build EUR proxy panel (+/-500 kb, r2 >= 0.8) & extract once -----
extract_rds <- file.path(CACHE_DIR, "extracted_r13_gwas.rds")
extract_sig <- cache_signature(input_files, list(clump = clump_sig, proxy_kb = 500, proxy_r2 = 0.8, coloc_kb = 250))
coloc_files <- file.path(CACHE_DIR, c("coloc_exp_BioT_F.tsv.gz", "coloc_exp_TotalT_F.tsv.gz", "coloc_out_FG_R13.tsv.gz"))
ext <- if (all(file.exists(coloc_files))) read_cache(extract_rds, extract_sig) else NULL
if (!is.null(ext)) {
  message("[3/7] Loading cached extracted SNP stats ...")
} else {
  message("[3/7] Finding 1000G EUR proxies (+/-500 kb, r2 >= 0.8) & extracting from all GWAS ...")
  all_targets <- unique(c(
    unlist(lapply(clumped_data$clumped_list, `[[`, "SNP")),
    unlist(lapply(clumped_data$mvmr_snps,    `[[`, "SNP")),
    clumped_data$rev_fg13_5e8$SNP,
    clumped_data$rev_fg13_1e6$SNP
  ))
  all_targets <- all_targets[grepl("^rs", all_targets)]
  message("  Unique primary target SNPs: ", length(all_targets))

  tf <- tempfile(); writeLines(all_targets, tf)
  system2(PLINK, c("--bfile", BFILE, "--r2", "--ld-snp-list", tf,
                   "--ld-window-kb", 500, "--ld-window", 99999,
                   "--ld-window-r2", 0.8, "--out", tf), stdout = FALSE, stderr = FALSE)
  proxy_tbl <- if (file.exists(paste0(tf, ".ld"))) {
    ld <- fread(paste0(tf, ".ld"))[SNP_A != SNP_B, .(target = SNP_A, proxy = SNP_B, R2)]
    ld[order(target, -R2)]
  } else data.table(target = character(), proxy = character(), R2 = numeric())
  message("  EUR proxy pairs (r2 >= 0.8): ", nrow(proxy_tbl), " covering ", uniqueN(proxy_tbl$target), " targets")

  master_rsids <- unique(c(all_targets, proxy_tbl$proxy))
  master_bim   <- bim[rsid %in% master_rsids, .(SNP = rsid, chr, pos, a1, a2, key)]
  master_keys  <- unique(master_bim$key)

  # Also define +/-250 kb coloc windows around EVERY Female BioT & Total T instrument (r2 < 0.001)
  coloc_leads_biot   <- clumped_data$clumped_list[["Bioavailable T (F)|0.001"]][, .(SNP, chr, pos)]
  coloc_leads_totalt <- clumped_data$clumped_list[["Total T (F)|0.001"]][, .(SNP, chr, pos)]
  coloc_win_rsids    <- character(0)
  coloc_exp_slices   <- list()

  exp_ext <- list()
  for (nm in names(exp_specs)) {
    sp <- exp_specs[[nm]]
    dt <- if (sp$type == "ruth") load_ruth(sp$file, sp$N, nm) else load_neale(sp$file, nm)
    if (sp$type == "ruth") {
      sub <- dt[SNP %in% master_rsids]
    } else {
      sub <- dt[key %in% master_keys]
      sub <- merge(sub, master_bim[, .(key, SNP, a1, a2)], by = "key", allow.cartesian = TRUE)
      sub <- sub[(effect_allele == a1 & other_allele == a2) | (effect_allele == a2 & other_allele == a1)]
      sub <- sub[order(pval)][!duplicated(SNP)]
      sub[, c("a1", "a2") := NULL]
    }
    exp_ext[[nm]] <- sub[, .(SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N, build)]
    message("    Extracted ", nm, ": ", nrow(exp_ext[[nm]]), " SNPs")

    # Slice +/-250 kb coloc windows for Female Bioavailable T & Total T while full dt is in RAM
    if (nm %in% c("Bioavailable T (F)", "Total T (F)")) {
      leads <- if (nm == "Bioavailable T (F)") coloc_leads_biot else coloc_leads_totalt
      setkey(dt, chr, pos)
      win_list <- vector("list", nrow(leads))
      for (i in seq_len(nrow(leads))) {
        L <- leads[i]
        w <- dt[chr == L$chr & pos >= (L$pos - 250000L) & pos <= (L$pos + 250000L),
                .(lead = L$SNP, lead_chr = L$chr, lead_pos = L$pos,
                  SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N)]
        win_list[[i]] <- w
      }
      wdt <- rbindlist(win_list, use.names = TRUE)
      coloc_exp_slices[[nm]] <- wdt
      coloc_win_rsids <- unique(c(coloc_win_rsids, wdt$SNP))
      message("    Coloc +/-250 kb slices for ", nm, ": ", nrow(wdt), " rows across ", nrow(leads), " leads")
    }
    rm(dt); gc(FALSE)
  }

  # Read FinnGen R13 once: extract both master_rsids AND coloc_win_rsids
  all_fg_rsids <- unique(c(master_rsids, coloc_win_rsids))
  out_specs <- list(
    "FinnGen R13 Insomnia" = FG13_FILE
  )
  out_ext  <- list()
  out_meta <- list()
  fg13_coloc_dt <- NULL

  for (onm in names(out_specs)) {
    message("  Reading ", onm, " ...")
    fg <- fread(out_specs[[onm]], select = c("#chrom", "pos", "ref", "alt", "rsids",
                                             "pval", "beta", "sebeta", "af_alt", "af_alt_cases", "af_alt_controls"))
    setnames(fg, c("#chrom", "ref", "alt", "sebeta", "af_alt"),
             c("chr", "other_allele", "effect_allele", "se", "eaf"))
    # Empirically verify case fraction & total N from FinnGen allele frequencies + SEs
    cf_dt <- fg[af_alt_cases > 0.05 & af_alt_controls > 0.05 & abs(af_alt_cases - af_alt_controls) > 0.005]
    phi <- median((cf_dt$eaf - cf_dt$af_alt_controls) / (cf_dt$af_alt_cases - cf_dt$af_alt_controls), na.rm = TRUE)
    neff_dt <- fg[eaf > 0.1 & eaf < 0.9 & se > 0 & abs(beta) < 0.1]
    n_tot_est <- median(1 / (2 * neff_dt$eaf * (1 - neff_dt$eaf) * neff_dt$se^2 * phi * (1 - phi)), na.rm = TRUE)
    ncase_est <- round(n_tot_est * phi)
    nctrl_est <- round(n_tot_est * (1 - phi))
    message(sprintf("    %s empirical case_frac=%.4f, est N_total=%.0f (cases≈%d, controls≈%d)",
                    onm, phi, n_tot_est, ncase_est, nctrl_est))

    target_set <- if (onm == "FinnGen R13 Insomnia") all_fg_rsids else master_rsids
    fg_hit <- fg[rsids %in% target_set]
    fg_com <- fg[grepl(",", rsids, fixed = TRUE)]
    if (nrow(fg_com) > 0) {
      exp_list <- strsplit(fg_com$rsids, ",", fixed = TRUE)
      lens     <- lengths(exp_list)
      all_r    <- unlist(exp_list, use.names = FALSE)
      keep_idx <- which(all_r %in% target_set)
      if (length(keep_idx) > 0) {
        row_idx <- rep(seq_len(nrow(fg_com)), lens)[keep_idx]
        fg_com_hit <- fg_com[row_idx]
        fg_com_hit[, rsids := all_r[keep_idx]]
        fg_hit <- rbindlist(list(fg_hit, fg_com_hit), use.names = TRUE)
      }
    }
    fg_hit[, SNP := rsids]
    fg_hit[, chr := as.character(chr)]
    fg_hit[, pval := pmax(as.numeric(pval), 1e-300)]
    fg_hit[, N := round(n_tot_est)]
    # Keep every allele row per rsID (multi-allelic sites); the row matching the
    # exposure alleles is chosen at harmonisation time (match_alleles)
    fg_hit <- unique(fg_hit[!is.na(beta) & !is.na(se) & se > 0], by = c("SNP", "effect_allele", "other_allele"))

    out_ext[[onm]] <- fg_hit[SNP %in% master_rsids, .(SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N)]
    out_meta[[onm]] <- list(type = "binary", N = round(n_tot_est), ncase = ncase_est, ncontrol = nctrl_est, case_frac = phi)
    if (onm == "FinnGen R13 Insomnia") {
      fg13_coloc_dt <- fg_hit[SNP %in% coloc_win_rsids, .(SNP, effect_allele, other_allele, eaf, beta, se, pval, N)]
    }
    message("    Extracted ", onm, " MR SNPs: ", nrow(out_ext[[onm]]))
    rm(fg, fg_com, fg_hit, cf_dt, neff_dt); gc(FALSE)
  }

  # Save coloc slices for Python exact coloc.abf
  for (nm in names(coloc_exp_slices)) {
    tag <- if (nm == "Bioavailable T (F)") "BioT_F" else "TotalT_F"
    fwrite(coloc_exp_slices[[nm]], file.path(CACHE_DIR, paste0("coloc_exp_", tag, ".tsv.gz")), sep = "\t")
  }
  fwrite(fg13_coloc_dt, file.path(CACHE_DIR, "coloc_out_FG_R13.tsv.gz"), sep = "\t")

  ext <- list(exp_ext = exp_ext, out_ext = out_ext, out_meta = out_meta,
              proxy_tbl = proxy_tbl, master_bim = master_bim, .sig = extract_sig)
  saveRDS(ext, extract_rds)
}

# ---- Step 4: Two-sample MR runner (our exact EUR both-sides proxy design) ----
run_pair <- function(inst_dt, exp_name, out_dt, out_name, out_meta_item,
                     clump_r2, subset_label, exp_full_ext,
                     n_presso = 0L, return_harm = FALSE) {
  present <- inst_dt$SNP %in% out_dt$SNP
  miss    <- inst_dt$SNP[!present]
  n_prox  <- 0L
  used_inst <- copy(inst_dt)

  if (length(miss) > 0 && nrow(ext$proxy_tbl) > 0) {
    px <- ext$proxy_tbl[target %in% miss & proxy %in% out_dt$SNP & proxy %in% exp_full_ext$SNP]
    px <- merge(px, exp_full_ext[, .(proxy = SNP, pval_px = pval)], by = "proxy")
    px <- px[pval_px < 5e-8][order(target, -R2)][!duplicated(target)]
    if (nrow(px) > 0) {
      n_prox <- nrow(px)
      px_rows <- exp_full_ext[SNP %in% px$proxy][order(pval)]
      used_inst <- rbindlist(list(used_inst[!SNP %in% px$target], px_rows), use.names = TRUE, fill = TRUE)
      used_inst <- used_inst[!duplicated(SNP)]
    }
  }
  used_inst <- used_inst[order(pval)][!duplicated(SNP)]

  out_sub <- match_alleles(out_dt[SNP %in% used_inst$SNP], used_inst)
  if (nrow(out_sub) < 3) return(NULL)

  exp_dat <- format_data(as.data.frame(used_inst), type = "exposure",
                         snp_col = "SNP", beta_col = "beta", se_col = "se",
                         eaf_col = "eaf", effect_allele_col = "effect_allele",
                         other_allele_col = "other_allele", pval_col = "pval",
                         samplesize_col = "N")
  exp_dat$exposure <- exp_name

  out_dat <- format_data(as.data.frame(out_sub), type = "outcome",
                         snp_col = "SNP", beta_col = "beta", se_col = "se",
                         eaf_col = "eaf", effect_allele_col = "effect_allele",
                         other_allele_col = "other_allele", pval_col = "pval",
                         samplesize_col = "N")
  out_dat$outcome <- out_name
  if (out_meta_item$type == "binary") {
    out_dat$ncase.outcome      <- out_meta_item$ncase
    out_dat$ncontrol.outcome   <- out_meta_item$ncontrol
    out_dat$prevalence.outcome <- out_meta_item$case_frac
    out_dat$units.outcome      <- "log odds"
  }

  harm <- suppressMessages(harmonise_data(exp_dat, out_dat, action = 2))
  hk   <- harm[harm$mr_keep, ]
  K    <- nrow(hk)
  if (K < 3) return(NULL)

  F_vec  <- (hk$beta.exposure / hk$se.exposure)^2
  maf    <- pmin(hk$eaf.exposure, 1 - hk$eaf.exposure, na.rm = TRUE)
  R2     <- sum(2 * maf * (1 - maf) * hk$beta.exposure^2, na.rm = TRUE)
  mean_F <- mean(F_vec, na.rm = TRUE)
  min_F  <- min(F_vec, na.rm = TRUE)

  set.seed(SEED)  # weighted-median bootstrap SE
  mr_res    <- suppressMessages(mr(harm, method_list = c("mr_ivw", "mr_weighted_median", "mr_egger_regression")))
  egger_int <- suppressMessages(mr_pleiotropy_test(harm))
  het       <- suppressMessages(mr_heterogeneity(harm))
  Q_ivw     <- het$Q[het$method == "Inverse variance weighted"]
  Q_p       <- het$Q_pval[het$method == "Inverse variance weighted"]
  if (!length(Q_ivw)) { Q_ivw <- NA_real_; Q_p <- NA_real_ }

  st <- tryCatch(suppressMessages(directionality_test(harm)), error = function(e) NULL)
  st_dir <- if (!is.null(st)) st$correct_causal_direction else NA
  st_p   <- if (!is.null(st)) st$steiger_pval else NA_real_

  bx_pos <- abs(hk$beta.exposure); sx <- hk$se.exposure
  gbar   <- sum(bx_pos / (sx^2)) / sum(1 / (sx^2))
  Qgx    <- sum(((bx_pos - gbar)^2) / (sx^2))
  i2_gx  <- max(0, (Qgx - (K - 1)) / Qgx)

  pr_b <- NA_real_; pr_se <- NA_real_; pr_p <- NA_real_; pr_glob_p <- NA_character_; pr_nout <- 0L
  if (n_presso > 0L && K >= 6) {
    set.seed(SEED)  # MR-PRESSO simulated null distribution
    pr <- tryCatch(
      MRPRESSO::mr_presso(BetaOutcome = "beta.outcome", BetaExposure = "beta.exposure",
                          SdOutcome = "se.outcome", SdExposure = "se.exposure",
                          OUTLIERtest = TRUE, DISTORTIONtest = TRUE, data = hk,
                          NbDistribution = n_presso, SignifThreshold = 0.05),
      error = function(e) NULL
    )
    if (!is.null(pr)) {
      pm <- pr$`Main MR results`
      pr_glob_p <- as.character(pr$`MR-PRESSO results`$`Global Test`$Pvalue)
      ot <- pr$`MR-PRESSO results`$`Outlier Test`
      outl <- if (is.data.frame(ot) && "Pvalue" %in% names(ot)) {
        pv <- as.character(ot$Pvalue)
        which(grepl("^<", pv) | suppressWarnings(as.numeric(sub("<", "", pv))) <= 0.05)
      } else integer(0)
      pr_nout <- length(outl)
      if (pr_nout > 0 && !is.na(pm$`Causal Estimate`[2])) {
        pr_b <- pm$`Causal Estimate`[2]; pr_se <- pm$Sd[2]; pr_p <- pm$`P-value`[2]
      } else {
        pr_b <- pm$`Causal Estimate`[1]; pr_se <- pm$Sd[1]; pr_p <- pm$`P-value`[1]
      }
    }
  }

  out_rows <- mr_res %>%
    transmute(
      exposure = exp_name, outcome = out_name, clump_r2 = clump_r2, subset = subset_label,
      method = recode(method,
                      "Inverse variance weighted" = "IVW",
                      "Weighted median"           = "Weighted median",
                      "MR Egger"                  = "MR-Egger"),
      nsnp = nsnp, n_proxies = n_prox, b = b, se = se, pval = pval
    )
  if (!is.na(pr_b)) {
    out_rows <- bind_rows(out_rows, tibble(
      exposure = exp_name, outcome = out_name, clump_r2 = clump_r2, subset = subset_label,
      method = "MR-PRESSO", nsnp = K - pr_nout, n_proxies = n_prox,
      b = pr_b, se = pr_se, pval = pr_p
    ))
  }

  eg_int_val <- if (is.data.frame(egger_int) && nrow(egger_int) > 0) egger_int$egger_intercept[1] else NA_real_
  eg_int_p   <- if (is.data.frame(egger_int) && nrow(egger_int) > 0) egger_int$pval[1] else NA_real_

  res_df <- out_rows %>%
    mutate(
      OR = if (out_meta_item$type == "binary") exp(b) else NA_real_,
      OR_lo = if (out_meta_item$type == "binary") exp(b - 1.96 * se) else NA_real_,
      OR_hi = if (out_meta_item$type == "binary") exp(b + 1.96 * se) else NA_real_,
      lo = b - 1.96 * se, hi = b + 1.96 * se,
      mean_F = mean_F, min_F = min_F, R2_pct = 100 * R2,
      Q_ivw = Q_ivw, Q_pval = Q_p,
      egger_int = eg_int_val, egger_int_p = eg_int_p,
      I2_GX = i2_gx, presso_global_p = pr_glob_p, presso_n_outliers = pr_nout,
      steiger_correct = st_dir, steiger_p = st_p
    )
  if (return_harm) return(list(res = res_df, harm = harm, inst = used_inst))
  res_df
}

# ---- Step 5: Run Forward MR across all 8 exposures + sensitivity subsets -----
message("[4/7] Running forward MR on FinnGen R13 ...")
fwd_rows <- list()
loo_rows <- list()
shbg_ext <- ext$exp_ext[["SHBG (F)"]]
bmi_ext  <- ext$exp_ext[["BMI (F)"]]
bmi_sig_snps  <- bmi_ext[pval < 5e-8]$SNP
shbg_sig_snps <- shbg_ext[pval < 5e-8]$SNP

for (key_cl in names(clumped_data$clumped_list)) {
  parts    <- strsplit(key_cl, "|", fixed = TRUE)[[1]]
  exp_name <- parts[1]
  clump_r2 <- as.numeric(parts[2])
  inst     <- clumped_data$clumped_list[[key_cl]]
  bld      <- inst$build[1]

  # SHBG gene coordinates: GRCh37 7,533,733-7,536,805; GRCh38 7,613,946-7,633,469
  shbg_lo_250 <- if (bld == "GRCh38") 7613946L - 250000L else 7533733L - 250000L
  shbg_hi_250 <- if (bld == "GRCh38") 7633469L + 250000L else 7536805L + 250000L

  subsets <- list("All" = inst)
  if (exp_name %in% c("Bioavailable T (F)", "Total T (F)", "SHBG (F)",
                      "Bioavailable T (M)", "Total T (M)",
                      "Bioavailable T (Combined)", "Total T (Combined)") && clump_r2 == 0.001) {
    in_250 <- (inst$chr == "17" & inst$pos >= shbg_lo_250 & inst$pos <= shbg_hi_250)
    if (sum(!in_250) >= 3) subsets[["Excl. SHBG +-250kb"]] <- inst[!in_250]
  }
  if (exp_name %in% c("Bioavailable T (F)", "Total T (F)") && clump_r2 == 0.001) {
    in_2mb <- (inst$chr == "17" & inst$pos >= 5.5e6 & inst$pos <= 9.5e6)
    if (sum(!in_2mb) >= 3) subsets[["Excl. chr17 SHBG +-2Mb"]] <- inst[!in_2mb]
    if (sum(in_2mb)  >= 3) subsets[["Cis-SHBG only"]]          <- inst[in_2mb]
    inst_no_bmi  <- inst[!SNP %in% bmi_sig_snps]
    inst_no_shbg <- inst[!SNP %in% shbg_sig_snps]
    inst_clean   <- inst[!(SNP %in% bmi_sig_snps | SNP %in% shbg_sig_snps)]
    if (nrow(inst_no_bmi)  >= 3) subsets[["Excl. BMI GWS SNPs"]]        <- inst_no_bmi
    if (nrow(inst_no_shbg) >= 3) subsets[["Excl. SHBG GWS SNPs"]]       <- inst_no_shbg
    if (nrow(inst_clean)   >= 3) subsets[["Excl. SHBG & BMI GWS SNPs"]] <- inst_clean
  }

  for (onm in names(ext$out_ext)) {
    for (sub_nm in names(subsets)) {
      # Run 10,000-draw MR-PRESSO on headline R13 Female BioT/TotalT (All), 2,000 draws on Male/Combined All
      n_pr <- 0L
      if (onm == "FinnGen R13 Insomnia" && sub_nm == "All" && clump_r2 == 0.001) {
        if (exp_name %in% c("Bioavailable T (F)", "Total T (F)")) n_pr <- 10000L
        else if (exp_name %in% c("Bioavailable T (M)", "Total T (M)", "Bioavailable T (Combined)", "Total T (Combined)")) n_pr <- 2000L
      }
      want_loo <- (onm == "FinnGen R13 Insomnia" && sub_nm == "All" && clump_r2 == 0.001 &&
                   exp_name %in% c("Bioavailable T (F)", "Total T (F)"))
      out_obj <- run_pair(
        inst_dt = subsets[[sub_nm]], exp_name = exp_name,
        out_dt = ext$out_ext[[onm]], out_name = onm, out_meta_item = ext$out_meta[[onm]],
        clump_r2 = clump_r2, subset_label = sub_nm,
        exp_full_ext = ext$exp_ext[[exp_name]],
        n_presso = n_pr, return_harm = want_loo
      )
      if (is.null(out_obj)) next
      if (want_loo) {
        fwd_rows[[length(fwd_rows) + 1]] <- out_obj$res
        if (exp_name == "Bioavailable T (F)") {
          # SNP-level harmonised table for Figure 5C
          hk_dt <- as.data.table(out_obj$harm)[mr_keep == TRUE]
          pos_dt <- unique(out_obj$inst[, .(SNP, chr, pos)], by = "SNP")
          u13 <- merge(hk_dt[, .(SNP, beta_BioT = beta.exposure, se_BioT = se.exposure,
                                 beta_FG_R13 = beta.outcome, se_FG_R13 = se.outcome)], pos_dt, by = "SNP", sort = FALSE)
          fwrite(u13, file.path(CACHE_DIR, "univ_harm_BioT_FG_R13.tsv"), sep = "\t")
        }
        loo_dt <- as.data.table(suppressMessages(mr_leaveoneout(out_obj$harm)))[SNP != "All"]
        loo_dt[, `:=`(exposure = exp_name, outcome = onm)]
        loo_rows[[length(loo_rows) + 1]] <- loo_dt
      } else {
        fwd_rows[[length(fwd_rows) + 1]] <- out_obj
      }
    }
    message("    done: ", exp_name, " (r2<", clump_r2, ") -> ", onm)
  }
}

# ---- Step 6: Reverse MR (FinnGen R13 F5_INSOMNIA -> Hormones & BMI) ----------
message("[5/7] Running reverse MR (FinnGen R13 F5_INSOMNIA -> testosterone & BMI) ...")
prep_rev <- function(dt) {
  d <- copy(dt)
  if (!nrow(d)) return(d)
  setnames(d, c("#chrom", "ref", "alt", "sebeta", "af_alt"),
           c("chr", "other_allele", "effect_allele", "se", "eaf"), skip_absent = TRUE)
  d[, N := ext$out_meta[["FinnGen R13 Insomnia"]]$N]
  d
}
rev_sources <- list(
  "FinnGen R13 Insomnia (p<5e-8)" = prep_rev(clumped_data$rev_fg13_5e8),
  "FinnGen R13 Insomnia (p<1e-6)" = prep_rev(clumped_data$rev_fg13_1e6)
)
rev_rows <- list()
for (rnm in names(rev_sources)) {
  r_inst <- rev_sources[[rnm]]
  if (nrow(r_inst) < 3) { message("  Skip ", rnm, " (only ", nrow(r_inst), " SNPs)"); next }
  for (enm in c("Bioavailable T (F)", "Total T (F)", "BMI (F)", "Bioavailable T (M)", "Total T (M)")) {
    meta_c <- list(type = "continuous", N = median(ext$exp_ext[[enm]]$N, na.rm = TRUE))
    res <- run_pair(
      inst_dt = r_inst, exp_name = rnm,
      out_dt = ext$exp_ext[[enm]], out_name = enm, out_meta_item = meta_c,
      clump_r2 = 0.001, subset_label = "Reverse MR",
      exp_full_ext = r_inst, n_presso = 0L
    )
    if (!is.null(res)) rev_rows[[length(rev_rows) + 1]] <- res
  }
}

# ---- Step 7: Export MVMR tables & results ------------------------------------
message("[6/7] Exporting FinnGen R13 MVMR union tables & MR results ...")
for (mn in names(clumped_data$mvmr_models)) {
  snps_dt <- clumped_data$mvmr_snps[[mn]]
  ref_tbl <- snps_dt[, .(SNP, chr, pos, ea = effect_allele, oa = other_allele)]
  align_to_ref <- function(dt, prefix) {
    m <- merge(ref_tbl, dt[, .(SNP, effect_allele, other_allele, eaf, beta, se, pval)], by = "SNP",
               all.x = TRUE, allow.cartesian = TRUE)
    # Multi-allelic: keep the allele-matching row per SNP
    m[, ok_ := (effect_allele == ea & other_allele == oa) | (effect_allele == oa & other_allele == ea)]
    m[is.na(ok_), ok_ := FALSE]
    setorder(m, SNP, -ok_)
    m <- m[!duplicated(SNP)]
    m <- m[match(ref_tbl$SNP, m$SNP)]
    same <- (m$effect_allele == m$ea & m$other_allele == m$oa)
    flip <- (m$effect_allele == m$oa & m$other_allele == m$ea)
    b_al <- ifelse(same, m$beta, ifelse(flip, -m$beta, NA_real_))
    s_al <- ifelse(same | flip, m$se, NA_real_)
    p_al <- ifelse(same | flip, m$pval, NA_real_)
    e_al <- ifelse(same, m$eaf, ifelse(flip, 1 - m$eaf, NA_real_))
    pal <- (m$ea %in% c("A","T") & m$oa %in% c("A","T")) | (m$ea %in% c("C","G") & m$oa %in% c("C","G"))
    amb <- pal & !is.na(e_al) & (e_al > 0.42 & e_al < 0.58)
    b_al[amb] <- NA_real_; s_al[amb] <- NA_real_
    out <- data.table(SNP = m$SNP)
    out[[paste0("beta_", prefix)]] <- b_al
    out[[paste0("se_",   prefix)]] <- s_al
    out[[paste0("pval_", prefix)]] <- p_al
    out
  }
  tab <- copy(ref_tbl)
  for (enm in c("Bioavailable T (F)", "Total T (F)", "SHBG (F)", "BMI (F)")) {
    tag <- switch(enm, "Bioavailable T (F)" = "BioT", "Total T (F)" = "TotalT", "SHBG (F)" = "SHBG", "BMI (F)" = "BMI")
    tab <- merge(tab, align_to_ref(ext$exp_ext[[enm]], tag), by = "SNP", sort = FALSE)
  }
  tab <- merge(tab, align_to_ref(ext$out_ext[["FinnGen R13 Insomnia"]], "FG_R13"), by = "SNP", sort = FALSE)
  fwrite(tab, file.path(CACHE_DIR, paste0("mvmr_r13_", mn, ".tsv")), sep = "\t")
}

# Save outcome metadata for Python meta-analysis & coloc
meta_dt <- rbindlist(lapply(names(ext$out_meta), function(k) {
  m <- ext$out_meta[[k]]
  data.table(outcome = k, N = m$N, ncase = m$ncase, ncontrol = m$ncontrol, case_frac = m$case_frac)
}))
fwrite(meta_dt, file.path(CACHE_DIR, "finngen_meta.tsv"), sep = "\t")

fwd_df <- bind_rows(fwd_rows)
loo_df <- if (length(loo_rows)) rbindlist(loo_rows, use.names = TRUE) else data.table()
rev_df <- if (length(rev_rows)) bind_rows(rev_rows) else tibble()

fwrite(fwd_df, file.path(OUT_DIR, "mr_r13_forward.tsv"), sep = "\t")
fwrite(loo_df, file.path(OUT_DIR, "mr_r13_loo.tsv"),     sep = "\t")
fwrite(rev_df, file.path(OUT_DIR, "mr_r13_reverse.tsv"), sep = "\t")

message("\n[7/7] ==================== FINNGEN R13 HEADLINE SUMMARY (EUR, r2 < 0.001) ====================")
print(as.data.frame(
  fwd_df %>% filter(outcome == "FinnGen R13 Insomnia", subset == "All", clump_r2 == 0.001) %>%
    select(exposure, method, nsnp, n_proxies, OR, OR_lo, OR_hi, pval, mean_F, egger_int_p, presso_n_outliers, presso_global_p)
), digits = 4, row.names = FALSE)

message("\n==================== SENSITIVITY SUBSETS (FEMALE T -> FINNGEN R13, IVW & WM) ====================")
print(as.data.frame(
  fwd_df %>% filter(outcome == "FinnGen R13 Insomnia", exposure %in% c("Bioavailable T (F)", "Total T (F)"),
                    method %in% c("IVW", "Weighted median")) %>%
    select(exposure, clump_r2, subset, method, nsnp, OR, OR_lo, OR_hi, pval)
), digits = 4, row.names = FALSE)

if (nrow(loo_df) > 0) {
  message("\n==================== LEAVE-ONE-OUT SUMMARY (FINNGEN R13, EUR r2 < 0.001) ====================")
  for (ex in unique(loo_df$exposure)) {
    sub <- loo_df[exposure == ex]
    cat(sprintf("  %-20s K=%d | OR %.3f..%.3f | p %.4g..%.4g | p<0.05 in %d/%d\n",
                ex, nrow(sub), exp(min(sub$b)), exp(max(sub$b)), min(sub$p), max(sub$p),
                sum(sub$p < 0.05), nrow(sub)))
  }
}

if (nrow(rev_df) > 0) {
  message("\n==================== REVERSE MR (FINNGEN R13 -> HORMONES & BMI) ====================")
  print(as.data.frame(
    rev_df %>% filter(method %in% c("IVW", "Weighted median")) %>%
      select(exposure, outcome, method, nsnp, b, se, pval)
  ), digits = 4, row.names = FALSE)
}
message("\nDone! Saved mr_r13_{forward,loo,reverse}.tsv")
