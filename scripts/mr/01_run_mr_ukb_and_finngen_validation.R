#!/usr/bin/env Rscript
# ==============================================================================
# Comprehensive MR Validation Suite for Female Testosterone -> Insomnia
#   Addresses all 4 core MR vulnerabilities:
#     1) Sample overlap (zero-overlap FinnGen R13 F5_INSOMNIA & SLEEP; R12 is a
#        subset of R13 and is no longer used)
#     2) Sex mismatch (sex-matched UKB Female 1200 vs Male 1200 negative control)
#     3) Strict independent clumping (r2 < 0.001) vs LD-correlated IVW (r2 < 0.3)
#     4) Chr17 SHBG locus & BMI pleiotropy (locus-stratified + GWAS-filtered MR +
#        MVMR union instrument extraction + bidirectional reverse MR)
#   SHBG is used only as a second exposure in MVMR and as a pleiotropy filter;
#   it is not analysed as a univariable exposure.
#
# 2026-12 fixes: FinnGen multi-allelic rows matched on alleles (not on the most
# significant row); Ruth alleles upper-cased and non-numeric p dropped; seeds
# set before every bootstrap call; caches signed against inputs/settings.
#
# Never modifies original mr_reproduction/ files.
# Outputs -> remade_figures/data_cache/mr_validation_*.tsv
# ==============================================================================

suppressPackageStartupMessages({
  library(TwoSampleMR)
  library(ieugwasr)
  library(MRPRESSO)
  library(data.table)
  library(dplyr)
})

SEED <- 2026L
set.seed(SEED)
options(datatable.showProgress = FALSE)
CACHE_VERSION <- "2026-12-26.1"

BASE_DIR   <- Sys.getenv("SLEEP_MENOPAUSE_DIR", ".")
MR_DATA    <- Sys.getenv("MR_DATA_DIR", file.path(BASE_DIR, "mr_reproduction/data"))
RAW_DIR    <- Sys.getenv("MR_RAW_DIR", "./data/mr_raw")
CACHE_DIR  <- Sys.getenv("MR_CACHE_DIR", "./cache/mr_validation")
OUT_DIR    <- file.path(BASE_DIR, "remade_figures/data_cache")
dir.create(CACHE_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(OUT_DIR,   showWarnings = FALSE, recursive = TRUE)

PLINK <- Sys.getenv("PLINK_BIN", Sys.which("plink"))
BFILE <- Sys.getenv("LD_EUR_BFILE", path.expand("~/.cache/mr_ld1kg/EUR"))
stopifnot(file.exists(PLINK), file.exists(paste0(BFILE, ".bed")))

N_PRESSO <- 1000L

# ---- Load 1000G EUR bim (GRCh37) for Neale rsID mapping & LD matrix ----------
message("[1/6] Loading 1000G EUR .bim ...")
bim <- fread(paste0(BFILE, ".bim"), header = FALSE,
             col.names = c("chr", "rsid", "cm", "pos", "a1", "a2"))
bim[, chr := as.character(chr)]
bim[, key := paste(chr, pos, sep = ":")]
setkey(bim, key)

# ---- Helper: load Ruth 2020 or Neale GWAS into uniform GRCh37 schema ---------
load_ruth <- function(path, N_val, label) {
  message("  Reading Ruth GWAS: ", label)
  dt <- fread(path, select = c("variant_id", "chromosome", "base_pair_location",
                               "effect_allele", "other_allele",
                               "effect_allele_frequency", "beta", "standard_error", "p_value"))
  setnames(dt, c("variant_id", "chromosome", "base_pair_location", "standard_error", "p_value",
                 "effect_allele_frequency"),
           c("SNP", "chr", "pos", "se", "pval", "eaf"))
  dt[, chr := as.character(chr)]
  dt[, pval := suppressWarnings(as.numeric(pval))]
  dt <- dt[grepl("^rs", SNP) & !is.na(beta) & !is.na(se) & se > 0 & !is.na(pval)]
  dt[, pval := pmax(pval, 1e-300)]
  dt[, `:=`(effect_allele = toupper(effect_allele), other_allele = toupper(other_allele))]
  dt[, key := paste(chr, pos, sep = ":")]
  dt[, N := N_val]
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
  dt[, c("variant", "minor_allele", "minor_AF", "low_confidence_variant", "n_complete_samples") := NULL]
  dt
}

# Pick, for each SNP, the outcome row whose alleles match the instrument
# (multi-allelic sites have several rows per rsID); ties -> highest MAF.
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

# ---- Step 2: Load 4 exposures & clump instruments ----------------------------
message("[2/6] Loading and clumping female exposures ...")
exp_specs <- list(
  "Bioavailable T (F)" = list(type = "ruth",  file = file.path(MR_DATA, "gwascat/GCST90012102_buildGRCh37.tsv.gz"), N = 188507),
  "Total T (F)"        = list(type = "ruth",  file = file.path(MR_DATA, "gwascat/GCST90012112_buildGRCh37.tsv.gz"), N = 230454),
  "SHBG (F)"           = list(type = "ruth",  file = file.path(RAW_DIR, "GCST90012107_shbg_female_GRCh37.tsv.gz"),  N = 189473),
  "BMI (F)"            = list(type = "neale", file = file.path(RAW_DIR, "neale_21001_bmi_female.tsv.bgz"),         N = 193570)
)

NO_UNIVARIABLE <- c("SHBG (F)")
out_specs <- list(
  "FinnGen R13 Insomnia"     = list(type = "finngen", file = file.path(RAW_DIR, "finngen_R13_F5_INSOMNIA.gz")),
  "FinnGen R13 Sleep Dis."   = list(type = "finngen", file = file.path(RAW_DIR, "finngen_R13_SLEEP.gz")),
  "UKB Insomnia (Female)"    = list(type = "neale",   file = file.path(RAW_DIR, "neale_1200_female.tsv.bgz")),
  "UKB Insomnia (Male)"      = list(type = "neale",   file = file.path(RAW_DIR, "neale_1200_male.tsv.bgz")),
  "UKB Insomnia (Both)"      = list(type = "neale",   file = file.path(MR_DATA, "neale/1200.gwas.imputed_v3.both_sexes.tsv.bgz"))
)
input_files <- c(unlist(lapply(exp_specs, `[[`, "file")), unlist(lapply(out_specs, `[[`, "file")))
stopifnot(all(file.exists(input_files)))

clump_rds <- file.path(CACHE_DIR, "clumped_exposures.rds")
clump_sig <- cache_signature(input_files, list(p = 5e-8, kb = 10000, r2 = c(0.001, 0.3), no_univ = NO_UNIVARIABLE))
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
    # Deduplicate by SNP keeping lowest p
    sig <- sig[order(pval)][!duplicated(SNP)]
    sig_list[[nm]] <- sig
    message("    ", nm, ": ", nrow(sig), " genome-wide sig SNPs")

    for (r2 in c(0.001, 0.3)) {
      if (nm %in% NO_UNIVARIABLE) next
      # Skip r2=0.3 for BMI (huge & unnecessary; keep r2=0.001 for BMI)
      if (nm == "BMI (F)" && r2 == 0.3) next
      cl <- ld_clump(tibble(rsid = sig$SNP, pval = sig$pval),
                     clump_kb = 10000, clump_r2 = r2, clump_p = 5e-8,
                     plink_bin = PLINK, bfile = BFILE)
      inst <- sig[SNP %in% cl$rsid]
      clumped_list[[paste(nm, r2, sep = "|")]] <- inst
      message("    ", nm, " r2 < ", r2, ": ", nrow(inst), " clumped SNPs")
    }
    rm(dt); gc(FALSE)
  }

  # Also build MVMR union clumped SNP sets at r2 < 0.001 (min p across model exposures)
  mvmr_models <- list(
    "TotalT_SHBG"       = c("Total T (F)", "SHBG (F)"),
    "TotalT_SHBG_BMI"   = c("Total T (F)", "SHBG (F)", "BMI (F)"),
    "BioT_SHBG"         = c("Bioavailable T (F)", "SHBG (F)"),
    "BioT_SHBG_BMI"     = c("Bioavailable T (F)", "SHBG (F)", "BMI (F)"),
    "BioT_BMI"          = c("Bioavailable T (F)", "BMI (F)")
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
    message("    MVMR union [", mn, "] r2 < 0.001: ", nrow(mvmr_snps[[mn]]), " SNPs")
  }

  # Also extract reverse-MR instruments from UKB Female Insomnia (p < 5e-8 & p < 1e-6) and FinnGen R13 SLEEP (p < 5e-8)
  message("  Extracting reverse-MR instruments from UKB Female Insomnia & FinnGen R13 SLEEP ...")
  ukb_f <- load_neale(file.path(RAW_DIR, "neale_1200_female.tsv.bgz"), "UKB Female Insomnia (reverse)")
  rev_ukb_sig <- map_neale_rsid(ukb_f[pval < 5e-8])
  rev_ukb_cl  <- if (nrow(rev_ukb_sig) > 0) {
    cl <- ld_clump(tibble(rsid = rev_ukb_sig$SNP, pval = rev_ukb_sig$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 5e-8, plink_bin = PLINK, bfile = BFILE)
    rev_ukb_sig[SNP %in% cl$rsid]
  } else data.table()
  # Suggestive p < 1e-6 for UKB Female Insomnia if few GWS SNPs
  rev_ukb_sug <- map_neale_rsid(ukb_f[pval < 1e-6])
  rev_ukb_sug_cl <- if (nrow(rev_ukb_sug) > 0) {
    cl <- ld_clump(tibble(rsid = rev_ukb_sug$SNP, pval = rev_ukb_sug$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 1e-6, plink_bin = PLINK, bfile = BFILE)
    rev_ukb_sug[SNP %in% cl$rsid]
  } else data.table()
  message("    Reverse UKB Female Insomnia: ", nrow(rev_ukb_cl), " (p<5e-8), ", nrow(rev_ukb_sug_cl), " (p<1e-6)")
  rm(ukb_f); gc(FALSE)

  fg_slp <- fread(out_specs[["FinnGen R13 Sleep Dis."]]$file,
                  select = c("#chrom", "pos", "ref", "alt", "rsids", "pval", "beta", "sebeta", "af_alt"))
  fg_sig <- fg_slp[pval < 5e-8 & rsids != "" & !is.na(beta) & sebeta > 0]
  fg_sig[, SNP := sub(",.*$", "", rsids)]
  fg_sig <- fg_sig[grepl("^rs", SNP) & nchar(ref) == 1 & nchar(alt) == 1][order(pval)][!duplicated(SNP)]
  rev_fg_cl <- if (nrow(fg_sig) > 0) {
    cl <- ld_clump(tibble(rsid = fg_sig$SNP, pval = fg_sig$pval),
                   clump_kb = 10000, clump_r2 = 0.001, clump_p = 5e-8, plink_bin = PLINK, bfile = BFILE)
    fg_sig[SNP %in% cl$rsid]
  } else data.table()
  message("    Reverse FinnGen R13 SLEEP: ", nrow(rev_fg_cl), " (p<5e-8)")
  rm(fg_slp); gc(FALSE)

  clumped_data <- list(
    clumped_list = clumped_list,
    mvmr_models  = mvmr_models,
    mvmr_snps    = mvmr_snps,
    rev_ukb_5e8  = rev_ukb_cl,
    rev_ukb_1e6  = rev_ukb_sug_cl,
    rev_fg_sleep = rev_fg_cl,
    .sig         = clump_sig
  )
  saveRDS(clumped_data, clump_rds)
}

# ---- Step 3: Collect ALL target SNPs (+ 1000G proxies r2 > 0.8) & extract once ----
extract_rds <- file.path(CACHE_DIR, "extracted_all_gwas.rds")
extract_sig <- cache_signature(input_files, list(clump = clump_sig, proxy_kb = 500, proxy_r2 = 0.8))
ext <- read_cache(extract_rds, extract_sig)
if (!is.null(ext)) {
  message("[3/6] Loading cached extracted SNP stats across all 9 GWAS ...")
} else {
  message("[3/6] Building master SNP + proxy panel and extracting once from all GWAS ...")
  all_target_rsids <- unique(c(
    unlist(lapply(clumped_data$clumped_list, `[[`, "SNP")),
    unlist(lapply(clumped_data$mvmr_snps,    `[[`, "SNP")),
    clumped_data$rev_ukb_5e8$SNP,
    clumped_data$rev_ukb_1e6$SNP,
    clumped_data$rev_fg_sleep$SNP
  ))
  all_target_rsids <- all_target_rsids[grepl("^rs", all_target_rsids)]
  message("  Unique primary target SNPs: ", length(all_target_rsids))

  # Find r2 > 0.8 proxies (within 500 kb) for all primary target SNPs (for FinnGen / UKB missingness)
  tf <- tempfile()
  writeLines(all_target_rsids, tf)
  system2(PLINK, c("--bfile", BFILE, "--r2", "--ld-snp-list", tf,
                   "--ld-window-kb", 500, "--ld-window", 99999,
                   "--ld-window-r2", 0.8, "--out", tf), stdout = FALSE, stderr = FALSE)
  proxy_tbl <- if (file.exists(paste0(tf, ".ld"))) {
    ld <- fread(paste0(tf, ".ld"))[SNP_A != SNP_B, .(target = SNP_A, proxy = SNP_B, R2)]
    ld[order(target, -R2)]
  } else data.table(target = character(), proxy = character(), R2 = numeric())
  message("  Proxy pairs (r2 > 0.8): ", nrow(proxy_tbl), " covering ", uniqueN(proxy_tbl$target), " targets")

  master_rsids <- unique(c(all_target_rsids, proxy_tbl$proxy))
  master_bim   <- bim[rsid %in% master_rsids, .(SNP = rsid, chr, pos, a1, a2, key)]
  master_keys  <- unique(master_bim$key)
  message("  Master lookup panel (targets + proxies): ", nrow(master_bim), " SNPs")

  # Extract from all 4 exposures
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
    exp_ext[[nm]] <- sub[, .(SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N)]
    message("    Extracted ", nm, ": ", nrow(exp_ext[[nm]]), " SNPs")
    rm(dt); gc(FALSE)
  }

  # Extract from all 5 outcomes (out_specs defined above)

  out_ext  <- list()
  out_meta <- list()
  for (onm in names(out_specs)) {
    sp <- out_specs[[onm]]
    if (sp$type == "neale") {
      dt <- load_neale(sp$file, onm)
      n_med <- median(dt$N, na.rm = TRUE)
      sub <- dt[key %in% master_keys]
      sub <- merge(sub, master_bim[, .(key, SNP, a1, a2)], by = "key", allow.cartesian = TRUE)
      sub <- sub[(effect_allele == a1 & other_allele == a2) | (effect_allele == a2 & other_allele == a1)]
      sub <- sub[order(pval)][!duplicated(SNP)]
      out_ext[[onm]] <- sub[, .(SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N)]
      out_meta[[onm]] <- list(type = "continuous", N = n_med, ncase = NA, ncontrol = NA, case_frac = NA)
      rm(dt); gc(FALSE)
    } else {
      message("  Reading FinnGen GWAS: ", onm)
      fg <- fread(sp$file, select = c("#chrom", "pos", "ref", "alt", "rsids",
                                      "pval", "beta", "sebeta", "af_alt", "af_alt_cases", "af_alt_controls"))
      setnames(fg, c("#chrom", "ref", "alt", "sebeta", "af_alt"),
               c("chr", "other_allele", "effect_allele", "se", "eaf"))
      # Empirical case fraction from allele frequencies: af_all = phi * af_case + (1-phi) * af_ctrl
      cf_dt <- fg[af_alt_cases > 0.05 & af_alt_controls > 0.05 & abs(af_alt_cases - af_alt_controls) > 0.005]
      phi <- median((cf_dt$eaf - cf_dt$af_alt_controls) / (cf_dt$af_alt_cases - cf_dt$af_alt_controls), na.rm = TRUE)
      # Estimate N_eff from GWAS variance approximation: se^2 ~ 1 / (2 p (1-p) * N_eff_bin), where N_eff_bin = 4 * phi * (1-phi) * N_total / 4 = N_total * phi * (1-phi)
      # Specifically for logistic/Regenie: se^2 ≈ 1 / (2 * p * (1-p) * N_total * phi * (1-phi))
      neff_dt <- fg[eaf > 0.1 & eaf < 0.9 & se > 0 & abs(beta) < 0.1]
      n_tot_est <- median(1 / (2 * neff_dt$eaf * (1 - neff_dt$eaf) * neff_dt$se^2 * phi * (1 - phi)), na.rm = TRUE)
      ncase_est <- round(n_tot_est * phi)
      nctrl_est <- round(n_tot_est * (1 - phi))
      message(sprintf("    %s empirical case_frac=%.4f, est N_total=%.0f (cases≈%d, controls≈%d)",
                      onm, phi, n_tot_est, ncase_est, nctrl_est))

      # Fast rsID match including comma-separated rsids
      fg_hit <- fg[rsids %in% master_rsids]
      fg_com <- fg[grepl(",", rsids, fixed = TRUE)]
      if (nrow(fg_com) > 0) {
        # Expand comma-separated rsids and intersect
        exp_list <- strsplit(fg_com$rsids, ",", fixed = TRUE)
        lens     <- lengths(exp_list)
        all_r    <- unlist(exp_list, use.names = FALSE)
        keep_idx <- which(all_r %in% master_rsids)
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
      # Keep every allele row per rsID; allele-matching row chosen in run_pair()
      fg_hit <- unique(fg_hit[!is.na(beta) & !is.na(se) & se > 0], by = c("SNP", "effect_allele", "other_allele"))
      out_ext[[onm]] <- fg_hit[, .(SNP, chr, pos, effect_allele, other_allele, eaf, beta, se, pval, N)]
      out_meta[[onm]] <- list(type = "binary", N = round(n_tot_est), ncase = ncase_est,
                              ncontrol = nctrl_est, case_frac = phi)
      rm(fg, fg_com, cf_dt, neff_dt); gc(FALSE)
    }
    message("    Extracted ", onm, ": ", nrow(out_ext[[onm]]), " SNPs")
  }

  ext <- list(exp_ext = exp_ext, out_ext = out_ext, out_meta = out_meta,
              proxy_tbl = proxy_tbl, master_bim = master_bim, .sig = extract_sig)
  saveRDS(ext, extract_rds)
}

# ---- Pre-extract 1000G EUR genotype matrix ONCE for r2 < 0.3 correlated IVW --
ld_geno_rds <- file.path(CACHE_DIR, "ld_geno_r2_03.rds")
G_cache <- read_cache(ld_geno_rds, extract_sig)
if (is.null(G_cache)) {
  message("  Pre-extracting 1000G EUR genotypes once for r2 < 0.3 correlated IVW ...")
  snps_03 <- unique(c(
    clumped_data$clumped_list[["Bioavailable T (F)|0.3"]]$SNP,
    clumped_data$clumped_list[["Total T (F)|0.3"]]$SNP
  ))
  # Include any r2 > 0.8 proxies of those SNPs
  px_03 <- ext$proxy_tbl[target %in% snps_03]$proxy
  snps_03_all <- unique(c(snps_03, px_03))
  td <- tempfile("ldcache_"); dir.create(td)
  snplist <- file.path(td, "snps.txt")
  outp    <- file.path(td, "ld")
  writeLines(snps_03_all, snplist)
  system2(PLINK, c("--bfile", BFILE, "--extract", snplist, "--recode", "A", "--out", outp),
          stdout = FALSE, stderr = FALSE)
  raw <- fread(paste0(outp, ".raw"))
  G   <- as.matrix(raw[, -(1:6), with = FALSE])
  for (j in seq_len(ncol(G))) {
    na <- is.na(G[, j])
    if (any(na)) G[na, j] <- mean(G[!na, j])
  }
  col_snps <- sub("_[^_]+$", "", colnames(G))
  col_a1   <- sub("^.*_", "", colnames(G))
  G_cache  <- list(G = G, col_snps = col_snps, col_a1 = col_a1, .sig = extract_sig)
  saveRDS(G_cache, ld_geno_rds)
  unlink(td, recursive = TRUE)
  message("  Cached genotype matrix: ", nrow(G), " x ", ncol(G))
}

# ---- Helper: exact LD-correlated IVW (Burgess 2016) using cached G_cache -----
compute_corr_ivw <- function(hk, bim_dt) {
  if (nrow(hk) < 3) return(list(b_corr = NA_real_, se_re = NA_real_, p_re = NA_real_,
                                Q_corr = NA_real_, psi = NA_real_, i2_gx = NA_real_))
  hk_m <- merge(as.data.table(hk), bim_dt[, .(SNP, chr, pos, a1, a2)], by = "SNP", sort = FALSE)
  hk_m <- hk_m[!duplicated(SNP)]
  idx  <- match(hk_m$SNP, G_cache$col_snps)
  keep <- !is.na(idx)
  hk2  <- hk_m[keep]
  idx  <- idx[keep]
  col_a1 <- G_cache$col_a1[idx]
  valid <- (col_a1 == hk2$effect_allele.exposure | col_a1 == hk2$other_allele.exposure)
  hk2    <- hk2[valid]
  idx    <- idx[valid]
  col_a1 <- col_a1[valid]
  if (nrow(hk2) < 3) return(list(b_corr = NA_real_, se_re = NA_real_, p_re = NA_real_,
                                 Q_corr = NA_real_, psi = NA_real_, i2_gx = NA_real_))
  G <- G_cache$G[, idx, drop = FALSE]

  flip <- ifelse(hk2$effect_allele.exposure == col_a1, 1, -1)
  R <- suppressWarnings(cor(G))
  R[is.na(R)] <- 0
  same_win <- outer(hk2$chr, hk2$chr, "==") & (abs(outer(hk2$pos, hk2$pos, "-")) <= 10e6)
  R[!same_win] <- 0
  diag(R) <- 1

  bx <- hk2$beta.exposure * flip
  by <- hk2$beta.outcome * flip
  sy <- hk2$se.outcome
  K  <- nrow(hk2)

  Omega <- (sy %o% sy) * R
  # Tiny ridge only if near-singular (rare)
  Oinv <- tryCatch(solve(Omega), error = function(e) {
    solve(Omega + diag(1e-10 * mean(diag(Omega)), K))
  })
  denom  <- as.numeric(t(bx) %*% Oinv %*% bx)
  b_corr <- as.numeric((t(bx) %*% Oinv %*% by) / denom)
  se_fe  <- sqrt(1 / denom)
  resid  <- by - b_corr * bx
  Q_corr <- as.numeric(t(resid) %*% Oinv %*% resid)
  psi    <- sqrt(max(1, Q_corr / (K - 1)))
  se_re  <- se_fe * psi
  p_re   <- 2 * pnorm(-abs(b_corr / se_re))

  # Bowden I^2_GX for MR-Egger NOME check (orient bx positive)
  bx_pos <- abs(hk2$beta.exposure)
  sx     <- hk2$se.exposure
  gamma_bar <- sum(bx_pos / (sx^2)) / sum(1 / (sx^2))
  Q_gx      <- sum(((bx_pos - gamma_bar)^2) / (sx^2))
  i2_gx     <- max(0, (Q_gx - (K - 1)) / Q_gx)

  list(b_corr = b_corr, se_re = se_re, p_re = p_re, Q_corr = Q_corr, psi = psi, i2_gx = i2_gx)
}

# ---- Helper: run full 2-sample MR for a given instrument table + outcome -----
run_pair <- function(inst_dt, exp_name, out_dt, out_name, out_meta_item,
                     clump_r2, subset_label, exp_full_ext, run_presso = TRUE,
                     run_corr = FALSE) {
  # Proxy replacement for SNPs missing in outcome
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

  # F-statistics & R^2
  F_vec <- (hk$beta.exposure / hk$se.exposure)^2
  maf   <- pmin(hk$eaf.exposure, 1 - hk$eaf.exposure, na.rm = TRUE)
  R2    <- sum(2 * maf * (1 - maf) * hk$beta.exposure^2, na.rm = TRUE)
  mean_F <- mean(F_vec, na.rm = TRUE)
  min_F  <- min(F_vec, na.rm = TRUE)

  set.seed(SEED)  # weighted-median bootstrap SE
  mr_res <- suppressMessages(mr(harm, method_list = c("mr_ivw", "mr_weighted_median", "mr_egger_regression")))
  egger_int <- suppressMessages(mr_pleiotropy_test(harm))
  het       <- suppressMessages(mr_heterogeneity(harm))
  Q_ivw     <- het$Q[het$method == "Inverse variance weighted"]
  Q_p       <- het$Q_pval[het$method == "Inverse variance weighted"]
  if (!length(Q_ivw)) { Q_ivw <- NA_real_; Q_p <- NA_real_ }

  # Steiger
  st <- tryCatch(suppressMessages(directionality_test(harm)), error = function(e) NULL)
  st_dir <- if (!is.null(st)) st$correct_causal_direction else NA
  st_p   <- if (!is.null(st)) st$steiger_pval else NA_real_

  # Bowden I2_GX (and LD-correlated IVW when requested)
  bx_pos <- abs(hk$beta.exposure)
  sx     <- hk$se.exposure
  gbar   <- sum(bx_pos / (sx^2)) / sum(1 / (sx^2))
  Qgx    <- sum(((bx_pos - gbar)^2) / (sx^2))
  i2_gx  <- max(0, (Qgx - (K - 1)) / Qgx)

  corr_res <- if (run_corr || clump_r2 > 0.01) compute_corr_ivw(hk, ext$master_bim) else NULL

  # MR-PRESSO
  pr_b <- NA_real_; pr_se <- NA_real_; pr_p <- NA_real_; pr_glob_p <- NA_real_; pr_nout <- 0L
  if (run_presso && K >= 6) {
    set.seed(SEED)
    pr <- tryCatch(
      mr_presso(BetaOutcome = "beta.outcome", BetaExposure = "beta.exposure",
                SdOutcome = "se.outcome", SdExposure = "se.exposure",
                OUTLIERtest = TRUE, DISTORTIONtest = TRUE, data = hk,
                NbDistribution = N_PRESSO, SignifThreshold = 0.05),
      error = function(e) NULL
    )
    if (!is.null(pr)) {
      pm <- pr$`Main MR results`
      pr_glob_p <- suppressWarnings(as.numeric(gsub("<", "", as.character(pr$`MR-PRESSO results`$`Global Test`$Pvalue))))
      idx <- pr$`MR-PRESSO results`$`Distortion Test`$`Outliers Indices`
      pr_nout <- if (is.numeric(idx)) length(idx) else 0L
      if (pr_nout > 0 && !is.na(pm$`Causal Estimate`[2])) {
        pr_b <- pm$`Causal Estimate`[2]; pr_se <- pm$Sd[2]; pr_p <- pm$`P-value`[2]
      } else {
        pr_b <- pm$`Causal Estimate`[1]; pr_se <- pm$Sd[1]; pr_p <- pm$`P-value`[1]
      }
    }
  }

  out_rows <- mr_res %>%
    transmute(
      exposure = exp_name,
      outcome  = out_name,
      clump_r2 = clump_r2,
      subset   = subset_label,
      method   = recode(method,
                        "Inverse variance weighted" = "IVW",
                        "Weighted median"           = "Weighted median",
                        "MR Egger"                  = "MR-Egger"),
      nsnp = nsnp, n_proxies = n_prox,
      b = b, se = se, pval = pval
    )

  if (!is.na(pr_b)) {
    out_rows <- bind_rows(out_rows, tibble(
      exposure = exp_name, outcome = out_name, clump_r2 = clump_r2, subset = subset_label,
      method = "MR-PRESSO", nsnp = K - pr_nout, n_proxies = n_prox,
      b = pr_b, se = pr_se, pval = pr_p
    ))
  }
  if (!is.null(corr_res) && !is.na(corr_res$b_corr)) {
    out_rows <- bind_rows(out_rows, tibble(
      exposure = exp_name, outcome = out_name, clump_r2 = clump_r2, subset = subset_label,
      method = "LD-corr IVW", nsnp = K, n_proxies = n_prox,
      b = corr_res$b_corr, se = corr_res$se_re, pval = corr_res$p_re
    ))
  }

  eg_int_val <- if (is.data.frame(egger_int) && nrow(egger_int) > 0) egger_int$egger_intercept[1] else NA_real_
  eg_int_p   <- if (is.data.frame(egger_int) && nrow(egger_int) > 0) egger_int$pval[1] else NA_real_

  out_rows %>%
    mutate(
      lo = b - 1.96 * se, hi = b + 1.96 * se,
      mean_F = mean_F, min_F = min_F, R2_pct = 100 * R2,
      Q_ivw = Q_ivw, Q_pval = Q_p,
      egger_int = eg_int_val, egger_int_p = eg_int_p,
      I2_GX = i2_gx, presso_global_p = pr_glob_p, presso_n_outliers = pr_nout,
      steiger_correct = st_dir, steiger_p = st_p
    )
}

# ---- Step 4: Run Full Two-Sample MR Matrix -----------------------------------
message("[4/6] Running two-sample MR across all exposures x outcomes x locus filters ...")
all_mr_rows <- list()
shbg_ext <- ext$exp_ext[["SHBG (F)"]]
bmi_ext  <- ext$exp_ext[["BMI (F)"]]

for (key_cl in names(clumped_data$clumped_list)) {
  parts    <- strsplit(key_cl, "|", fixed = TRUE)[[1]]
  exp_name <- parts[1]
  clump_r2 <- as.numeric(parts[2])
  # Keep r2=0.3 LD-correlated comparison strictly for Bioavailable T & Total T (manuscript exposures)
  if (clump_r2 > 0.01 && !(exp_name %in% c("Bioavailable T (F)", "Total T (F)"))) next
  inst     <- clumped_data$clumped_list[[key_cl]]
  message(sprintf("  -> Exposure: %s | r2 < %g (%d SNPs)", exp_name, clump_r2, nrow(inst)))

  # Build biologically meaningful instrument subsets
  subsets <- list("All" = inst)
  if (exp_name %in% c("Bioavailable T (F)", "Total T (F)")) {
    is_shbg_locus <- (inst$chr == "17" & inst$pos >= 5.5e6 & inst$pos <= 9.5e6)
    if (sum(!is_shbg_locus) >= 3) subsets[["Excl. chr17 SHBG"]] <- inst[!is_shbg_locus]
    if (sum(is_shbg_locus)  >= 3) subsets[["Cis-SHBG only"]]    <- inst[is_shbg_locus]
  }
  if (exp_name %in% c("Bioavailable T (F)", "Total T (F)") && clump_r2 == 0.001) {
    # Pleiotropy-filtered: remove SNPs genome-wide sig for BMI (F) or SHBG (F)
    bmi_sig_snps  <- bmi_ext[pval < 5e-8]$SNP
    shbg_sig_snps <- shbg_ext[pval < 5e-8]$SNP
    inst_no_bmi   <- inst[!SNP %in% bmi_sig_snps]
    inst_no_shbg  <- inst[!SNP %in% shbg_sig_snps]
    inst_clean    <- inst[!(SNP %in% bmi_sig_snps | SNP %in% shbg_sig_snps)]
    if (nrow(inst_no_bmi)  >= 3) subsets[["Excl. BMI SNPs"]]        <- inst_no_bmi
    if (nrow(inst_no_shbg) >= 3) subsets[["Excl. SHBG GWS SNPs"]]   <- inst_no_shbg
    if (nrow(inst_clean)   >= 3) subsets[["Excl. SHBG & BMI SNPs"]] <- inst_clean
  }

  for (onm in names(ext$out_ext)) {
    for (sub_nm in names(subsets)) {
      res <- run_pair(
        inst_dt = subsets[[sub_nm]], exp_name = exp_name,
        out_dt = ext$out_ext[[onm]], out_name = onm, out_meta_item = ext$out_meta[[onm]],
        clump_r2 = clump_r2, subset_label = sub_nm,
        exp_full_ext = ext$exp_ext[[exp_name]],
        run_presso = FALSE, run_corr = (clump_r2 > 0.01)
      )
      if (!is.null(res)) all_mr_rows[[length(all_mr_rows) + 1]] <- res
    }
    message("      finished outcome: ", onm)
  }
}

# ---- Step 5: Bidirectional Reverse MR (Insomnia -> Hormones / BMI) -----------
message("[5/6] Running bidirectional reverse MR (Insomnia -> Hormones / BMI) ...")
rev_sources <- list(
  "UKB Insomnia (Female, p<5e-8)" = clumped_data$rev_ukb_5e8,
  "UKB Insomnia (Female, p<1e-6)" = clumped_data$rev_ukb_1e6,
  "FinnGen R13 Sleep Dis. (p<5e-8)" = {
    dt <- copy(clumped_data$rev_fg_sleep)
    if (nrow(dt) > 0) {
      setnames(dt, c("#chrom", "ref", "alt", "sebeta", "af_alt"),
               c("chr", "other_allele", "effect_allele", "se", "eaf"), skip_absent = TRUE)
      dt[, N := ext$out_meta[["FinnGen R13 Sleep Dis."]]$N]
    }
    dt
  }
)

rev_rows <- list()
for (rnm in names(rev_sources)) {
  r_inst <- rev_sources[[rnm]]
  if (nrow(r_inst) < 3) next
  for (enm in setdiff(names(ext$exp_ext), NO_UNIVARIABLE)) {
    meta_cont <- list(type = "continuous", N = median(ext$exp_ext[[enm]]$N, na.rm = TRUE))
    res <- run_pair(
      inst_dt = r_inst, exp_name = rnm,
      out_dt = ext$exp_ext[[enm]], out_name = enm, out_meta_item = meta_cont,
      clump_r2 = 0.001, subset_label = "Reverse MR",
      exp_full_ext = r_inst, run_presso = FALSE, run_corr = FALSE
    )
    if (!is.null(res)) rev_rows[[length(rev_rows) + 1]] <- res
  }
}

# ---- Step 6: Export harmonised MVMR tables & results -------------------------
message("[6/6] Exporting MR results and harmonised MVMR SNP tables ...")
mr_df  <- bind_rows(all_mr_rows)
rev_df <- bind_rows(rev_rows)
fwrite(mr_df,  file.path(OUT_DIR, "mr_validation_univariable.tsv"), sep = "\t")
fwrite(rev_df, file.path(OUT_DIR, "mr_validation_reverse.tsv"),     sep = "\t")

# Export harmonised univariable (r2 < 0.001) SNP tables for exact MRlap
for (enm in setdiff(names(exp_specs), NO_UNIVARIABLE)) {
  tag_e <- switch(enm,
                  "Bioavailable T (F)" = "BioT",
                  "Total T (F)"        = "TotalT",
                  "SHBG (F)"           = "SHBG",
                  "BMI (F)"            = "BMI")
  inst0 <- clumped_data$clumped_list[[paste(enm, 0.001, sep = "|")]]
  ref_u <- inst0[, .(SNP, chr, pos, ea = effect_allele, oa = other_allele)]
  align_u <- function(dt, prefix) {
    m <- merge(ref_u, dt[, .(SNP, effect_allele, other_allele, eaf, beta, se, pval)], by = "SNP",
               all.x = TRUE, allow.cartesian = TRUE)
    m[, ok_ := (effect_allele == ea & other_allele == oa) | (effect_allele == oa & other_allele == ea)]
    m[is.na(ok_), ok_ := FALSE]
    setorder(m, SNP, -ok_); m <- m[!duplicated(SNP)]; m <- m[match(ref_u$SNP, m$SNP)]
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
  utab <- merge(ref_u, align_u(ext$exp_ext[[enm]], tag_e), by = "SNP", sort = FALSE)
  for (onm in names(ext$out_ext)) {
    tag_o <- switch(onm,
                    "FinnGen R13 Insomnia"   = "FG_Insomnia",
                    "FinnGen R13 Sleep Dis." = "FG_Sleep",
                    "UKB Insomnia (Female)"  = "UKB_Female",
                    "UKB Insomnia (Male)"    = "UKB_Male",
                    "UKB Insomnia (Both)"    = "UKB_Both")
    utab <- merge(utab, align_u(ext$out_ext[[onm]], tag_o), by = "SNP", sort = FALSE)
  }
  fwrite(utab, file.path(CACHE_DIR, paste0("univ_harm_", tag_e, ".tsv")), sep = "\t")
}

# Export harmonised union SNP tables for Python MVMR (oriented to Bioavailable T / first exposure effect allele!)
mvmr_export <- list()
for (mn in names(clumped_data$mvmr_models)) {
  snps_dt <- clumped_data$mvmr_snps[[mn]]
  # Reference allele orientation from first exposure in model (or snps_dt)
  ref_tbl <- snps_dt[, .(SNP, chr, pos, ea = effect_allele, oa = other_allele)]

  align_to_ref <- function(dt, prefix) {
    m <- merge(ref_tbl, dt[, .(SNP, effect_allele, other_allele, eaf, beta, se, pval)], by = "SNP",
               all.x = TRUE, allow.cartesian = TRUE)
    m[, ok_ := (effect_allele == ea & other_allele == oa) | (effect_allele == oa & other_allele == ea)]
    m[is.na(ok_), ok_ := FALSE]
    setorder(m, SNP, -ok_); m <- m[!duplicated(SNP)]; m <- m[match(ref_tbl$SNP, m$SNP)]
    same <- (m$effect_allele == m$ea & m$other_allele == m$oa)
    flip <- (m$effect_allele == m$oa & m$other_allele == m$ea)
    b_al <- ifelse(same, m$beta, ifelse(flip, -m$beta, NA_real_))
    s_al <- ifelse(same | flip, m$se, NA_real_)
    p_al <- ifelse(same | flip, m$pval, NA_real_)
    e_al <- ifelse(same, m$eaf, ifelse(flip, 1 - m$eaf, NA_real_))
    # Drop ambiguous palindromes (A/T or C/G with EAF in 0.42..0.58)
    pal <- (m$ea %in% c("A","T") & m$oa %in% c("A","T")) | (m$ea %in% c("C","G") & m$oa %in% c("C","G"))
    amb <- pal & !is.na(e_al) & (e_al > 0.42 & e_al < 0.58)
    b_al[amb] <- NA_real_; s_al[amb] <- NA_real_
    out <- data.table(SNP = m$SNP)
    out[[paste0("beta_", prefix)]] <- b_al
    out[[paste0("se_",   prefix)]] <- s_al
    out[[paste0("pval_", prefix)]] <- p_al
    out[[paste0("eaf_",  prefix)]] <- e_al
    out
  }

  tab <- copy(ref_tbl)
  for (enm in names(ext$exp_ext)) {
    tag <- switch(enm,
                  "Bioavailable T (F)" = "BioT",
                  "Total T (F)"        = "TotalT",
                  "SHBG (F)"           = "SHBG",
                  "BMI (F)"            = "BMI")
    tab <- merge(tab, align_to_ref(ext$exp_ext[[enm]], tag), by = "SNP", sort = FALSE)
  }
  for (onm in names(ext$out_ext)) {
    tag <- switch(onm,
                  "FinnGen R13 Insomnia"   = "FG_Insomnia",
                  "FinnGen R13 Sleep Dis." = "FG_Sleep",
                  "UKB Insomnia (Female)"  = "UKB_Female",
                  "UKB Insomnia (Male)"    = "UKB_Male",
                  "UKB Insomnia (Both)"    = "UKB_Both")
    tab <- merge(tab, align_to_ref(ext$out_ext[[onm]], tag), by = "SNP", sort = FALSE)
  }
  fwrite(tab, file.path(CACHE_DIR, paste0("mvmr_harm_", mn, ".tsv")), sep = "\t")
}

# Print headline summary table for immediate inspection
cat("\n==================== HEADLINE STRICT (r2 < 0.001, All SNPs) IVW & WM ====================\n")
headline <- mr_df %>%
  filter(clump_r2 == 0.001, subset == "All", method %in% c("IVW", "Weighted median", "MR-PRESSO")) %>%
  select(exposure, outcome, method, nsnp, b, se, pval, mean_F, egger_int_p) %>%
  arrange(exposure, outcome, method)
print(as.data.frame(headline), digits = 4, row.names = FALSE)

cat("\n==================== LOCUS / PLEIOTROPY SENSITIVITY (r2 < 0.001, IVW) ====================\n")
sens <- mr_df %>%
  filter(clump_r2 == 0.001, method == "IVW", exposure %in% c("Bioavailable T (F)", "Total T (F)"),
         outcome %in% c("FinnGen R13 Insomnia", "FinnGen R13 Sleep Dis.", "UKB Insomnia (Female)", "UKB Insomnia (Male)")) %>%
  select(exposure, outcome, subset, nsnp, b, se, pval) %>%
  arrange(exposure, outcome, subset)
print(as.data.frame(sens), digits = 4, row.names = FALSE)

cat("\n==================== LD-CORRELATED (r2 < 0.3) IVW vs LD-CORR IVW ====================\n")
corr_tab <- mr_df %>%
  filter(clump_r2 == 0.3, subset == "All", method %in% c("IVW", "LD-corr IVW", "Weighted median")) %>%
  select(exposure, outcome, method, nsnp, b, se, pval, I2_GX) %>%
  arrange(exposure, outcome, method)
print(as.data.frame(corr_tab), digits = 4, row.names = FALSE)

cat("\n==================== REVERSE MR (Insomnia -> Hormones/BMI, IVW) ====================\n")
if (nrow(rev_df) > 0) {
  print(as.data.frame(rev_df %>% filter(method %in% c("IVW", "Weighted median")) %>%
                        select(exposure, outcome, method, nsnp, b, se, pval)), digits = 4, row.names = FALSE)
}
message("\nDone! Saved mr_validation_univariable.tsv (", nrow(mr_df), " rows) and mr_validation_reverse.tsv (", nrow(rev_df), " rows).")
