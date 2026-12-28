#!/usr/bin/env Rscript
# REML donor-random-intercept linear mixed-effects models (nlme::lme)
# on 11 normal female human adrenal single-cell / single-nucleus donors
# (5 snRNA: 16, 41, 47, 55, 59 y; 6 scRNA: 18, 27, 53, 53, 59, 64 y).

suppressPackageStartupMessages({
  library(data.table)
  library(nlme)
})

base_dir <- Sys.getenv("SLEEP_MENOPAUSE_DIR", ".")
in_cells <- file.path(Sys.getenv("SC_TMP_DIR", tempdir()), "adrenal_female_cells_lme.csv")
out_dir  <- file.path(base_dir, "outputs")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Extract live from bundled cleaned `.h5ad` (zero caching) if CSV was not pre-extracted
h5_path <- file.path(base_dir, "data/h5ad/female_ovary_adrenal_ageing.h5ad")
if (!file.exists(in_cells) && file.exists(h5_path)) {
  py_bin <- Sys.getenv("PYTHON_BIN", Sys.which("python3"))
  py_file <- tempfile(fileext = ".py")
  writeLines(c(
    "import anndata as ad, pandas as pd",
    sprintf("a = ad.read_h5ad(%s)", shQuote(h5_path)),
    "genes = ['STAR','CYP11A1','CYP17A1','CYB5A','HSD3B2','SULT2A1','AKR1C3','CYP11B1','CYP21A2','CYP11B2','AR']",
    "sub = a[a.obs['tissue'].astype(str) == 'AdrenalGland']",
    "df = sub.obs[['donor_id','study','assay','age','menopause','zone']].copy()",
    "df['age_group'] = df['menopause'].astype(str)",
    "X = sub[:, genes].X.toarray()",
    "for i, g in enumerate(genes): df[g] = X[:, i]",
    sprintf("df.to_csv(%s, index=False)", shQuote(in_cells))
  ), py_file)
  status <- system2(py_bin, shQuote(py_file))
  unlink(py_file)
  if (status != 0) stop("Failed to extract Adrenal cells from ", h5_path)
}

dt <- fread(in_cells)
dt[, age_ge50 := as.integer(age_group == ">=50")]
dt[, age_dec  := age / 10.0]
dt[, is_snrna := as.integer(assay == "snRNA")]
dt[, donor_id := factor(donor_id)]

genes <- c("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2",
           "SULT2A1", "AKR1C3", "CYP11B1", "CYP21A2", "CYP11B2", "AR")

fit_one <- function(sub, gene, formula_str, term_name, cohort_lbl, zone_lbl, min_cells = 15) {
  # Filter donors with at least min_cells in this zone
  cnts <- sub[, .N, by = donor_id]
  keep_d <- cnts[N >= min_cells, donor_id]
  s <- sub[donor_id %in% keep_d]
  s[, donor_id := droplevels(donor_id)]
  dmeta <- unique(s[, .(donor_id, age, age_ge50, assay)])
  n_d <- nrow(dmeta)
  n_lt50 <- sum(dmeta$age_ge50 == 0)
  n_ge50 <- sum(dmeta$age_ge50 == 1)
  if (n_d < 4 || n_lt50 < 1 || n_ge50 < 1) return(NULL)

  s[, y := get(gene)]
  # Check if y is all zero
  if (sd(s$y, na.rm = TRUE) < 1e-8) return(NULL)

  # Subsample very large donors only if >6000 cells in a single zone (keeps REML fast & exact)
  fml <- as.formula(formula_str)
  fit <- tryCatch(
    lme(fml, random = ~ 1 | donor_id, data = s, method = "REML",
        control = lmeControl(opt = "optim", maxIter = 200, msMaxIter = 200)),
    error = function(e) NULL
  )
  if (is.null(fit)) return(NULL)

  tt <- summary(fit)$tTable
  if (!(term_name %in% rownames(tt))) return(NULL)
  vc <- as.numeric(VarCorr(fit)[, "Variance"])
  icc <- vc[1] / (vc[1] + vc[2])

  # Donor-level means for descriptive clarity
  dm <- s[, .(m = mean(y)), by = .(donor_id, age_ge50)]
  m_lt50 <- mean(dm[age_ge50 == 0, m])
  m_ge50 <- mean(dm[age_ge50 == 1, m])

  data.table(
    cohort = cohort_lbl,
    zone = zone_lbl,
    gene = gene,
    term = term_name,
    n_cells = nrow(s),
    n_donors = n_d,
    n_lt50 = n_lt50,
    n_ge50 = n_ge50,
    mean_lt50 = m_lt50,
    mean_ge50 = m_ge50,
    beta = tt[term_name, "Value"],
    se = tt[term_name, "Std.Error"],
    df = tt[term_name, "DF"],
    t_val = tt[term_name, "t-value"],
    p_value = tt[term_name, "p-value"],
    donor_icc = icc
  )
}

res_list <- list()
zones <- c("ZR", "ZF", "ZG", "All_Cortex")

for (z in zones) {
  sub_z <- if (z == "All_Cortex") dt else dt[zone == z]

  for (g in genes) {
    # 1. All 11 females: binary >=50 vs <50 (assay-adjusted)
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z, g, "y ~ age_ge50 + is_snrna", "age_ge50", "All_11F_binary", z
    )
    # 2. All 11 females: continuous age per +10 y (assay-adjusted)
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z, g, "y ~ age_dec + is_snrna", "age_dec", "All_11F_per10y", z
    )
    # 3. Adult >=25 y only (9 females: 27, 41, 47 vs 53, 53, 55, 59, 59, 64)
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[age >= 25], g, "y ~ age_ge50 + is_snrna", "age_ge50", "Adult_9F_ge25_binary", z
    )
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[age >= 25], g, "y ~ age_dec + is_snrna", "age_dec", "Adult_9F_ge25_per10y", z
    )
    # 4. snRNA-seq alone (5 females: 16, 41, 47 vs 55, 59)
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[assay == "snRNA"], g, "y ~ age_ge50", "age_ge50", "snRNA_5F_binary", z
    )
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[assay == "snRNA"], g, "y ~ age_dec", "age_dec", "snRNA_5F_per10y", z
    )
    # 5. scRNA-seq alone (6 females: 18, 27 vs 53, 53, 59, 64)
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[assay == "scRNA"], g, "y ~ age_ge50", "age_ge50", "scRNA_6F_binary", z
    )
    res_list[[length(res_list) + 1]] <- fit_one(
      sub_z[assay == "scRNA"], g, "y ~ age_dec", "age_dec", "scRNA_6F_per10y", z
    )
  }
}

res <- rbindlist(res_list, use.names = TRUE, fill = TRUE)
# BH FDR within each (cohort, zone)
res[, p_adj := p.adjust(p_value, method = "BH"), by = .(cohort, zone)]

out_tsv <- file.path(out_dir, "adrenal_female_lmer_results.tsv")
fwrite(res, out_tsv, sep = "\t")
cat("Saved REML lmer results:", out_tsv, "(", nrow(res), "rows)\n\n")

cat("=== KEY SUMMARY: All 11 Female Donors (Assay-Adjusted REML lmer) ===\n")
for (coh in c("All_11F_binary", "All_11F_per10y", "Adult_9F_ge25_binary")) {
  cat("\n---", coh, "---\n")
  sub_p <- res[cohort == coh & zone %in% c("ZR", "ZF", "All_Cortex") &
                 gene %in% c("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1", "AKR1C3", "CYP11B1", "CYP21A2")]
  print(sub_p[, .(zone, gene, n_d = n_donors, m_lt50 = round(mean_lt50, 2), m_ge50 = round(mean_ge50, 2),
                  beta = round(beta, 3), se = round(se, 3), df = df,
                  p = signif(p_value, 3), q = signif(p_adj, 3), icc = round(donor_icc, 2))],
        nrows = 100)
}

# Composition test (ZR % of cortex vs age & menopause) computed live from dt
cat("\n=== CORTICAL COMPOSITION TEST (ZR % of cortex across 11 females) ===\n")
comp <- dt[, .(
  n_cortex = .N,
  pct_ZG_of_cortex = 100.0 * mean(zone == "ZG"),
  pct_ZF_of_cortex = 100.0 * mean(zone == "ZF"),
  pct_ZR_of_cortex = 100.0 * mean(zone == "ZR")
), by = .(donor_id, assay, age, age_group)]
comp[, age_ge50 := as.integer(age_group == ">=50")]
comp[, age_dec  := age / 10.0]
comp[, is_snrna := as.integer(assay == "snRNA")]
print(comp[, .(donor_id, assay, age, n_cortex, pct_ZG = round(pct_ZG_of_cortex, 1),
               pct_ZF = round(pct_ZF_of_cortex, 1), pct_ZR = round(pct_ZR_of_cortex, 1))])
cat("\nLM pct_ZR ~ age_ge50 + is_snrna:\n")
print(summary(lm(pct_ZR_of_cortex ~ age_ge50 + is_snrna, data = comp))$coefficients)
cat("\nLM pct_ZR ~ age_dec + is_snrna:\n")
print(summary(lm(pct_ZR_of_cortex ~ age_dec + is_snrna, data = comp))$coefficients)
