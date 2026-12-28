#!/usr/bin/env Rscript
# Linear mixed-effects models (REML, identical likelihood to lme4::lmer)
# testing age-related (>=50 vs <50 y) expression changes in female single-cell
# Hormone Cell Atlas populations with donor random intercepts:
#     expr ~ menopause + (1 | donor_id)
# Fitted via nlme::lme(..., random = ~ 1 | donor_id, method = "REML"),
# giving exact donor-level denominator degrees of freedom (df = N_donors - 2).
#
# Output: remade_figures/data_cache/sc_lmer_results.tsv

suppressPackageStartupMessages({
  library(data.table)
  library(nlme)
})

base_dir <- Sys.getenv("SLEEP_MENOPAUSE_DIR", ".")
out_dir  <- file.path(base_dir, "remade_figures/data_cache")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

fit_one <- function(df, tissue, cell_type, assay, gene, note = "all_donors") {
  d <- df[, .(donor_id = factor(donor_id),
              menopause = factor(menopause, levels = c("<50", ">=50")),
              y = get(gene))]
  # Keep donors with >=10 cells in this cell type
  dc <- d[, .N, by = donor_id][N >= 10]
  d  <- d[donor_id %in% dc$donor_id]
  d[, donor_id := droplevels(donor_id)]

  n_lt <- uniqueN(d[menopause == "<50"]$donor_id)
  n_ge <- uniqueN(d[menopause == ">=50"]$donor_id)
  c_lt <- nrow(d[menopause == "<50"])
  c_ge <- nrow(d[menopause == ">=50"])

  fit <- lme(y ~ menopause, random = ~ 1 | donor_id, data = d, method = "REML")
  tt  <- summary(fit)$tTable
  est <- tt["menopause>=50", "Value"]
  se  <- tt["menopause>=50", "Std.Error"]
  df_d <- tt["menopause>=50", "DF"]
  tval <- tt["menopause>=50", "t-value"]
  pval <- tt["menopause>=50", "p-value"]
  # 95% CI using t distribution with donor df
  tcrit <- qt(0.975, df = df_d)
  ci_lo <- est - tcrit * se
  ci_hi <- est + tcrit * se

  vc <- as.numeric(VarCorr(fit)[, "Variance"])
  icc <- vc[1] / sum(vc)

  # Donor-level means for descriptive reporting
  dm <- d[, .(m = mean(y), f = mean(y > 0)), by = .(donor_id, menopause)]
  m_lt <- mean(dm[menopause == "<50"]$m)
  m_ge <- mean(dm[menopause == ">=50"]$m)

  data.table(
    tissue = tissue, cell_type = cell_type, assay = assay, gene = gene, note = note,
    n_donors_lt50 = n_lt, n_donors_ge50 = n_ge,
    n_cells_lt50 = c_lt, n_cells_ge50 = c_ge,
    mean_lt50 = m_lt, mean_ge50 = m_ge,
    beta_ge50_vs_lt50 = est, se = se, ci_lo = ci_lo, ci_hi = ci_hi,
    df = df_d, t_value = tval, p_value = pval, icc = icc
  )
}

tmp_dir <- Sys.getenv("SC_TMP_DIR", tempdir())
ov_csv  <- file.path(tmp_dir, "ovary_cells_lme.csv")
br_csv  <- file.path(tmp_dir, "breast_cells_lme.csv")

# Extract live from bundled cleaned `.h5ad` (zero caching) if CSVs were not pre-extracted
h5_path <- file.path(base_dir, "data/h5ad/female_ovary_adrenal_ageing.h5ad")
if ((!file.exists(ov_csv) || !file.exists(br_csv)) && file.exists(h5_path)) {
  py_bin <- Sys.getenv("PYTHON_BIN", Sys.which("python3"))
  py_file <- tempfile(fileext = ".py")
  writeLines(c(
    "import anndata as ad, pandas as pd",
    sprintf("a = ad.read_h5ad(%s)", shQuote(h5_path)),
    "genes = ['STAR','CYP11A1','CYP17A1','CYB5A','HSD3B2','AKR1C3','AR']",
    "def dump(t, outp):",
    "    sub = a[a.obs['tissue'].astype(str) == t]",
    "    df = sub.obs[['donor_id','menopause','cell_type','assay']].copy()",
    "    df['celltype_level1'] = df['cell_type'].astype(str)",
    "    df['suspension_type'] = df['assay'].astype(str).map({'snRNA':'nucleus','scRNA':'cell'})",
    "    X = sub[:, genes].X.toarray()",
    "    for i, g in enumerate(genes): df[g] = X[:, i]",
    "    df.to_csv(outp, index=False)",
    sprintf("dump('Ovary', %s)", shQuote(ov_csv)),
    sprintf("dump('Breast', %s)", shQuote(br_csv))
  ), py_file)
  status <- system2(py_bin, shQuote(py_file))
  unlink(py_file)
  if (status != 0) stop("Failed to extract Ovary/Breast cells from ", h5_path)
}
ov <- fread(ov_csv)
br <- fread(br_csv)

res <- list()
genes_ov <- c("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "AKR1C3", "AR")

message("=== Fitting Ovary theca_interna lmer (REML) ===")
ov_ti <- ov[celltype_level1 == "theca_interna"]
for (g in genes_ov) {
  res[[paste("ti", g)]] <- fit_one(ov_ti, "Ovary", "theca_interna", "scRNA", g)
}

message("=== Fitting Ovary theca_stroma_cell lmer (REML) ===")
ov_ts <- ov[celltype_level1 == "theca_stroma_cell"]
for (g in genes_ov) {
  res[[paste("ts", g)]] <- fit_one(ov_ts, "Ovary", "theca_stroma_cell", "scRNA", g)
}

message("=== Fitting Breast luminal_cell_hormone_responsive lmer (REML) ===")
br_sn <- br[suspension_type == "nucleus"]
br_sc <- br[suspension_type == "cell"]
for (g in c("AKR1C3", "AR", "CYB5A")) {
  res[[paste("br_sn", g)]] <- fit_one(br_sn, "Breast", "luminal_cell_hormone_responsive", "snRNA", g, "all_donors")
  res[[paste("br_sc", g)]] <- fit_one(br_sc, "Breast", "luminal_cell_hormone_responsive", "scRNA", g, "all_donors")
}
# Sensitivity excluding single outlier donor P22 in Breast snRNA AKR1C3
res[["br_sn_AKR1C3_noP22"]] <- fit_one(
  br_sn[!grepl("^P22_", donor_id)],
  "Breast", "luminal_cell_hormone_responsive", "snRNA", "AKR1C3", "excl_P22"
)

out <- rbindlist(res)
# BH FDR within each tissue x cell_type x assay family (all_donors)
out[, p_adj := NA_real_]
out[note == "all_donors", p_adj := p.adjust(p_value, method = "BH"), by = .(tissue, cell_type, assay)]

fwrite(out, file.path(out_dir, "sc_lmer_results.tsv"), sep = "\t")
print(out[, .(tissue, cell_type, assay, gene, note, n_donors_lt50, n_donors_ge50,
              beta = round(beta_ge50_vs_lt50, 3), se = round(se, 3),
              df, t = round(t_value, 2), p = signif(p_value, 3),
              q = signif(p_adj, 3), icc = round(icc, 2))], nrows = 50)
