# ============================================================================
# 03 - Hormone Cell Atlas: data-overview figures
# ----------------------------------------------------------------------------
# Project : sleepMenopause - androgen decline and perimenopausal sleep
# Purpose : Summarise the single-cell Hormone Cell Atlas subset (ovary, adrenal,
#           breast) - donor counts, cell-type counts, cell totals and age-group
#           composition - used to contextualise the steroidogenic-enzyme and
#           androgen-receptor analyses (Supplementary Figure 3 / data overview).
# Input   : data_overview/3tissue_obs_ovary_adrenal_breast.csv
#           (NOT included - see "Data availability" in README.md)
# Output  : Data_condition_log.pdf, age_plot.pdf
# Depends : data.table, ggplot2, dplyr, stringr, scales, cowplot, rcartocolor
# ============================================================================

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(dplyr)
  library(stringr)
  library(scales)
  library(cowplot)
  library(rcartocolor)
})

options(datatable.fread.datatable = FALSE)

data_dir <- Sys.getenv("SLEEP_MENOPAUSE_DIR", ".")
out_dir  <- Sys.getenv("SLEEP_OUT_DIR", file.path(data_dir, "results"))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

anno <- fread(file.path(data_dir, "data_overview/3tissue_obs_ovary_adrenal_breast.csv"))

tissue_colors <- c(
  AdrenalGland = "#C83E4D",
  Ovary        = "#7E57A0",
  Breast       = "#2B5C8F"
)
tissue_levels <- names(tissue_colors)

# 1. Donor count per tissue
tmp <- as.data.frame.matrix(table(anno$tissue, anno$donor_id))
tmp[tmp > 0] <- 1
donor_df <- data.frame(
  tissue = factor(rownames(tmp), levels = tissue_levels),
  Number = rowSums(tmp)
)

p_donors <- ggplot(donor_df, aes(x = tissue, y = log10(Number), fill = tissue)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  theme_bw() +
  geom_text(aes(label = Number), hjust = -0.1) +
  theme(legend.position = "none", plot.title = element_text(hjust = 0.5), panel.grid = element_blank()) +
  ggtitle("Donor Number") +
  scale_fill_manual(values = tissue_colors) +
  scale_y_continuous(breaks = pretty_breaks())

# 2. Cell-type count per tissue
tmp <- as.data.frame.matrix(table(anno$tissue, anno$celltype_level1))
tmp[tmp > 0] <- 1
ct_df <- data.frame(
  tissue = factor(rownames(tmp), levels = tissue_levels),
  Number = rowSums(tmp)
)

p_celltypes <- ggplot(ct_df, aes(x = tissue, y = Number, fill = tissue)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  theme_bw() +
  geom_text(aes(label = Number), hjust = -0.1) +
  theme(legend.position = "none", plot.title = element_text(hjust = 0.5), panel.grid = element_blank()) +
  ggtitle("Celltype Number") +
  scale_fill_manual(values = tissue_colors) +
  scale_y_continuous(breaks = pretty_breaks())

# 3. Total cells per tissue
cell_df <- as.data.frame(table(anno$tissue))
colnames(cell_df) <- c("tissue", "Number")
cell_df$tissue <- factor(cell_df$tissue, levels = tissue_levels)

p_cells <- ggplot(cell_df, aes(x = tissue, y = log10(Number), fill = tissue)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  theme_bw() +
  geom_text(aes(label = Number), hjust = 0.5) +
  theme(legend.position = "none", panel.grid = element_blank(), plot.title = element_text(hjust = 0.5)) +
  ggtitle("Cell Number") +
  scale_fill_manual(values = tissue_colors) +
  scale_y_continuous(breaks = pretty_breaks())

ggsave(
  file.path(out_dir, "Data_condition_log.pdf"),
  plot_grid(p_donors, p_celltypes, p_cells, ncol = 1),
  height = 5, width = 6.5
)

# 4. Age-group (<50 vs >=50 y) composition per tissue
anno$bar <- 0
anno$menopause <- factor(anno$menopause, levels = c(">=50", "<50"))
my_colors <- rev(colorRampPalette(carto_pal(7, "ArmyRose"))(length(unique(na.omit(anno$menopause)))))

age_list <- lapply(tissue_levels, function(tiss) {
  sub <- anno[anno$tissue == tiss, ]
  ggplot(sub, aes(x = bar)) +
    geom_bar(aes(fill = menopause), position = "fill", stat = "count") +
    coord_flip() +
    theme_bw() +
    theme(
      panel.grid = element_blank(),
      plot.title = element_text(hjust = 0.5),
      text = element_text(size = 15),
      axis.text.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.title.y = element_blank()
    ) +
    ggtitle(paste("age_group -", tiss)) +
    scale_fill_manual(name = "age_group", values = my_colors)
})

ggsave(
  file.path(out_dir, "age_plot.pdf"),
  plot_grid(plotlist = age_list, ncol = 1),
  height = 5, width = 6.5
)
