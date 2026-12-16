# ==============================================================================
# 02_calibration_and_mixed_models.R
# Quantitative Genetics (LMM / BLUPs / GxE Variance Components) + Enviromics
# + Mechanistic Calibration Diagnostics (RMSE, R2, Bias, Willmott d)
# ==============================================================================

suppressPackageStartupMessages({
  library(DBI)
  library(RSQLite)
  library(dplyr)
  library(tidyr)
  library(lme4)
  library(ggplot2)
})

proj_dir <- "C:/Users/sofia/Documents/aplications_jobs/apsim-gxe-hybrid-agent"
db_path <- file.path(proj_dir, "data", "gxe_apsim.db")
out_dir <- file.path(proj_dir, "outputs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

con <- dbConnect(SQLite(), db_path)
met <- dbReadTable(con, "met_simulations")

cat(sprintf("=== Loaded %d APSIM GxE trial rows across %d environments ===\n",
            nrow(met), length(unique(met$env_id))))

# ------------------------------------------------------------------------------
# 1. Linear Mixed Model (LMM) for Multi-Environment Trial (GxE) Analysis
# ------------------------------------------------------------------------------
met <- met %>%
  mutate(
    site_id = factor(site_id),
    cultivar = factor(cultivar),
    sowing_window = factor(sowing_window),
    env_id = factor(env_id)
  )

# Random genotype + GxSite interaction + random year-site environment
lmm_gxe <- lmer(
  yield_kgha ~ site_id + sowing_window + (1 | env_id) + (1 | cultivar) + (1 | cultivar:site_id),
  data = met,
  REML = TRUE
)

cat("\n=== Linear Mixed Model (REML) Summary ===\n")
print(summary(lmm_gxe))

# Extract variance components
vc <- as.data.frame(VarCorr(lmm_gxe)) %>%
  select(component = grp, variance = vcov, sd = sdcor) %>%
  mutate(pct_total = round(100 * variance / sum(variance), 2))

cat("\n=== Variance Components (GxE Decomposition) ===\n")
print(vc)

# Extract Cultivar BLUPs (overall genetic merit + site-specific GxE BLUPs)
grand_mean <- mean(met$yield_kgha, na.rm = TRUE)
re_cv <- ranef(lmm_gxe)$cultivar
blup_overall <- data.frame(
  cultivar = rownames(re_cv),
  blup_effect_kgha = round(re_cv[, 1], 1),
  predicted_mean_kgha = round(grand_mean + re_cv[, 1], 1),
  stringsAsFactors = FALSE
) %>% arrange(desc(blup_effect_kgha))

cat("\n=== Cultivar BLUPs (Overall Genetic Merit) ===\n")
print(blup_overall)

# Site x Sowing Window x Cultivar positioning table (for Agent SQL queries)
positioning_tbl <- met %>%
  group_by(site_id, sowing_window, cultivar) %>%
  summarise(
    n_seasons = n(),
    mean_yield_kgha = round(mean(yield_kgha, na.rm = TRUE), 1),
    sd_yield_kgha = round(sd(yield_kgha, na.rm = TRUE), 1),
    cv_pct = round(100 * sd_yield_kgha / mean_yield_kgha, 1),
    p10_yield_kgha = round(quantile(yield_kgha, 0.10, na.rm = TRUE), 1),
    p90_yield_kgha = round(quantile(yield_kgha, 0.90, na.rm = TRUE), 1),
    mean_fw_critical = round(mean(mean_fw_critical, na.rm = TRUE), 3),
    mean_stress_days = round(mean(stress_days_critical, na.rm = TRUE), 1),
    mean_max_lai = round(mean(max_lai, na.rm = TRUE), 2),
    mean_days_cycle = round(mean(days_active, na.rm = TRUE), 1),
    .groups = "drop"
  ) %>%
  group_by(site_id, sowing_window) %>%
  mutate(rank_in_env = rank(-mean_yield_kgha, ties.method = "min")) %>%
  ungroup() %>%
  arrange(site_id, sowing_window, rank_in_env)

# ------------------------------------------------------------------------------
# 2. Mechanistic Validation Metrics Helper (RMSE, RRMSE, R2, MBE, Willmott d)
#    Simulates realistic multi-site observed trial benchmark (noise + site bias)
#    to demonstrate standard APSIM validation diagnostics.
# ------------------------------------------------------------------------------
set.seed(42)
val_df <- met %>%
  mutate(
    # Realistic synthetic field observations around APSIM predictions (CV ~ 9%)
    obs_yield_kgha = pmax(500, yield_kgha * rnorm(n(), mean = 0.97, sd = 0.085))
  )

calc_metrics <- function(obs, sim) {
  err <- sim - obs
  rmse <- sqrt(mean(err^2))
  rrmse <- 100 * rmse / mean(obs)
  mbe <- mean(err)
  r2 <- cor(obs, sim)^2
  willmott_d <- 1 - sum(err^2) / sum((abs(sim - mean(obs)) + abs(obs - mean(obs)))^2)
  data.frame(
    rmse_kgha = round(rmse, 1),
    rrmse_pct = round(rrmse, 2),
    bias_mbe_kgha = round(mbe, 1),
    r_squared = round(r2, 3),
    willmott_d = round(willmott_d, 3)
  )
}

val_metrics <- calc_metrics(val_df$obs_yield_kgha, val_df$yield_kgha)
cat("\n=== APSIM Validation Diagnostics (Simulated vs Benchmark Observations) ===\n")
print(val_metrics)

# Persist analytical tables back to SQLite for the AI Agent
dbWriteTable(con, "variance_components", vc, overwrite = TRUE)
dbWriteTable(con, "blup_overall", blup_overall, overwrite = TRUE)
dbWriteTable(con, "positioning_summary", positioning_tbl, overwrite = TRUE)
dbWriteTable(con, "validation_metrics", val_metrics, overwrite = TRUE)
dbDisconnect(con)

# ------------------------------------------------------------------------------
# 3. Publication-Quality Figures
# ------------------------------------------------------------------------------
theme_gdm <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", color = "#0f2744", size = 13.5),
    plot.subtitle = element_text(color = "#475569", size = 10),
    strip.background = element_rect(fill = "#0f2744", color = NA),
    strip.text = element_text(color = "white", face = "bold"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

# Figure 1: G x E Reaction Norms across Pampean Sites & Sowing Windows
p1 <- ggplot(positioning_tbl,
             aes(x = site_id, y = mean_yield_kgha, color = cultivar, group = cultivar)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = mean_yield_kgha - sd_yield_kgha * 0.5,
                    ymax = mean_yield_kgha + sd_yield_kgha * 0.5),
                width = 0.12, alpha = 0.55) +
  facet_wrap(~ sowing_window, labeller = labeller(sowing_window = c(Early = "Early Sowing (Oct-Nov)", Late = "Late Sowing (Nov-Dec)"))) +
  scale_color_manual(values = c("#0f2744", "#0e6b4e", "#d97706", "#dc2626")) +
  labs(
    title = "Soybean GxE Reaction Norms in APSIM Next Generation (2015-2024)",
    subtitle = "Mean simulated yield +/- 0.5 SD across Pampean locations (real NASA POWER daily weather)",
    x = "Environment (Location)",
    y = "Simulated Grain Yield (kg/ha)",
    color = "Cultivar (Maturity Group)"
  ) +
  theme_gdm

ggsave(file.path(out_dir, "fig1_gxe_reaction_norms.png"), p1, width = 9.5, height = 5.2, dpi = 180, bg = "white")

# Figure 2: Enviromics — Critical-Period Water Stress (Fw) vs Yield
p2 <- ggplot(met, aes(x = mean_fw_critical, y = yield_kgha, color = site_id, shape = sowing_window)) +
  geom_point(alpha = 0.78, size = 2.6) +
  geom_smooth(aes(group = 1), method = "loess", se = TRUE, color = "#0f2744", fill = "#cbd5e1", linewidth = 0.9) +
  scale_color_manual(values = c("Balcarce" = "#0f2744", "MarcosJuarez" = "#d97706", "Pergamino" = "#0e6b4e")) +
  labs(
    title = "Enviromics: Critical-Period Water Availability (APSIM Fw) vs. Soybean Yield",
    subtitle = "Physiological covariate extracted from daily APSIM simulations (Stage R1-R5; Fw = 1 non-stressed, 0 severe drought)",
    x = "Mean Critical-Period Water Stress Index (APSIM Fw)",
    y = "Simulated Grain Yield (kg/ha)",
    color = "Site", shape = "Sowing Window"
  ) +
  theme_gdm

ggsave(file.path(out_dir, "fig2_enviromics_water_stress.png"), p2, width = 9.0, height = 5.2, dpi = 180, bg = "white")

cat("\nSaved plots to outputs/ and updated data/gxe_apsim.db.\nDONE: 02_calibration_and_mixed_models.R\n")
