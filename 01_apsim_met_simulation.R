# ==============================================================================
# 01_apsim_met_simulation.R
# Multi-Environment Trial (MET) Soybean GxE Simulation in APSIM Next Generation
# Sites: Pergamino (BA), Marcos Juarez (CBA), Balcarce (BA) — Argentina
# Weather: Real daily weather from NASA POWER (2014-2024)
# Genotypes: Generic_MG3, Generic_MG4, Generic_MG5, Generic_MG6
# Sowing windows: Early (15-Oct to 10-Nov) & Late (25-Nov to 20-Dec)
# Output: Governed SQLite database (data/gxe_apsim.db) + CSV tables
# ==============================================================================

suppressPackageStartupMessages({
  library(apsimx)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(DBI)
  library(RSQLite)
})

# Configure APSIM Next Generation executable (use Windows 8.3 short path so apsimx sees no spaces)
apsim_exe <- shortPathName("C:/Program Files/APSIM2026.12.8148.0/bin/Models.exe")
apsim_tpl <- "C:/Program Files/APSIM2026.12.8148.0/Examples/Soybean.apsimx"
apsimx_options(exe.path = apsim_exe, warn.versions = FALSE)

proj_dir <- "C:/Users/sofia/Documents/aplications_jobs/apsim-gxe-hybrid-agent"
weather_dir <- file.path(proj_dir, "data", "weather")
sim_dir <- file.path(proj_dir, "data", "sims")
dir.create(weather_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(sim_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Define Pampean Target Population of Environments (TPE)
sites <- data.frame(
  site_id = c("Pergamino", "MarcosJuarez", "Balcarce"),
  province = c("Buenos Aires (Zona Nucleo)", "Cordoba (Zona Nucleo)", "Buenos Aires (Sudeste)"),
  lon = c(-60.57, -62.10, -58.26),
  lat = c(-33.89, -32.70, -37.85),
  stringsAsFactors = FALSE
)

# 2. Download real daily weather from NASA POWER (2014-2024)
cat("=== Step 1: Downloading NASA POWER daily weather (2014-2024) ===\n")
weather_daily_list <- list()

for (i in seq_len(nrow(sites))) {
  s <- sites[i, ]
  met_file <- file.path(weather_dir, paste0(s$site_id, ".met"))
  if (!file.exists(met_file)) {
    cat(sprintf("  Fetching NASA POWER for %s (lon=%.2f, lat=%.2f)...\n", s$site_id, s$lon, s$lat))
    met_obj <- get_power_apsim_met(
      lonlat = c(s$lon, s$lat),
      dates = c("2014-01-01", "2024-12-31"),
      filename = paste0(s$site_id, ".met"),
      wrt.dir = weather_dir
    )
  } else {
    cat(sprintf("  Using cached weather: %s\n", met_file))
    met_obj <- read_apsim_met(paste0(s$site_id, ".met"), src.dir = weather_dir)
  }
  w_df <- as.data.frame(met_obj) %>%
    mutate(
      site_id = s$site_id,
      date = as.Date(day - 1, origin = paste0(year, "-01-01")),
      month = as.integer(format(date, "%m"))
    )
  weather_daily_list[[s$site_id]] <- w_df
}
weather_daily <- bind_rows(weather_daily_list)

# 3. Helper to build customized .apsimx JSON from official Soybean template
build_soybean_apsimx <- function(template_path, out_path, met_path, cultivar,
                                 start_sow, end_sow, sim_start = "2014-07-01T00:00:00",
                                 sim_end = "2024-06-30T00:00:00") {
  j <- jsonlite::fromJSON(template_path, simplifyVector = FALSE)

  # Recursive walker to update Clock, Weather, Report, Manager
  update_node <- function(node) {
    ntype <- if (!is.null(node[["$type"]])) node[["$type"]] else ""
    nname <- if (!is.null(node[["Name"]])) node[["Name"]] else ""

    if (grepl("Models\\.Clock", ntype)) {
      node$Start <- sim_start
      node$End <- sim_end
    }
    if (grepl("Models\\.Climate\\.Weather", ntype)) {
      node$FileName <- normalizePath(met_path, winslash = "/")
    }
    if (grepl("Models\\.Report", ntype) && nname == "Report") {
      node$EventNames <- list("[Soybean].Harvesting")
      node$VariableNames <- list(
        "[Clock].Today",
        "[Soybean].Phenology.Stage",
        "[Soybean].AboveGround.Wt",
        "[Soybean].Grain.Total.Wt*10 as Yield_kgha",
        "[Soybean].Grain.Number",
        "[Soybean].Grain.Size",
        "[Soybean].Grain.NConc",
        "[Soybean].Leaf.LAI",
        "[Weather].Rain"
      )
    }
    if (grepl("Models\\.Manager", ntype) && grepl("Sow", nname)) {
      for (k in seq_along(node$Parameters)) {
        key <- node$Parameters[[k]]$Key
        if (key == "StartDate") node$Parameters[[k]]$Value <- start_sow
        if (key == "EndDate") node$Parameters[[k]]$Value <- end_sow
        if (key == "CultivarName") node$Parameters[[k]]$Value <- cultivar
        if (key == "MinESW") node$Parameters[[k]]$Value <- "50.0"
        if (key == "MinRain") node$Parameters[[k]]$Value <- "10.0"
      }
    }
    if (!is.null(node$Children) && length(node$Children) > 0) {
      node$Children <- lapply(node$Children, update_node)
    }
    node
  }

  j <- update_node(j)

  # Also add a DailyReport for Enviromics (stress, LAI, phenology, weather)
  add_daily_report <- function(node) {
    ntype <- if (!is.null(node[["$type"]])) node[["$type"]] else ""
    if (grepl("Models\\.Core\\.Zone", ntype)) {
      # Find existing Report and clone for daily enviromics
      rep_idx <- which(vapply(node$Children, function(x) grepl("Models\\.Report", x[["$type"]] %||% ""), logical(1)))
      if (length(rep_idx) > 0) {
        daily_rep <- node$Children[[rep_idx[1]]]
        daily_rep$Name <- "DailyEnviromics"
        daily_rep$EventNames <- list("[Clock].DoReport")
        daily_rep$VariableNames <- list(
          "[Clock].Today",
          "[Soybean].Phenology.Stage",
          "[Soybean].Leaf.LAI",
          "[Soybean].Leaf.Fw as WaterStress_Fw",
          "[Soybean].AboveGround.Wt",
          "[Weather].MaxT",
          "[Weather].MinT",
          "[Weather].Radn",
          "[Weather].Rain"
        )
        node$Children[[length(node$Children) + 1]] <- daily_rep
      }
    } else if (!is.null(node$Children) && length(node$Children) > 0) {
      node$Children <- lapply(node$Children, add_daily_report)
    }
    node
  }
  `%||%` <- function(a, b) if (!is.null(a)) a else b
  j <- add_daily_report(j)

  jsonlite::write_json(j, out_path, auto_unbox = TRUE, null = "null", pretty = TRUE)
}

# 4. Run G x E x Sowing-Date Factorial in APSIM Next Generation
cultivars <- c("Generic_MG3", "Generic_MG4", "Generic_MG5", "Generic_MG6")
sowing_windows <- data.frame(
  sowing_window = c("Early", "Late"),
  start_sow = c("15-oct", "25-nov"),
  end_sow = c("10-nov", "20-dec"),
  stringsAsFactors = FALSE
)

cat("=== Step 2: Running APSIM Next Generation GxE Simulations (24 multi-year runs) ===\n")
harvest_all <- list()
enviromics_all <- list()

run_idx <- 0
for (i in seq_len(nrow(sites))) {
  s <- sites[i, ]
  met_path <- file.path(weather_dir, paste0(s$site_id, ".met"))
  for (cv in cultivars) {
    for (w in seq_len(nrow(sowing_windows))) {
      sw <- sowing_windows[w, ]
      run_idx <- run_idx + 1
      sim_name <- sprintf("soy_%s_%s_%s.apsimx", s$site_id, cv, sw$sowing_window)
      sim_path <- file.path(sim_dir, sim_name)

      build_soybean_apsimx(
        template_path = apsim_tpl,
        out_path = sim_path,
        met_path = met_path,
        cultivar = cv,
        start_sow = sw$start_sow,
        end_sow = sw$end_sow
      )

      # Execute APSIM via Models.exe (through apsimx wrapper)
      res_list <- tryCatch({
        apsimx(sim_name, src.dir = sim_dir, value = "all", simplify = FALSE, cleanup = FALSE)
      }, error = function(e) {
        cat(sprintf("  [WARN] Error in %s: %s\n", sim_name, e$message))
        NULL
      })

      if (!is.null(res_list)) {
        # Read directly from generated SQLite db for full fidelity
        db_file <- sub("\\.apsimx$", ".db", sim_path)
        if (file.exists(db_file)) {
          con_s <- dbConnect(SQLite(), db_file)
          tbls <- dbListTables(con_s)
          if ("Report" %in% tbls) {
            h_df <- dbReadTable(con_s, "Report") %>%
              mutate(
                site_id = s$site_id,
                province = s$province,
                cultivar = cv,
                sowing_window = sw$sowing_window,
                harvest_date = as.Date(substr(`Clock.Today`, 1, 10)),
                season_year = as.integer(format(harvest_date, "%Y"))
              )
            harvest_all[[run_idx]] <- h_df
          }
          if ("DailyEnviromics" %in% tbls) {
            d_df <- dbReadTable(con_s, "DailyEnviromics") %>%
              mutate(
                date = as.Date(substr(`Clock.Today`, 1, 10)),
                month = as.integer(format(date, "%m")),
                year = as.integer(format(date, "%Y")),
                # Southern hemisphere crop season year (Jul-Jun -> harvest year)
                season_year = ifelse(month >= 7, year + 1L, year)
              )

            # Summarize physiological enviromics covariates per season
            env_sum <- d_df %>%
              group_by(season_year) %>%
              summarise(
                # Raw seasonal climate (Nov-Mar)
                raw_rain_nov_mar = sum(Weather.Rain[month %in% c(11, 12, 1, 2, 3)], na.rm = TRUE),
                raw_tmax_nov_mar = mean(Weather.MaxT[month %in% c(11, 12, 1, 2, 3)], na.rm = TRUE),
                raw_tmin_nov_mar = mean(Weather.MinT[month %in% c(11, 12, 1, 2, 3)], na.rm = TRUE),
                raw_radn_nov_mar = mean(Weather.Radn[month %in% c(11, 12, 1, 2, 3)], na.rm = TRUE),
                # APSIM mechanistic Enviromics covariates (phenology-gated)
                max_lai = max(Soybean.Leaf.LAI, na.rm = TRUE),
                days_active = sum(Soybean.Phenology.Stage > 1 & Soybean.Phenology.Stage < 10, na.rm = TRUE),
                days_repro = sum(Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 10, na.rm = TRUE),
                # Water stress Fw (1 = no stress, 0 = severe stress) during critical period (stage 6-9)
                mean_fw_critical = mean(WaterStress_Fw[Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 10], na.rm = TRUE),
                stress_days_critical = sum(WaterStress_Fw < 0.7 & Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 10, na.rm = TRUE),
                radn_critical_sum = sum(Weather.Radn[Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 10], na.rm = TRUE),
                tmax_flowering_mean = mean(Weather.MaxT[Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 8], na.rm = TRUE),
                rain_repro_sum = sum(Weather.Rain[Soybean.Phenology.Stage >= 6 & Soybean.Phenology.Stage < 10], na.rm = TRUE),
                .groups = "drop"
              ) %>%
              mutate(
                site_id = s$site_id,
                cultivar = cv,
                sowing_window = sw$sowing_window
              )
            enviromics_all[[run_idx]] <- env_sum
          }
          dbDisconnect(con_s)
        }
      }
      if (run_idx %% 6 == 0) cat(sprintf("  Completed %d / 24 multi-year APSIM runs...\n", run_idx))
    }
  }
}

harvest_df <- bind_rows(harvest_all)
enviromics_df <- bind_rows(enviromics_all)

# Join harvest outcomes with Enviromics covariates
met_dataset <- harvest_df %>%
  rename(
    yield_kgha = Yield_kgha,
    biomass_gm2 = Soybean.AboveGround.Wt,
    grain_number = Soybean.Grain.Number,
    grain_size = Soybean.Grain.Size,
    grain_n_conc = Soybean.Grain.NConc
  ) %>%
  select(site_id, province, cultivar, sowing_window, season_year, harvest_date,
         yield_kgha, biomass_gm2, grain_number, grain_size, grain_n_conc) %>%
  left_join(enviromics_df, by = c("site_id", "cultivar", "sowing_window", "season_year")) %>%
  mutate(
    env_id = paste(site_id, season_year, sep = "_"),
    harvest_date = as.character(harvest_date)
  ) %>%
  filter(!is.na(yield_kgha), yield_kgha > 0)

cat(sprintf("\n=== Step 3: Persisting governed SQLite database (%d GxE trial rows) ===\n", nrow(met_dataset)))

db_out <- file.path(proj_dir, "data", "gxe_apsim.db")
if (file.exists(db_out)) file.remove(db_out)
con <- dbConnect(SQLite(), db_out)
dbWriteTable(con, "sites", sites, overwrite = TRUE)
dbWriteTable(con, "met_simulations", met_dataset, overwrite = TRUE)
dbWriteTable(con, "weather_daily", weather_daily %>% mutate(date = as.character(date)), overwrite = TRUE)
dbDisconnect(con)

write.csv(met_dataset, file.path(proj_dir, "data", "met_simulations.csv"), row.names = FALSE)

cat("Summary of simulated Soybean Yield (kg/ha) by Site & Cultivar:\n")
print(
  met_dataset %>%
    group_by(site_id, cultivar) %>%
    summarise(n = n(), mean_yield = round(mean(yield_kgha), 0), sd_yield = round(sd(yield_kgha), 0),
              mean_fw_crit = round(mean(mean_fw_critical, na.rm = TRUE), 2), .groups = "drop")
)
cat("DONE: 01_apsim_met_simulation.R\n")
