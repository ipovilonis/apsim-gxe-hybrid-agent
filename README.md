# Soybean G×E Crop Modeling, Quantitative Genetics & Hybrid ML + Traceable AI Agent

End-to-end, reproducible agronomy & data science pipeline integrating **mechanistic crop modeling (APSIM Next Generation via `apsimx`)**, **quantitative genetics / mixed models (`lme4`)**, **Enviromics + Hybrid Machine Learning (`scikit-learn`)**, and a **deterministic Tool-Calling AI Agent with LLMOps auditability** over a governed SQLite database.

> **Case Study:** Multi-Environment Trial (MET) simulation of **Soybean** across three contrasting Argentine Pampean environments (**Pergamino**, **Marcos Juárez**, and **Balcarce**), **10 real seasons (2014–2024 NASA POWER daily weather)**, **4 Maturity Groups (`Generic_MG3` to `Generic_MG6`)**, and **2 sowing windows** (**237 harvested G×E environments**).

---

## Architecture Overview

```text
NASA POWER API (Daily Weather 2014-2024)
        │
        ▼
[1] 01_apsim_met_simulation.R   ──► APSIM Next Generation (Models.exe via apsimx)
        │                           • 24 multi-year runs (3 sites × 4 MGs × 2 sowing windows)
        │                           • Extracts harvest traits + daily phenology-gated Enviromics (Fw, LAI, Radn, Tmax)
        ▼
Governed SQLite DB (data/gxe_apsim.db)
        │
        ├──► [2] 02_calibration_and_mixed_models.R  (lme4 REML LMM, G×E variance decomposition, validation diagnostics)
        ├──► [3] 03_hybrid_ml_benchmark.py          (Leave-Seasons-Out CV: Empirical ML vs Enviromics vs Hybrid APSIM+ML)
        └──► [4] 04_breeding_advisor_agent.py       (MCP-style Tool-Calling Agent + LLMOps JSONL audit trail)
```

---

## Key Scientific & Quantitative Results

### 1. Textbook Crossover G×E Interaction in the Argentine Pampas (APSIM Next Gen)
The mechanistic simulations with real NASA POWER weather reproduce a strong **crossover G×E interaction**:
- **Balcarce (Southeast BA — cooler, lower water stress `Fw ≈ 0.91–0.97`):** Short-cycle **`Generic_MG3`** dominates (**5,054 kg/ha** mean; **4,836 kg/ha** in late sowing, CV = 8.3%) while long-cycle **`Generic_MG6`** is penalized by thermal/photoperiod limits (**2,968 kg/ha**).
- **Pergamino & Marcos Juárez (Core Zone — higher summer evaporative demand, `Fw ≈ 0.61–0.74`):** Rankings invert — **`Generic_MG6`** and **`Generic_MG5`** outperform `Generic_MG3` by escaping peak critical-period drought stress.

![Soybean GxE Reaction Norms](outputs/fig1_gxe_reaction_norms.png)

### 2. Linear Mixed Model (REML `lme4`) — G×E Variance Decomposition
Fitting `yield_kgha ~ site_id + sowing_window + (1 | env_id) + (1 | cultivar) + (1 | cultivar:site_id)` confirms quantitatively why **site-specific positioning** is essential:

| Variance Component | Variance | Std. Dev. (kg/ha) | % Total Variance | Interpretation |
|---|---:|---:|---:|---|
| `env_id` (Site × Year) | 1,622,496 | 1,273.8 | **77.13 %** | Dominant inter-annual climate variability |
| `cultivar:site_id` (G×E) | 310,264 | 557.0 | **14.75 %** | Strong crossover G×E across Pampean regions |
| `Residual` | 170,947 | 413.5 | **8.13 %** | Within-environment residual |
| `cultivar` (Main effect) | ~0 | ~0 | **0.00 %** | Cancels out across sites due to crossover G×E |

### 3. Enviromics: Critical-Period Water Availability (`APSIM Fw`) vs. Yield
Extracting daily water stress (`Fw`, R1–R5) separates **water-limited environments** (Marcos Juárez & Pergamino) from **temperature/cycle-limited environments** (Balcarce, where `Fw ≈ 1.0` and maturity group drives the vertical spread):

![Enviromics Water Stress vs Yield](outputs/fig2_enviromics_water_stress.png)

### 4. Leave-Seasons-Out Cross-Validation: Mechanistic vs. Empirical vs. Hybrid ML
Evaluated via **5-fold `GroupKFold` by `season_year`** (predicting unseen seasons against a noisy multi-site field benchmark):

| Model Paradigm | RMSE (kg/ha) | MAE (kg/ha) | Out-of-Season $R^2$ | Takeaway |
|---|---:|---:|---:|---|
| `1. Empirical ML (Raw Climate)` | 948.0 | 758.0 | 0.637 | Raw seasonal averages miss phenological timing |
| `2. Enviromics ML (APSIM Covariates)` | 659.4 | 513.1 | 0.824 | **-30.4 % RMSE** using phenology-gated APSIM features |
| `0. Pure Mechanistic (APSIM only)` | 470.8 | 379.7 | 0.910 | Strong physical generalization, slight site bias |
| **`3. Hybrid (APSIM + ML Residual)`** | **274.0** | **212.9** | **0.970** | **-71.1 % RMSE vs Empirical ML**; best generalization |

---

## Traceable AI Agent & LLMOps Governance (`04_breeding_advisor_agent.py`)
To eliminate numerical hallucination in breeding decision support, the agent enforces **strict separation between deterministic computation (APSIM / R / SQLite) and natural-language orchestration**:
- **MCP-ready Tool Registry:** `query_gxe_ranking`, `analyze_limiting_factors`, `compare_hybrid_models`.
- **Governance & Audit Trail:** Every tool call is logged to `outputs/llmops_audit_log.jsonl` with UTC timestamp, arguments, exact SQL query executed, row count, latency, and `VERIFIED_DETERMINISTIC` status.

---

## How to Reproduce

### Requirements
- **APSIM Next Generation** (tested on `APSIM2026.12.8148.0`)
- **R >= 4.3:** `apsimx`, `nasapower`, `lme4`, `DBI`, `RSQLite`, `dplyr`, `tidyr`, `ggplot2`, `jsonlite`
- **Python >= 3.10:** `pandas`, `numpy`, `scikit-learn` (`pip install -r requirements.txt`)

### Execution Order
```bash
Rscript 01_apsim_met_simulation.R
Rscript 02_calibration_and_mixed_models.R
python 03_hybrid_ml_benchmark.py
python 04_breeding_advisor_agent.py
```
Outputs include the governed SQLite database (`data/gxe_apsim.db`), publication figures (`outputs/*.png`), reproducible HTML report (`outputs/gxe_apsim_hybrid_report.html`), and LLMOps audit log (`outputs/llmops_audit_log.jsonl`).

---

**Author:** Ignacio Sebastián Povilonis, Ph.D. · Agricultural Engineer & Data Scientist  
[LinkedIn](https://www.linkedin.com/in/ignacio-povilonis/) · [GitHub](https://github.com/ipovilonis)
