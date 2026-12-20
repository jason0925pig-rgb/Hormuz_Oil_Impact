# COMP0212 Modelling and Simulation — Group 13 Project

**Topic:** Strait of Hormuz Tanker Flows & Oil Price Shocks  
**Team:** Zhuang Jiang (25043451) & Aaron Cai (25021469)  
**Repository:** https://github.com/jason0925pig-rgb/Hormuz_Oil_Impact

---

## 1. Repository Structure

- **`data/hormuz_oil_dataset.xlsx`** — Consolidated single-file Excel dataset (**140 KB**, 9 sheets: `data_guide` plus only the 8 daily/monthly source series actively used in modelling and figure generation).
- **`analysis/`**
  - `run_modeling_and_plots.py` — Main pipeline (relative paths): aligns all 705 daily observations (`2025-01-01` to `2026-12-06`), calibrates memoryless ODE vs. Coupled DDE, executes `N = 500` Euler–Maruyama SDDE Monte Carlo simulations, runs $\pm 25\%$ sensitivity analysis, saves `model_metrics_summary.json`, and generates Figures `fig1`–`fig5`.
  - `make_simple_talk_plots.py` — Generates simplified macro comparison and Feb–Apr 2026 zoom-in plots (`fig_simple1_*`, `fig_simple2_*`).
  - `model_metrics_summary.json` — Exported summary metrics across validation, ablation, Monte Carlo, and sensitivity runs.
  - `figures/` — Generated publication PNG figures.
- **`requirements.txt`** & **`.gitignore`** — Clean Python dependencies and repo exclusions.

---

## 2. Quick Reproduction

Requires Python 3.10+ (`numpy`, `pandas`, `scipy`, `matplotlib`, `openpyxl`):

```bash
pip install -r requirements.txt
python analysis/run_modeling_and_plots.py
python analysis/make_simple_talk_plots.py
```

---

## 3. Summary of Verified Results

- **Window & Cross-Source Check:** 705 daily observations (`2025-01-01` to `2026-12-06`); HiFleet AIS vs. IMF PortWatch overlap (`328` days in 2026): Pearson `r = 0.9389`.
- **2026 Shock:** Hormuz daily tanker transits fell **-95%** (`48.18 -> 2.28` tankers/day) from `2026-02-28`, while Dubai crude futures surged to `$137.82/bbl` on `2026-03-19` (**~17-day delay** after Mar 2 collapse); rolling 7d tanker flow vs. Dubai correlation: `r = -0.7594`.
- **ODE vs. Coupled DDE Ablation:**
  - Memoryless ODE ($\tau_{\mathrm{ship}}=0,\;\tau_{\mathrm{fb}}=0$): `RMSE = 10.599 USD/bbl`, `MAE = 8.242`, `R² = 0.6556`.
  - Coupled DDE ($\tau_{\mathrm{ship}}=3\;\mathrm{d},\;\tau_{\mathrm{fb}}=21\;\mathrm{d}$): `RMSE = 10.182 USD/bbl`, `MAE = 8.099`, `R² = 0.6822`.
- **Stochastic SDDE ($N = 500$ Monte Carlo runs):**
  - Pre-crisis vs. crisis OU shock diffusion: $\sigma_{\mathrm{pre}} = 6.8443 \to \sigma_{\mathrm{crisis}} = 11.0725$ (`+61.8%` jump).
  - Empirical 95% Monte Carlo prediction envelope covers **`97.305%`** of observed daily Dubai crude prices.
