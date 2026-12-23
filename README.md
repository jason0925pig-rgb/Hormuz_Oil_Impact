# Hormuz tanker traffic and Dubai crude futures

COMP0212 Modelling and Simulation, Group 13 — Zhuang Jiang and Aaron Cai.

This project examines how changes in tanker traffic and freight rates relate to Dubai crude futures. We compare a model without explicit delays with a two-state delay model, then examine the effect of random shocks and parameter changes.

## Run the analysis

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
python analysis/run_modeling_and_plots.py
python analysis/make_simple_talk_plots.py
```

Run the main script first: the second script reads its fitted parameters from the generated metrics file. Both scripts save PNGs to `analysis/figures/`.

## Files

- `data/hormuz_oil_dataset.xlsx`: input workbook. Its `data_guide` sheet describes the input series; the data cover daily or monthly observations as applicable.
- `analysis/run_modeling_and_plots.py`: data alignment, calibration, lag analysis, Monte Carlo simulation and sensitivity analysis.
- `analysis/make_simple_talk_plots.py`: two plots used in the presentation.
- `analysis/model_metrics_summary.json`: saved numerical results.
- `requirements.txt`: Python dependencies.

## Results

The model uses a daily calendar from 1 January 2025 to 6 December 2026 (705 days). Tanker capacity is a proxy for shipping activity, not actual crude cargo or measured inventory. The HiFleet and PortWatch tanker counts have a correlation of 0.9389 over 328 overlapping days.

| Model | Shipping delay (days) | Feedback delay (days) | RMSE (USD/bbl) | MAE (USD/bbl) | R² |
|---|---:|---:|---:|---:|---:|
| No explicit delay | 0 | 0 | 10.599 | 8.242 | 0.6556 |
| DDE | 3 | 21 | 10.182 | 8.099 | 0.6822 |

The delayed model reduces historical RMSE by about 4%. The pointwise central 95% interval from 500 simulations covers 97.305% of the aligned historical prices. Both results are in-sample; independent future data would be needed to establish forecasting performance. Non-trading days are included in the aligned calendar. See the report for assumptions, discussion, contributions and AI-use disclosure.
