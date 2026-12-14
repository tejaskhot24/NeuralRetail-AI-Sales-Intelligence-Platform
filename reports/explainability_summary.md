# Demand Model Explainability

SHAP explainer: **random_forest_tuned** (tree member of the ensemble, series `Fashion`).

## Top demand drivers (mean |SHAP|)

| Rank | Feature | Plain-language meaning | Mean |SHAP| |
|---:|---|---|---:|
| 12 | `week_of_year` | time of year | 640.1 |
| 10 | `week` | week number | 574.9 |
| 8 | `expanding_mean` | long-run average revenue | 382.8 |
| 6 | `rolling_mean_8` | 8-week average revenue | 298.6 |
| 7 | `rolling_std_4` | recent revenue volatility | 259.8 |
| 11 | `month` | calendar month | 250.5 |
| 5 | `rolling_mean_4` | 4-week average revenue | 227.8 |
| 2 | `lag_2` | revenue two weeks ago | 156.4 |
| 16 | `days_to_next_holiday` | proximity to holidays | 104.3 |
| 3 | `lag_4` | revenue four weeks ago | 103.4 |

## Prediction intervals

- Backtest: last 12 weeks per category, recursive forecast
- **Empirical coverage: 75.0%** of actuals inside the interval (nominal ~80%)
- Mean interval width: £13,070 per category-week

Intervals widen with ensemble disagreement, so uncertain periods (holidays, trend breaks) show broader bands.