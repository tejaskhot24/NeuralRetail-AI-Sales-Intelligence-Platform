# Notebooks

Exploratory analysis for NeuralRetail.

- `01_eda.ipynb` — exploratory data analysis on the Online Retail II dataset
  (sales trends, missing values, outliers, RFM overview).

For reproducible production analytics, prefer the `src/` pipeline scripts:

```bash
python src/data_quality.py        # data-quality funnel + report
python src/customer_analytics.py  # RFM segments, CLV, cohorts
python src/business_insights.py   # Pareto, baskets, findings
python src/forecast_experiment.py # model comparison + best model
```
