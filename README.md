# 🛒 NeuralRetail — AI Sales Intelligence Platform

NeuralRetail is an AI-powered Retail Sales Intelligence Platform developed using Machine Learning, FastAPI, PostgreSQL, and Streamlit. It analyzes retail transaction data to generate business insights such as customer segmentation, demand forecasting, churn prediction, and inventory optimization through an interactive dashboard.

The project is built using the **Online Retail II Dataset** and demonstrates an end-to-end Data Science workflow from data preprocessing and feature engineering to machine learning, visualization, and deployment-ready architecture.

---

# 🚀 Features

## 📦 Data Processing
- Data Cleaning
- Missing Value Handling
- Duplicate Removal
- Data Validation
- Revenue Calculation
- Feature Engineering
- RFM (Recency, Frequency, Monetary) Analysis

## 📊 Exploratory Data Analysis
- Monthly Revenue Trend
- Top Selling Products
- Customer Analysis
- Correlation Heatmap
- Missing Value Report
- Outlier Detection

## 🤖 Machine Learning
- Customer Segmentation using K-Means
- Demand Forecasting using Prophet
- Customer Churn Prediction using XGBoost
- Model Explainability using SHAP
- Experiment Tracking using MLflow

## 📦 Inventory Optimization
- Average Daily Demand
- Safety Stock Calculation
- Reorder Point Calculation
- Low Stock Detection

## 📈 Interactive Dashboard
- Executive Overview
- Sales Dashboard
- Customer Dashboard
- Demand Forecast Dashboard
- Inventory Dashboard
- Reports & Export

## 🌐 Backend
- FastAPI REST API
- PostgreSQL Database
- SQLAlchemy ORM

---

# 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, Prophet, XGBoost |
| Explainable AI | SHAP |
| Experiment Tracking | MLflow |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Backend | FastAPI |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Version Control | Git, GitHub |

---

# 🏗️ Project Architecture

```text
                Online Retail II Dataset
                         │
                         ▼
                Data Cleaning & Validation
                         │
                         ▼
                Feature Engineering (RFM)
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
 Customer        Demand Forecast     Inventory
Segmentation        (Prophet)       Optimization
 (K-Means)            │
          ▼              ▼
      Churn Prediction (XGBoost)
                         │
                         ▼
               PostgreSQL Database
                         │
                         ▼
                  FastAPI Backend
                         │
                         ▼
              Streamlit Dashboard
```

---

# 📂 Project Structure

```text
NeuralRetail/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│   ├── api.py
│   ├── api_client.py
│   ├── core.py
│   ├── crud.py
│   ├── data_prep.py
│   ├── db.py
│   ├── inventory.py
│   ├── models.py
│   ├── train_churn.py
│   ├── train_demand.py
│   ├── train_segments.py
│   ├── forecasting.py
│   └── forecast_experiment.py
│
├── tests/
│   └── test_forecasting.py
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# 📊 Machine Learning Models

| Module | Algorithm | Evaluation Metric |
|----------|-----------|------------------|
| Customer Segmentation | K-Means | Silhouette Score |
| Demand Forecasting | Prophet | MAPE, RMSE |
| Customer Churn Prediction | XGBoost | AUC-ROC, Precision, Recall, F1 |
| Model Explainability | SHAP | Feature Importance |

---

# 🗄️ Database

The project uses **PostgreSQL** as the primary database.

Data stored includes:

- Customers
- Sales Transactions
- Products
- Inventory Information
- Predictions
- Forecast Results

Database operations are implemented using **SQLAlchemy ORM**.

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/NeuralRetail-AI-Sales-Intelligence-Platform.git
cd NeuralRetail-AI-Sales-Intelligence-Platform
```

Create a virtual environment:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ⚙️ Environment Variables

Create a `.env` file in the project root.

```env
DATABASE_URL=postgresql+psycopg2://username:password@localhost:5432/neuralretail

FASTAPI_BASE_URL=http://127.0.0.1:8000
```

---

# ▶️ Run the Project

### Step 1 – Data Preparation

```bash
python src/data_prep.py
```

### Step 2 – Train Machine Learning Models

```bash
python src/train_segments.py

python src/train_demand.py

python src/train_churn.py

python src/inventory.py
```

### Step 3 – Start FastAPI

```bash
uvicorn src.api:app --reload
```

Swagger API Documentation:

```
http://127.0.0.1:8000/docs
```

### Step 4 – Launch Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard URL:

```
http://localhost:8501
```

---

# 📊 Dashboard Modules

- 🏠 Executive Overview
- 📈 Sales Dashboard
- 👥 Customer Dashboard
- 📉 Demand Forecast Dashboard
- 📦 Inventory Dashboard
- 📄 Reports & Export

---

# 📈 Demand Forecasting (Rigorous Evaluation)

The demand forecasting pipeline was rebuilt for rigorous, leakage-free evaluation. The old setup forecast **daily total revenue with a single Prophet model and one 30-day holdout** (MAPE 26.34%, RMSE 31,207.96). The new setup forecasts **weekly revenue by product category** (9 series, 936 weekly observations).

> **Important correction:** an earlier iteration of this pipeline reported MAPE 16.38% / WAPE 14.56%. Those numbers were inflated by two leakage sources — lag features inside the test window were built from *actual* future values (batch prediction), and same-week `orders`/`customers`/`units` aggregates (unknowable at forecast time) were used as features. After switching to honest recursive multi-step evaluation and dropping unknowable features, the true metrics below are higher — but they are the numbers the model will actually deliver in production.

## Methodology

- **Target:** weekly revenue per product category (totals roll up to business level)
- **Validation:** expanding-window rolling-origin CV (`TimeSeriesSplit`, 4 folds × 12-week test windows, 1-week gap). Models are refit per fold and forecast **recursively** — each prediction feeds the next week's lag features, exactly as in production. Lag/rolling features are shifted (`shift(1)`); contemporaneous `orders`/`customers`/`units` are excluded.
- **Metrics:** MAPE, WAPE, sMAPE, RMSE, MAE. WAPE is the primary ranking metric because MAPE explodes on near-zero actuals; RMSE is reported as secondary. All models and baselines are scored on identical (period, series, fold) rows.
- **Baselines:** naive, seasonal-naive (52-week), moving averages (4/8 weeks) — evaluated on the same CV folds
- **Models:** Ridge, XGBoost, LightGBM, Random Forest, tuned variants via **Optuna**, Prophet with UK holiday effects (single final-12-week holdout), and a top-3 ensemble
- **Explainability:** SHAP on the best tree model; prediction intervals calibrated to ~80% coverage from per-series out-of-fold residual bands (empirical coverage: 75–79%)
- **Artifacts:** `reports/forecast_model_comparison.csv`, `error_by_category.csv`, `error_by_month.csv`, `error_by_volume.csv`, `shap_feature_importance.csv`, `shap_top_drivers.csv`, `business_impact.csv`, `interval_coverage.csv`, `forecast_actual_vs_predicted.png`

## Model comparison (pooled rolling-origin CV, honest recursive forecast)

| Model | MAPE | WAPE | sMAPE | RMSE |
|-------|------|------|-------|------|
| **ensemble_top3** (RF_tuned + XGB_tuned + RF) | 50.36% | **25.51%** | 30.62% | 11,404 |
| random_forest_tuned | 62.14% | 26.19% | 31.91% | 11,523 |
| prophet* | 29.10% | 26.47% | 26.17% | 18,523 |
| xgboost_tuned | 37.56% | 26.75% | 32.09% | 11,469 |
| random_forest | 58.41% | 27.55% | 33.29% | 11,696 |
| xgboost | 51.65% | 30.50% | 35.25% | 12,217 |
| ridge | 44.72% | 33.29% | 43.24% | 12,489 |
| lightgbm | 50.36% | 35.91% | 39.39% | 13,682 |
| naive (baseline) | 64.89% | 39.92% | 54.94% | 14,183 |
| seasonal_naive | 75.33% | 49.58% | 68.94% | 17,355 |
| moving_average_4 | 93.50% | 48.33% | 51.03% | 16,831 |
| moving_average_8 | 101.47% | 48.84% | 51.17% | 16,902 |

\* Prophet evaluated on the final 12-week holdout only (no CV); all other rows are pooled over 4 rolling-origin folds. Per-fold mean ± std in `reports/forecast_model_comparison.csv`.

MAPE is high across *all* models (including baselines) because many category-weeks have near-zero actuals; **WAPE is the meaningful metric** and the ensemble's 25.5% WAPE is the best achieved.

## Before / after

| | Before (daily total, Prophet, 1 holdout) | After (weekly × category, ensemble, recursive CV) |
|---|---|---|
| Target granularity | daily total revenue | weekly revenue × 9 categories |
| Validation | single 30-day holdout | 4-fold rolling-origin CV, recursive forecast |
| Headline metric | MAPE 26.34%, RMSE 31,208 | **WAPE 25.51%** (MAPE 50.36% — see note above) |
| vs naive baseline | — | **36.1% less absolute error** on identical CV periods (**£1.19M** less error over the evaluation window) |
| vs Prophet | — | WAPE 25.51% vs 26.47%; RMSE 11.4k vs 18.5k |
| Prediction intervals | Prophet intervals | calibrated ~80% coverage (empirical 75–79%) |

## Key findings

1. **Leakage-free evaluation changes the story.** The honest recursive WAPE (25.5%) is far above the earlier leaky estimate (14.6%) — a cautionary example of why validation protocol matters more than model choice.
2. **Ensembling wins honestly:** the top-3 ensemble (tuned RF + tuned XGBoost + RF) beats every single model and all baselines on WAPE, with the lowest RMSE (11.4k vs Prophet's 18.5k).
3. **Baselines are weak on rolling-origin CV:** naive WAPE is 39.9% across folds (vs 25.7% on the easy final holdout) — single-holdout evaluation flatters simple models.
4. **Error concentrates in low-volume series:** "Seasonal" hits 213% MAPE / 33.7% WAPE; Stationery is the weakest by WAPE among high-volume categories (35.9%). WAPE, not MAPE, should drive decisions.
5. **Top demand drivers (SHAP):** time of year (week-of-year, calendar month), long-run and 8-week average revenue, revenue volatility, and lag-2 — seasonality and persistence dominate; same-week order/customer counts were removed as unknowable at forecast time.

## Commands

```bash
python src/enrich_data.py          # regenerate synthetic columns -> cleaned_data.csv (803,138 rows)
python src/forecast_experiment.py  # full pipeline: features -> CV -> tune -> ensemble -> artifacts -> MLflow
python -m pytest tests/ -q         # feature/metric unit tests
uvicorn src.api:app --reload       # includes POST /forecast/weekly
```

The FastAPI `POST /forecast` endpoint still serves the legacy daily Prophet model; `POST /forecast/weekly` serves the new ensemble (`models/best_forecast_model.pkl`).

---

# ☁️ Deployment

The application is designed to support deployment using:

- GitHub
- Streamlit Community Cloud
- FastAPI-compatible hosting
- PostgreSQL

**Live Demo:** *https://neuralretail-platform.streamlit.app*

---

# 📈 Future Improvements

- Real-time Sales Prediction
- Recommendation System
- Automated Model Retraining
- Role-Based Authentication
- Email Notifications
- Cloud Deployment
- CI/CD Pipeline

---

# 📷 Screenshots

Add screenshots after deployment.

```text
screenshots/executive_dashboard.png
screenshots/sales_dashboard.png
screenshots/customer_dashboard.png
screenshots/forecast_dashboard.png
screenshots/inventory_dashboard.png
```

---

# 📚 Dataset

This project is based on the **Online Retail II Dataset** from the UCI Machine Learning Repository.

**Dataset Source:**
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Data Enrichment

To better simulate a real-world multi-store retail environment and support advanced analytics, the original dataset was enriched during preprocessing.

The following enhancements were made:

- Added **Product Category** based on product descriptions.
- Added **Stock Level** for inventory optimization analysis.
- Added **Customer Type** (e.g., Regular, Premium, VIP) for customer analytics.
- Added **Payment Method** to simulate multiple payment channels.
- Updated selected **Country** values to represent a broader retail business scenario and improve regional sales analysis.
- Generated additional engineered features such as **Revenue** and **RFM (Recency, Frequency, Monetary)** metrics.

These enhancements were created solely for educational, research, and internship purposes. The original transaction records remain the foundation of the dataset, while the additional attributes enable richer business intelligence, machine learning, and dashboard visualizations.

---

# 👨‍💻 Author

**Tejas Khot**

B.Tech – Computer Science & Engineering

Sanjay Ghodawat University

---

# 📄 License

This project was developed for educational purposes, academic learning, and internship experience using a publicly available dataset.
