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

The demand forecasting pipeline was rebuilt for rigorous, leakage-free evaluation. The old setup forecast **daily total revenue with a single Prophet model and one 30-day holdout** (MAPE 26.34%, RMSE 31,207.96). The new setup forecasts **weekly revenue by product category** (9 series, 936 weekly observations) with rolling-origin cross-validation.

## Methodology

- **Target:** weekly revenue per product category (totals roll up to business level)
- **Validation:** expanding-window rolling-origin CV (`TimeSeriesSplit`, 3 folds × 12-week test windows, 1-week gap). Lag/rolling features are shifted (`shift(1)`) so no future information leaks into training.
- **Metrics:** MAPE, WAPE, sMAPE, RMSE, MAE. WAPE is the primary ranking metric because MAPE explodes on near-zero actuals; RMSE is reported as secondary.
- **Baselines:** naive, seasonal-naive (52-week), moving averages (4/8 weeks)
- **Models:** Ridge, XGBoost, LightGBM, Random Forest, tuned variants via **Optuna** (15 trials), Prophet with UK holiday effects, and a top-3 ensemble
- **Explainability:** SHAP on the best tree model; prediction intervals from ensemble member spread / Prophet intervals
- **Artifacts:** `reports/forecast_model_comparison.csv`, `error_by_category.csv`, `error_by_month.csv`, `error_by_volume.csv`, `shap_feature_importance.csv`, `business_impact.csv`, `forecast_actual_vs_predicted.png`

## Model comparison (pooled rolling-origin CV)

| Model | MAPE | WAPE | sMAPE | RMSE |
|-------|------|------|-------|------|
| **ensemble_top3** | **16.38%** | **14.56%** | **15.44%** | 8,984 |
| random_forest_tuned | 17.84% | 15.12% | 16.33% | 9,627 |
| ridge | 21.35% | 15.31% | 24.18% | 8,461 |
| random_forest | 18.48% | 15.53% | 16.58% | 9,652 |
| xgboost | 22.83% | 18.88% | 19.46% | 10,490 |
| lightgbm | 68.84% | 22.19% | 28.53% | 10,664 |
| naive (baseline) | 25.52% | 26.16% | 31.28% | 19,452 |
| prophet | 27.68% | 27.58% | 25.55% | 18,746 |
| seasonal_naive | 32.50% | 41.88% | 42.03% | 23,660 |

Full table with per-fold mean ± std: `reports/forecast_model_comparison.csv`

## Before / after

| | Before (daily total, Prophet) | After (weekly × category, ensemble) |
|---|---|---|
| MAPE | 26.34% | **16.38%** |
| WAPE | — | **14.56%** |
| Validation | single 30-day holdout | 3-fold rolling-origin CV |
| Business impact | — | **$274.7k less absolute error** on matched OOF periods (**32.7% reduction** vs naive) |

## Key findings

1. **Aggregation beats complexity:** weekly category-level series cut error dramatically vs noisy daily totals — the ensemble beats every single model and all baselines.
2. **Tree ensembles win:** Random Forest (Optuna-tuned) + Ridge + RF ensemble took top spot; Prophet was mid-pack, confirming tree models exploit lag/calendar features better on this data.
3. **Error concentrates in low-volume series:** the "Seasonal" category hit 37.7% MAPE and low-volume weeks show ~23% MAPE vs ~13% for high-volume weeks — MAPE overstates error where actuals are small, which is why WAPE is the headline metric.
4. **Top demand drivers (SHAP):** units sold, order count, and customer count dominate, followed by 52-week lag, week-over-week growth, and weeks-to-holiday — validating the lag + calendar feature design.
5. **Residuals are roughly symmetric** but Stationery (WAPE 33%) and Storage (WAPE 22%) remain the weakest categories — candidates for series-specific models or promotions calendars.

## Commands

```bash
python src/forecast_experiment.py   # full pipeline: clean → features → CV → tune → artifacts → MLflow
python -m pytest tests/ -q          # feature/metric unit tests
uvicorn src.api:app --reload        # includes POST /forecast/weekly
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
