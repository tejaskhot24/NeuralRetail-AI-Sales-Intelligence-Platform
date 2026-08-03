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
│   └── train_segments.py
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
