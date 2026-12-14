PY ?= .venv/Scripts/python.exe

.PHONY: prep forecast api dashboard test all

prep:
	$(PY) src/data_quality.py
	$(PY) src/customer_analytics.py
	$(PY) src/business_insights.py
	$(PY) src/inventory_risk.py
	$(PY) src/explainability.py
	$(PY) -m pytest tests/ -q

forecast:
	$(PY) src/forecast_experiment.py

api:
	$(PY) -m uvicorn src.api:app --reload --app-dir .

dashboard:
	$(PY) -m streamlit run dashboard/app.py

test:
	$(PY) -m pytest tests/ -q

all: prep forecast
	@echo "Pipeline complete. Start services: make api & make dashboard"
