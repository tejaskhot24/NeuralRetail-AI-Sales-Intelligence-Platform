# API

The FastAPI service lives in [`src/api.py`](../src/api.py) (kept under `src/`
so it shares the `core`/`forecasting` modules without packaging changes).

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + artifact availability |
| POST | `/forecast` | Legacy daily Prophet forecast (kept for compatibility) |
| POST | `/forecast/weekly` | Weekly revenue forecast from the best ensemble (`models/best_forecast_model.pkl`) |
| POST | `/churn` | XGBoost churn probabilities for customer RFM inputs |
| POST | `/inventory` | Inventory status with optional stock overrides |
| GET | `/dashboard` | Aggregated dashboard summary |

Run locally:

```bash
uvicorn src.api:app --reload
# docs: http://127.0.0.1:8000/docs
```
