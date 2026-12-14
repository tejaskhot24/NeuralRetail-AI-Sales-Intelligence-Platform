from os import getenv

import pandas as pd
import requests


FASTAPI_BASE_URL = getenv("FASTAPI_BASE_URL", "http://127.0.0.1:8000")


def _url(path: str) -> str:
    return f"{FASTAPI_BASE_URL.rstrip('/')}{path}"


def api_is_available(timeout: float = 1.5) -> bool:
    try:
        response = requests.get(_url("/health"), timeout=timeout)
        return response.ok
    except requests.RequestException:
        return False


def fetch_dashboard_summary(timeout: float = 5.0) -> dict:
    response = requests.get(_url("/dashboard"), timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_forecast(horizon_days: int = 30, timeout: float = 10.0) -> pd.DataFrame:
    response = requests.post(_url("/forecast"), json={"horizon_days": horizon_days}, timeout=timeout)
    response.raise_for_status()
    payload = response.json()["forecast"]
    return pd.DataFrame(payload)


def fetch_weekly_forecast(horizon_weeks: int = 12, timeout: float = 30.0) -> pd.DataFrame:
    response = requests.post(_url("/forecast/weekly"), json={"horizon_weeks": horizon_weeks}, timeout=timeout)
    response.raise_for_status()
    payload = response.json()["forecast"]
    return pd.DataFrame(payload)


def fetch_churn_predictions(customers: list[dict], threshold: float = 0.5, timeout: float = 10.0) -> pd.DataFrame:
    response = requests.post(
        _url("/churn"),
        json={"customers": customers, "threshold": threshold},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()["predictions"]
    return pd.DataFrame(payload)


def fetch_inventory_status(overrides: list[dict] | None = None, timeout: float = 10.0) -> pd.DataFrame:
    response = requests.post(
        _url("/inventory"),
        json={"overrides": overrides or []},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()["items"]
    return pd.DataFrame(payload)
