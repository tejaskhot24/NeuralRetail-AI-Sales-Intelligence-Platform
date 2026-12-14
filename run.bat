# NeuralRetail pipeline runner (Windows)
# Usage: run.bat [step]
#   run.bat all        - full pipeline (slow: model training + experiment)
#   run.bat prep       - data prep + analytics reports only
#   run.bat forecast   - forecasting experiment only
#   run.bat api        - start FastAPI
#   run.bat dashboard  - start Streamlit
#   run.bat test       - run pytest

@echo off
setlocal
cd /d %~dp0

if "%1"=="" set STEP=all

if /I "%STEP%"=="prep" goto prep
if /I "%STEP%"=="forecast" goto forecast
if /I "%STEP%"=="api" goto api
if /I "%STEP%"=="dashboard" goto dashboard
if /I "%STEP%"=="test" goto test
goto all

:prep
.venv\Scripts\python.exe src\data_quality.py
.venv\Scripts\python.exe src\customer_analytics.py
.venv\Scripts\python.exe src\business_insights.py
.venv\Scripts\python.exe src\inventory_risk.py
.venv\Scripts\python.exe src\explainability.py
.venv\Scripts\python.exe -m pytest tests\ -q
goto end

:forecast
.venv\Scripts\python.exe src\forecast_experiment.py
goto end

:api
.venv\Scripts\python.exe -m uvicorn src.api:app --reload --app-dir .
goto end

:dashboard
.venv\Scripts\python.exe -m streamlit run dashboard\app.py
goto end

:test
.venv\Scripts\python.exe -m pytest tests\ -q
goto end

:all
call :prep
call :forecast
echo.
echo Pipeline complete. Start services with:
echo   run.bat api
echo   run.bat dashboard
goto end

:end
endlocal
