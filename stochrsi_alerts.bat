@echo off
REM ============================================================================
REM  MCX STOCH RSI 80-CROSS ALERTS -> TELEGRAM (CRUDEOILM, GOLDM, NATGASMINI; 5m + 15m)
REM  Mon-Fri 08:55, loops until 23:59. Information only - not a validated rule.
REM  Log: logs\stochrsi_alerts.log   Alerts: data\paper_trades\stochrsi_alerts.csv
REM ============================================================================
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -W ignore trading\execution\stochrsi_alerts.py >> logs\stochrsi_alerts.log 2>&1
echo [%date% %time%] stochrsi_alerts finished with exit code %ERRORLEVEL% >> logs\stochrsi_alerts_runs.log
