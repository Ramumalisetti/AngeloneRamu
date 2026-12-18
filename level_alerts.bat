@echo off
REM ============================================================================
REM  INTRADAY LEVEL SHEET + LIVE LEVEL-CROSS ALERTS -> TELEGRAM (NIFTY, BANKNIFTY)
REM  Starts any time before 09:31; waits for the opening range, sends the level
REM  sheet, then alerts whenever price crosses a level until 15:30.
REM  Levels are information, not buy/sell calls. Paper-trade first.
REM
REM  Usage:  level_alerts.bat          run the day (Telegram on)
REM          level_alerts.bat sheet    send only the level sheet
REM ============================================================================
title Intraday Level Alerts
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs

if /i "%~1"=="sheet" (
    "%PY_EXE%" trading/execution/level_alerts.py --sheet
) else (
    "%PY_EXE%" trading/execution/level_alerts.py
)
echo [%date% %time%] level_alerts (%~1) finished with exit code %ERRORLEVEL% >> logs\level_alerts_runs.log
