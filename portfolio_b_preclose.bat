@echo off
REM ============================================================================
REM  PORTFOLIO B PRE-CLOSE BUY ALERT -> TELEGRAM  (starts 15:00, checks at 15:14)
REM  Sends a message ONLY when a Portfolio B stock signals today, so it can be
REM  bought before 15:25 instead of at tomorrow's open (+0.6-0.7% gap on average).
REM ============================================================================
title Portfolio B 15:15 check
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" trading/execution/portfolio_b_preclose.py --telegram >> logs\portfolio_b_preclose.log 2>&1
echo [%date% %time%] portfolio_b_preclose finished with exit code %ERRORLEVEL% >> logs\portfolio_b_preclose_runs.log
