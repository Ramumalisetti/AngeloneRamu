@echo off
REM ============================================================================
REM  MOVERS + REASON DIGEST -> TELEGRAM  (pre-market, ~08:45 IST)
REM  Yesterday's big Nifty 500 movers on heavy volume, our tested signals,
REM  growth check and fresh news headlines — ready before the 09:15 open,
REM  which is when the swing rules enter. Context only, not buy/sell calls.
REM  Needs the Nifty 500 data refreshed by the 15:45 DailySignals job.
REM ============================================================================
title Movers + Reason Digest
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" trading/execution/movers_digest.py --telegram
echo [%date% %time%] movers_digest finished with exit code %ERRORLEVEL% >> logs\movers_digest_runs.log
