@echo off
REM ============================================================================
REM  WATCH-LIST PAPER TEST, started 14 Dec 2026, review ~Mar 2027. No real orders.
REM  Kazi first-15m + NIFTY narrow CPR + Weinstein (Fri) + CRUDEOILM direction + GOLDM ORB 7-agent + crude option scalp (prev MCX session)
REM  Mon-Fri 16:20 (after DailySignals refreshes N500 daily data). Logs: data\paper_trades\watchlist_*.csv
REM ============================================================================
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -W ignore trading\execution\watchlist_paper.py --telegram >> logs\watchlist_paper.log 2>&1
echo [%date% %time%] watchlist_paper finished with exit code %ERRORLEVEL% >> logs\watchlist_paper_runs.log
