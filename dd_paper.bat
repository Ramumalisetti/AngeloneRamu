@echo off
REM ============================================================================
REM  DD SUPER-CANDLE PAPER TEST (CE + PE), started 14 Dec 2026, review ~Mar 2027
REM  Mon-Fri 15:40 after close. NOT validated - paper only, no real orders.
REM  Kill rule per side: after 25 trades, avg Rs/lot < 0 -> stop.
REM  Log: data\paper_trades\dd_trades.csv
REM ============================================================================
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -W ignore trading\execution\dd_paper.py --telegram >> logs\dd_paper.log 2>&1
echo [%date% %time%] dd_paper finished with exit code %ERRORLEVEL% >> logs\dd_paper_runs.log
