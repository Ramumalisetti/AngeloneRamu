@echo off
REM ============================================================================
REM  MCX DAILY PAPER TEST (10 Dec 2026 - ~Mar 2027): StochRSI 60 -> EFI(2) cross 0
REM  Mon-Fri 08:15. Telegram only on a new paper BUY/EXIT (act at 09:00 open).
REM  NOT validated (IS weak) - forward paper only. Log: data\paper_trades\mcx_seq_trades.csv
REM ============================================================================
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -W ignore trading\execution\mcx_seq_paper.py --telegram >> logs\mcx_seq_paper.log 2>&1
echo [%date% %time%] mcx_seq_paper finished with exit code %ERRORLEVEL% >> logs\mcx_seq_paper_runs.log
