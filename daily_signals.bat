@echo off
REM ============================================================================
REM  DAILY SIGNALS -> TELEGRAM  (run after 15:30 IST on trading days)
REM
REM  Only strategies that passed testing on unseen data are reported:
REM    1. NIFTY Turn-of-Month      hold 3rd-last session .. 3rd session of next month
REM    2. NIFTY Aroon 25 trend     long on Aroon-Up crossing Aroon-Down (Up >= 70)
REM    3. Nifty 50 stock swing     lower band + EFI(2) + OBV + 200-DMA trend
REM    +  Big-move watchlist       volatile names (direction NOT predicted)
REM
REM  Paper-trade first. Research output, not investment advice.
REM
REM  Usage:   daily_signals.bat          refresh data, print, send to Telegram, pause
REM           daily_signals.bat notg     refresh data and print only, pause
REM           daily_signals.bat auto     for Task Scheduler: send to Telegram, no pause
REM ============================================================================
title Daily Signals - Validated Strategies
cd /d "%~dp0"

set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"

if not exist logs mkdir logs
set "PYTHONIOENCODING=utf-8"

if /i "%~1"=="notg" (
    "%PY_EXE%" trading/execution/daily_signals.py
) else (
    "%PY_EXE%" trading/execution/daily_signals.py --telegram
)
set "RC=%ERRORLEVEL%"

echo [%date% %time%] daily_signals (%~1) finished with exit code %RC% >> logs\daily_signals.log
if not "%RC%"=="0" echo Signal run FAILED with exit code %RC% - see output above.
if /i not "%~1"=="auto" pause
exit /b %RC%
