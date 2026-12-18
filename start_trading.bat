@echo off
title Angel One ICT Algorithmic Trading Suite
color 0B
cd /d "%~dp0"

:MENU
cls
echo ===============================================================================
echo                ANGEL ONE SMARTAPI - ICT ALGORITHMIC TRADING
echo               (SEBI Revised Lots: NIFTY 65 | BANKNIFTY 30)
echo ===============================================================================
echo.
echo   [1] START 1-WEEK PAPER TRADING (Safe Simulation, Zero Financial Risk)
echo       - Trades Bull Call / Bear Put Spreads on Nifty, Bank Nifty & ICICI
echo       - Automatic 15m ORB + ICT Anti-Trap Filter + 50%% Equilibrium SL
echo       - Auto-square off at 15:15 IST
echo.
echo   [2] OPEN BACKTEST & RESEARCH WEB STUDIO (FastAPI Dashboard)
echo       - Launches interactive UI at http://localhost:8090
echo.
echo   [3] RUN STRATEGY DIAGNOSTICS & BENCHMARK
echo       - Runs full test across all instruments
echo.
echo   [4] START LIVE REAL-MONEY TRADING (Caution: Real Orders to Angel One)
echo.
echo   [5] EXIT
echo.
echo ===============================================================================
set /p opt="Enter your choice (1-5): "

if "%opt%"=="1" goto PAPER
if "%opt%"=="2" goto STUDIO
if "%opt%"=="3" goto TEST
if "%opt%"=="4" goto LIVE
if "%opt%"=="5" goto EXIT

echo Invalid option selected. Try again.
pause
goto MENU

:PAPER
cls
echo ===============================================================================
echo              STARTING 1-WEEK PAPER TRADING (SIMULATION MODE)
echo ===============================================================================
echo.
python trading/execution/paper_trader_ict.py
echo.
pause
goto MENU

:STUDIO
cls
echo ===============================================================================
echo                 STARTING WEB STUDIO (FASTAPI DASHBOARD)
echo ===============================================================================
echo.
echo Opening browser at http://localhost:8090 ...
start http://localhost:8090
python trading/research/app.py
echo.
pause
goto MENU

:TEST
cls
echo ===============================================================================
echo                  RUNNING STRATEGY DIAGNOSTICS & BENCHMARK
echo ===============================================================================
echo.
python trading/research/run_full_ict_spread_test.py
echo.
pause
goto MENU

:LIVE
cls
color 0C
echo ===============================================================================
echo                    WARNING: LIVE REAL-MONEY TRADING
echo ===============================================================================
echo.
echo You are about to send REAL ORDERS to your Angel One Brokerage account!
echo.
set /p confirm="Are you sure you want to proceed with LIVE trading? (yes/no): "
if /i not "%confirm%"=="yes" (
    echo Live trading cancelled. Returning to menu.
    color 0B
    pause
    goto MENU
)
color 0A
python trading/execution/paper_trader_ict.py --live
echo.
pause
goto MENU

:EXIT
exit
