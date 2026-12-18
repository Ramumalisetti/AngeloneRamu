@echo off
title Angel One Algorithmic Trading Suite - All-in-One (MCX + NIFTY + SENSEX)
color 0B
cd /d "%~dp0"

set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"

:MENU
cls
echo ===============================================================================
echo        ANGEL ONE SMARTAPI - ALL-IN-ONE AUTOMATED PAPER TRADER
echo       (MCX Crude/Gold + NIFTY 65 + BANKNIFTY 30 + SENSEX 20 + Swings)
echo ===============================================================================
echo.
echo   [1] START ALL-IN-ONE PAPER TRADING (RECOMMENDED - MCX + NIFTY + SENSEX)
echo       - MCX Commodities: CRUDEOILM ^& GOLDM (14:00 - 22:30 IST, Sq-Off 23:15)
echo       - Index Options:   NIFTY (65), BANKNIFTY (30), SENSEX (20) Bull Spreads
echo       - Cash Swings:     48 F^&O Stocks (52W High + Mansfield RS + 20-EMA Trail)
echo       - Telegram Alerts: Sent ONLY on Trades (CMP, Stop Loss, Target, Closing)
echo       - Opens Dashboard HTML automatically at http://localhost:8090
echo.
echo   [2] START NSE/BSE ONLY PAPER TRADER (NIFTY, BANKNIFTY, SENSEX + Swings)
echo.
echo   [3] START MCX ONLY PAPER TRADER (CRUDEOILM ^& GOLDM Commodities)
echo.
echo   [4] OPEN BACKTEST ^& RESEARCH WEB STUDIO (http://localhost:8090)
echo.
echo   [5] RUN SYSTEM DIAGNOSTICS ^& SCANNER TEST
echo.
echo   [6] START LIVE REAL-MONEY TRADING (Caution: Real Orders to Angel One)
echo.
echo   [7] EXIT
echo.
echo ===============================================================================
set /p opt="Enter your choice (1-7): "

if "%opt%"=="1" goto ALL_PAPER
if "%opt%"=="2" goto DUAL_PAPER
if "%opt%"=="3" goto MCX
if "%opt%"=="4" goto STUDIO
if "%opt%"=="5" goto DIAG
if "%opt%"=="6" goto LIVE
if "%opt%"=="7" goto EXIT

echo Invalid option selected. Try again.
pause
goto MENU

:ENSURE_STUDIO
echo [1/2] Checking Web Studio Dashboard server (port 8090)...
netstat -ano | findstr /R /C:":8090 .*LISTENING" >nul 2>&1
if not errorlevel 1 goto STUDIO_READY
echo Starting Web Studio server in background window...
start "Angel One Web Studio" cmd /k ""%PY_EXE%" trading/research/app.py"
echo Waiting for FastAPI server to bind http://127.0.0.1:8090 ...
for /l %%i in (1,1,30) do (
    netstat -ano | findstr /R /C:":8090 .*LISTENING" >nul 2>&1
    if not errorlevel 1 goto STUDIO_READY
    timeout /t 1 /nobreak >nul
)
:STUDIO_READY
echo [2/2] Opening Dashboard automatically in browser: http://localhost:8090
start "" "http://localhost:8090"
goto :eof

:ALL_PAPER
cls
echo ===============================================================================
echo    STARTING ALL-IN-ONE PAPER TRADING (MCX + NIFTY + BANKNIFTY + SENSEX)
echo ===============================================================================
echo.
call :ENSURE_STUDIO
echo.
"%PY_EXE%" trading/execution/run_all_paper.py
echo.
pause
goto MENU

:DUAL_PAPER
cls
echo ===============================================================================
echo     STARTING NSE/BSE DUAL-ENGINE PAPER TRADING (NIFTY + BANKNIFTY + SENSEX)
echo ===============================================================================
echo.
call :ENSURE_STUDIO
echo.
"%PY_EXE%" trading/execution/dual_engine_trader.py
echo.
pause
goto MENU

:MCX
cls
echo ===============================================================================
echo       RUNNING MCX COMMODITY LIVE PAPER TRADER (CRUDEOILM ^& GOLDM)
echo       Active Contracts: CRUDEOILM (Token: 576265) ^| GOLDM (Token: 575011)
echo       Hours: 09:00 - 23:30 IST ^| Entry: 14:00 - 22:30 ^| Sq-Off: 23:15 IST
echo ===============================================================================
echo.
call :ENSURE_STUDIO
echo.
"%PY_EXE%" trading/execution/mcx_paper_trader.py
echo.
pause
goto MENU

:STUDIO
cls
echo ===============================================================================
echo                 STARTING WEB STUDIO (FASTAPI DASHBOARD)
echo ===============================================================================
echo.
call :ENSURE_STUDIO
echo.
echo ===============================================================================
echo Web Studio is running! Dashboard opened at: http://localhost:8090
echo Keep the 'Angel One Web Studio' window open while using the dashboard.
echo ===============================================================================
echo.
pause
goto MENU

:DIAG
cls
echo ===============================================================================
echo                  RUNNING DUAL-ENGINE SYSTEM DIAGNOSTICS
echo ===============================================================================
echo.
"%PY_EXE%" trading/execution/dual_engine_trader.py --test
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
"%PY_EXE%" trading/execution/dual_engine_trader.py --live
echo.
pause
goto MENU

:EXIT
exit /b 0
