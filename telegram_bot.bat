@echo off
REM ============================================================================
REM  FREE TELEGRAM COMMAND BOT (/crude /gold /gas /mcx /nifty /signals /portfolio /alerts /status)
REM  Replies only to TELEGRAM_CHAT_ID. Starts at logon and daily 08:30; one copy at a time.
REM  Log: logs\telegram_bot.log
REM ============================================================================
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -W ignore trading\execution\telegram_bot.py >> logs\telegram_bot.log 2>&1
echo [%date% %time%] telegram_bot stopped with exit code %ERRORLEVEL% >> logs\telegram_bot_runs.log
