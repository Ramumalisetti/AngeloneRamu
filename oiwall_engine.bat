@echo off
REM OI-Wall Signal Engine - PAPER MODE (alerts + paper log only, never places orders)
REM Runs the APScheduler loop: NSE 09:15-15:30, MCX 09:00-23:30, EOD summaries, Saturday report.
title OI-Wall Engine (PAPER)
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" -m trading.oiwall.main >> logs\oiwall_console.log 2>&1
