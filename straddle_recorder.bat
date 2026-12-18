@echo off
REM Records real NIFTY near-ATM option prices every 5 min, 09:16-15:30 (data only, no alerts)
title Straddle Recorder
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" trading/research/straddle_recorder.py >> logs\straddle_recorder.log 2>&1
