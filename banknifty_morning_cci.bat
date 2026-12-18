@echo off
REM BANKNIFTY morning CCI + high-break PAPER tracker (info only, never places orders).
REM Tasks: BNCCIMorning Mon-Fri 09:31 (arg --morning), BNCCIEod Mon-Fri 15:35 (arg --eod).
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" trading/execution/banknifty_morning_cci_paper.py %1 --telegram >> logs\banknifty_morning_cci.log 2>&1
echo [%date% %time%] banknifty_morning_cci %1 finished with exit code %ERRORLEVEL% >> logs\banknifty_morning_cci.log
