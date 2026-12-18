@echo off
REM 10 AM news + promoter-buy PAPER watch (info only, never places orders). Task News10AM, Mon-Fri 09:55.
cd /d "%~dp0"
set "PY_EXE=python"
where python >nul 2>&1
if errorlevel 1 if exist "C:\Python314\python.exe" set "PY_EXE=C:\Python314\python.exe"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"%PY_EXE%" trading/execution/news_10am_paper.py --telegram >> logs\news_10am.log 2>&1
echo [%date% %time%] news_10am finished with exit code %ERRORLEVEL% >> logs\news_10am.log
