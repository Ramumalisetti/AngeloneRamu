@echo off
REM News + technical combined check (10:02) -> Telegram only when both agree. Paper/info only.
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"C:\Python314\python.exe" trading\execution\news_tech_combo.py --telegram >> logs\news_tech_combo.log 2>&1
echo [%date% %time%] news_tech_combo exit %ERRORLEVEL% >> logs\news_tech_combo_runs.log
