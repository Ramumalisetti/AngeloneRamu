@echo off
REM Darvas box 15:00 LIVE check (starts 14:50, quotes at 14:58) -> Telegram + paper entry. Information only.
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"C:\Python314\python.exe" -m trading.research.darvas_scan_today --live --telegram >> logs\darvas_alert.log 2>&1
echo [%date% %time%] darvas_alert live exit %ERRORLEVEL% >> logs\darvas_alert_runs.log
