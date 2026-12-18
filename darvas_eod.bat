@echo off
REM Darvas paper tracker after close (16:15): trail stops, exits. Telegram only when something changed.
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist logs mkdir logs
"C:\Python314\python.exe" -m trading.research.darvas_scan_today --telegram >> logs\darvas_alert.log 2>&1
echo [%date% %time%] darvas_eod exit %ERRORLEVEL% >> logs\darvas_alert_runs.log
