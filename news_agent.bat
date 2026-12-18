@echo off
REM News agent - SILENT forward test (8 Dec 2026 - ~Mar 2027). Logs headlines to data\news_agent, no Telegram.
REM Evaluate later: python trading\research\news_agent_eval.py
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python trading\execution\news_agent.py >> logs\news_agent.log 2>&1
