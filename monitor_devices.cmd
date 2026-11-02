@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" collect_data.py monitor
if errorlevel 1 pause
